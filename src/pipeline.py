"""
End-to-end CPU pipeline: train, evaluate, plot, render, report.

    python -m src.pipeline --preset smoke   # seconds; checks the plumbing
    python -m src.pipeline --preset small   # minutes; the committed results
    python -m src.pipeline --preset full    # the longest training budgets

Every generator here is trained only against the psychoacoustic rewards in
``src/reward/{psychoacoustic,rhythm,counterpoint,cadence}.py``. The theory,
chorale, mock and Qwen judges are not imported.

Everything is written under ``--out-dir`` (default ``results/pipeline``):
checkpoints and plots per phase, ``audio/*.wav``, ``REPORT.txt`` and
``summary.json`` / ``SUMMARY.md``.

Phases train in parallel processes, one torch thread each, so results do
not depend on ``--workers``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from src.generator.autoregressive_melody import AutoregressiveMelodyGenerator
from src.generator.chord_generator import (
    ChordProgressionGenerator, TriadGenerator,
)
from src.generator.counterpoint_generator import CounterpointGenerator
from src.generator.interval_generator import IntervalGenerator
from src.generator.melodic_rhythm_generator import MelodicRhythmGenerator
from src.generator.melody_generator import MelodyGenerator
from src.generator.rhythm_generator import RhythmGenerator
from src.train import (
    autoregressive_melody_train, cadence_progression_train,
    counterpoint_train, melodic_rhythm_train, melody_train, reinforce,
    rhythm_train, triad_train,
)

DURATION = 4.0      # seconds, rhythm window used by phases 4 and 4.5
PRESETS = ("smoke", "small", "full")
SMOKE_STEPS = 3
EVAL_SAMPLES = 512
BASELINE_SEED = 10_000


@dataclass(frozen=True)
class Phase:
    title: str
    subdir: str                       # "" = the root of the output directory
    checkpoint: str
    build: Callable[[], torch.nn.Module]
    train: Callable[..., object]      # train(n_steps=, seed=, out_dir=)
    score: Callable[..., np.ndarray]  # same reward the trainer uses
    small: int
    full: int


def _intervals(partials):
    return dict(
        checkpoint="interval_generator.pt",
        build=IntervalGenerator,
        train=lambda **kw: reinforce.train(partials=partials, **kw),
        score=lambda f: reinforce.compute_rewards(f, partials).numpy(),
        small=9000, full=9000)


def _triads(partials):
    return dict(
        checkpoint="triad_generator.pt",
        build=TriadGenerator,
        train=lambda **kw: triad_train.train_triads(partials=partials, **kw),
        score=lambda f: triad_train._score_triads(f, 2.0, 1.5, partials),
        small=1000, full=2000)


def _counterpoint(n_voices):
    # Same weights as train_counterpoint's defaults.
    w = dict(per_voice_weight=1.0, vertical_weight=2.0, crossing_weight=2.0,
             register_weight=3.0, shared_root_weight=2.0)
    return dict(
        checkpoint="counterpoint_generator.pt",
        build=lambda: CounterpointGenerator(n_voices=n_voices),
        train=lambda **kw: counterpoint_train.train_counterpoint(
            n_voices=n_voices, **kw),
        score=lambda v: counterpoint_train._score(v, **w),
        small=800, full=1500)


PHASES = {
    "phase1": Phase("1: intervals, harmonic timbre", "", **_intervals("harmonic")),
    "phase2_triads": Phase("2: triads", "phase2_triads",
                           **_triads("harmonic")),
    "phase2_progressions": Phase(
        "2: chord progressions", "phase2_progressions",
        "progression_generator.pt", ChordProgressionGenerator,
        triad_train.train_progressions,
        lambda f: triad_train._score_progressions(f, 2.0, 0.5, 1.5),
        small=1000, full=3000),
    "phase3": Phase(
        "3: melodies", "phase3_melodies", "melody_generator.pt",
        MelodyGenerator, melody_train.train_melodies,
        melody_train._score_melodies, small=1000, full=1500),
    "phase4": Phase(
        "4: rhythms", "phase4_rhythms", "rhythm_generator.pt",
        RhythmGenerator, rhythm_train.train_rhythms,
        lambda o: rhythm_train._score_rhythms(o, DURATION),
        small=1000, full=2000),
    "phase4_5": Phase(
        "4.5: joint pitch + rhythm", "phase4_5_melodic_rhythm",
        "melodic_rhythm_generator.pt", MelodicRhythmGenerator,
        melodic_rhythm_train.train_melodic_rhythm,
        lambda f, o: melodic_rhythm_train._score(f, o, DURATION, 1.0, 1.0),
        small=1000, full=1500),
    "phase7": Phase("7: counterpoint, 2 voices", "phase7_counterpoint",
                    **_counterpoint(2)),
    "phase8": Phase("8: intervals, odd partials", "phase8_bohlen_pierce",
                    **_intervals("odd")),
    "phase8b": Phase("8b: triads, odd partials", "phase8b_bp_triads",
                     **_triads("odd")),
    "phase8c": Phase("8c: intervals, inharmonic partials",
                     "phase8c_inharmonic", **_intervals("inharmonic")),
    "phase11": Phase(
        "11: autoregressive melodies", "phase11_autoregressive_melody",
        "autoregressive_melody_generator.pt", AutoregressiveMelodyGenerator,
        autoregressive_melody_train.train_autoregressive_melody,
        autoregressive_melody_train._score, small=800, full=1500),
    "phase12": Phase(
        "12: cadence-aware progressions", "phase12_cadence_progressions",
        "progression_generator.pt", ChordProgressionGenerator,
        cadence_progression_train.train_cadence_progressions,
        lambda f: cadence_progression_train._score(f, 4, 2.0, 0.5, 2.0, 1.5),
        small=1000, full=2500),
    "phase13_3v": Phase("13: counterpoint, 3 voices",
                        "phase13_3voice_counterpoint", **_counterpoint(3)),
    "phase13_4v": Phase("13: counterpoint, 4 voices",
                        "phase13_4voice_counterpoint", **_counterpoint(4)),
}


def random_outputs(gen, n: int, rng: np.random.Generator):
    """Structure-free outputs with the generator's shape and range:
    log-uniform pitches, uniform onset times."""
    def pitches(shape, lo, hi):
        return torch.tensor(np.exp(rng.uniform(lo, hi, shape)),
                            dtype=torch.float32)

    def onsets(count):
        t = np.sort(rng.uniform(0.0, DURATION * 0.95, (n, count)), axis=1)
        return torch.tensor(t, dtype=torch.float32)

    if isinstance(gen, IntervalGenerator):
        low = pitches(n, math.log(gen.ROOT_MIN), math.log(gen.ROOT_MAX))
        up = torch.tensor(rng.uniform(0.0, gen.SPAN, n), dtype=torch.float32)
        return (torch.stack([low, low * 2 ** (up / 12)], 1),)
    if isinstance(gen, RhythmGenerator):
        return (onsets(gen.n_onsets),)
    if isinstance(gen, CounterpointGenerator):
        flat = pitches((n, gen.out_dim), gen.log_lo_per_head.numpy(),
                       gen.log_hi_per_head.numpy())
        return (flat.view(n, gen.n_voices, gen.n_notes),)
    with torch.no_grad():
        shape = gen.sample(n)[0].shape
    f = pitches(tuple(shape), math.log(gen.F_MIN), math.log(gen.F_MAX))
    if isinstance(gen, MelodicRhythmGenerator):
        return f, onsets(gen.n_notes)
    return (f,)


def evaluate(phase: Phase, out_dir: Path, seed: int) -> dict:
    """Mean reward on fresh samples: random outputs, untrained network,
    trained checkpoint. The seed is disjoint from training, because the
    trainers pick the best checkpoint on their own eval batches."""
    def mean_reward(gen):
        gen.eval()
        torch.manual_seed(BASELINE_SEED + seed)
        with torch.no_grad():
            samples = gen.sample(EVAL_SAMPLES)[:-1]
        return float(np.mean(phase.score(*samples)))

    torch.manual_seed(seed)
    gen = phase.build()
    untrained = mean_reward(gen)
    rng = np.random.default_rng(BASELINE_SEED + seed)
    rand = float(np.mean(phase.score(*random_outputs(gen, EVAL_SAMPLES, rng))))
    gen.load_state_dict(torch.load(out_dir / phase.checkpoint,
                                   map_location="cpu", weights_only=True))
    return {"random": rand, "untrained": untrained,
            "trained": mean_reward(gen)}


def run_phase(key: str, n_steps: int, seed: int, root: str) -> dict:
    """Train and evaluate one phase; runs inside a worker process."""
    torch.set_num_threads(1)
    phase = PHASES[key]
    out_dir = Path(root) / phase.subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        phase.train(n_steps=n_steps, seed=seed, out_dir=str(out_dir))
    return {"phase": key, "title": phase.title, "steps": n_steps,
            **evaluate(phase, out_dir, seed),
            "seconds": round(time.time() - t0, 1)}


def make_plots(root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from src.train.autoregressive_melody_plot import plot_autoregressive_melody
    from src.train.bohlen_pierce_plot import plot_comparison as plot_timbres
    from src.train.bp_triads_plot import plot_comparison as plot_bp_triads
    from src.train.cadence_progression_plot import plot_cadence_progressions
    from src.train.counterpoint_plot import plot_counterpoint
    from src.train.melodic_rhythm_plot import plot_melodic_rhythm
    from src.train.melody_plot import plot_melodies
    from src.train.plot import plot_results
    from src.train.rhythm_plot import plot_rhythms
    from src.train.triad_plot import plot_progressions, plot_triads
    from src.train.voice_count_compare_plot import plot_voice_count_comparison

    def d(key):
        return str(root / PHASES[key].subdir)

    plot_results(d("phase1"))
    plot_triads(d("phase2_triads"))
    plot_progressions(d("phase2_progressions"))
    plot_melodies(d("phase3"))
    plot_rhythms(d("phase4"))
    plot_melodic_rhythm(d("phase4_5"))
    plot_counterpoint(d("phase7"))
    plot_timbres(d("phase1"), d("phase8"), d("phase8c"), d("phase8"))
    plot_bp_triads(d("phase2_triads"), d("phase8b"), d("phase8b"))
    plot_autoregressive_melody(d("phase11"))
    plot_cadence_progressions(d("phase12"))
    plot_counterpoint(d("phase13_3v"))
    plot_counterpoint(d("phase13_4v"))
    plot_voice_count_comparison(
        sources=(("2 voices", d("phase7")), ("3 voices", d("phase13_3v")),
                 ("4 voices", d("phase13_4v"))),
        out_file=str(root / "phase13_voice_count_comparison.png"))


def summary_table(rows) -> str:
    lines = ["| Phase | Steps | Random outputs | Untrained net | Trained |",
             "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['title']} | {r['steps']} | {r['random']:+.2f} | "
                     f"{r['untrained']:+.2f} | {r['trained']:+.2f} |")
    return "\n".join(lines)


def run_pipeline(preset: str = "small", out_dir="results/pipeline",
                 seed: int = 0, workers: int | None = None) -> list[dict]:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {PRESETS}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    workers = workers or os.cpu_count() or 1
    t0 = time.time()

    steps = {k: SMOKE_STEPS if preset == "smoke" else getattr(p, preset)
             for k, p in PHASES.items()}
    print(f"[1/4] training {len(PHASES)} phases ({preset}, seed {seed}, "
          f"{workers} workers)", flush=True)
    done = {}
    # spawn: forking a process that already started torch threads can hang.
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        # Most voices first, so the slowest job does not start last.
        jobs = [ex.submit(run_phase, k, steps[k], seed, str(root))
                for k in reversed(PHASES)]
        for job in as_completed(jobs):
            r = job.result()
            done[r["phase"]] = r
            print(f"  {r['title']:<38} random {r['random']:+7.2f}   "
                  f"trained {r['trained']:+7.2f}   {r['seconds']:.0f}s",
                  flush=True)
    rows = [done[k] for k in PHASES]

    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        make_plots(root)
    print(f"[2/4] plots written ({time.time() - t0:.0f}s)", flush=True)

    from src.render.render_phases import render_all
    from src.render.render_song import compose_song
    audio = root / "audio"
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        render_all(audio, seed, root)
        compose_song(
            out_file=str(audio / "song.wav"), seed=seed,
            melody_weights=str(root / "phase3_melodies/melody_generator.pt"),
            chord_weights=str(
                root / "phase2_progressions/progression_generator.pt"))
    print(f"[3/4] audio in {audio} ({time.time() - t0:.0f}s)", flush=True)

    from src.analysis.report import run_all
    with open(root / "REPORT.txt", "w") as f, contextlib.redirect_stdout(f):
        run_all(root)
    (root / "summary.json").write_text(json.dumps(
        {"preset": preset, "seed": seed, "eval_samples": EVAL_SAMPLES,
         "phases": [{k: v for k, v in r.items() if k != "seconds"}
                    for r in rows]}, indent=2) + "\n")
    (root / "SUMMARY.md").write_text(
        f"Mean reward over {EVAL_SAMPLES} fresh samples "
        f"(preset `{preset}`, seed {seed}). Rewards are on a different "
        "scale in every phase; compare along a row, not down a column.\n\n"
        + summary_table(rows) + "\n")
    print(f"[4/4] {root}/SUMMARY.md, {root}/REPORT.txt "
          f"({time.time() - t0:.0f}s total)", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--out-dir", default="results/pipeline")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None,
                   help="parallel training processes (default: CPU count)")
    a = p.parse_args()
    run_pipeline(a.preset, a.out_dir, a.seed, a.workers)


if __name__ == "__main__":
    main()
