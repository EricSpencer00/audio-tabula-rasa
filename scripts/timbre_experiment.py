"""
Does timbre decide which intervals the generator learns?

Trains the interval generator from scratch for every (timbre, seed) pair
with one fixed recipe and checks four conditions that must hold for every
run:

  1. no output is closer than the minimum spacing (no unison);
  2. at least 95% of samples are within 10 cents of a roughness minimum of
     the training timbre;
  3. every minimum up to the octave, for every lower-note bin, has a latent
     settled within 5 cents of it;
  4. the training timbre can be identified from the intervals alone.

The default seeds, 200-207, were never used for tuning. An earlier recipe
(5000 steps at twice the step size) was tested on seeds 100-107 and passed
21 of 24 runs; see results/timbre_experiment/round1.json. Those seeds and
0-19 were then used for tuning.

    python scripts/timbre_experiment.py          # ~15 min on 4 cores
"""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.analysis import consonance_minima as cm
from src.generator.interval_generator import (
    IntervalGenerator, load_interval_checkpoint,
)
from src.train.reinforce import train

SAMPLES = 4096


def measure(gen, partials, seed):
    torch.manual_seed(1_000_000 + seed)
    with torch.no_grad():
        f = gen.sample(SAMPLES)[0].numpy()
    guess, scores = cm.identify_timbre(f)
    found, total, missed = cm.coverage(gen.settled_intervals(),
                                       gen.bin_roots(), partials)
    return {"unison": cm.unison_fraction(f), "precision": scores[partials],
            "precision_by_timbre": scores, "identified_as": guess,
            "minima_found": found, "minima_total": total, "missed": missed}


def run(job):
    partials, seed, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    before = measure(IntervalGenerator(), partials, seed)
    with tempfile.TemporaryDirectory() as d, open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):
            train(n_steps=steps, seed=seed, partials=partials, out_dir=d)
        after = measure(load_interval_checkpoint(d), partials, seed)
    after["passes"] = [
        after["unison"] == 0.0, after["precision"] >= 0.95,
        after["minima_found"] == after["minima_total"],
        after["identified_as"] == partials]
    return {"timbre": partials, "seed": seed, "untrained": before,
            "trained": after}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--first-seed", type=int, default=200)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--steps", type=int, default=9000)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="results/timbre_experiment/summary.json")
    a = p.parse_args()
    seeds = range(a.first_seed, a.first_seed + a.n_seeds)
    jobs = [(t, s, a.steps) for t in cm.TIMBRES for s in seeds]
    rows = []
    with ProcessPoolExecutor(a.workers,
                             mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(run, jobs):
            t, u = r["trained"], r["untrained"]
            print(f"{r['timbre']:<11} seed {r['seed']}  precision "
                  f"{u['precision']:.3f} -> {t['precision']:.3f}  minima "
                  f"{u['minima_found']} -> {t['minima_found']}"
                  f"/{t['minima_total']}  unison {t['unison']:.3f}  "
                  f"identified as {t['identified_as']}  "
                  f"{'PASS' if all(t['passes']) else 'FAIL'}", flush=True)
            rows.append(r)
    ok = np.array([r["trained"]["passes"] for r in rows])
    print("runs passing each condition:", ok.sum(0).tolist(), "of", len(ok),
          "| all four:", int(ok.all(1).sum()))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"steps": a.steps, "samples": SAMPLES,
                               "runs": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
