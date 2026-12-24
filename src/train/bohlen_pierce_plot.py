"""Plot the Phase-8 Bohlen-Pierce experiment.

Side-by-side comparison of:
- the dissonance curve under harmonic vs. odd-only partial timbres
- the interval-ratio distribution discovered by REINFORCE under each
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.analysis.consonance_minima import roughness_minima
from src.generator.interval_generator import (
    IntervalGenerator, load_interval_checkpoint,
)
from src.reward.psychoacoustic import total_dissonance


def _load_history(results_dir: Path):
    with open(results_dir / "history.json") as f:
        return json.load(f)


def draw_learned_intervals(ax, results_dir, partials):
    """Learned interval against lower note, over the true minima."""
    gen = load_interval_checkpoint(results_dir)
    if gen is None:
        ax.text(0.5, 0.5, f"missing {results_dir}", ha="center",
                va="center", transform=ax.transAxes)
        return
    if not isinstance(gen, IntervalGenerator):     # runs from older code
        torch.manual_seed(0)
        with torch.no_grad():
            f = gen.sample(512)[0].numpy()
        ax.hist(f.max(axis=1) / f.min(axis=1), bins=80, range=(1.0, 3.1))
        ax.set_xlabel("Discovered frequency ratio")
        return
    roots = np.geomspace(gen.ROOT_MIN, gen.ROOT_MAX, 60)
    for k, r in enumerate(roots):
        m = roughness_minima(float(r), partials) / 100
        ax.plot(np.full(len(m), r), m, "s", color="0.75", ms=7, mew=0,
                label="minimum of the roughness curve" if k == 0 else None)
    x = gen.bin_roots().numpy()
    y = gen.settled_intervals().numpy()
    ax.plot(np.tile(x, (len(y), 1)), y, "o", color="C0", ms=3, zorder=3)
    ax.plot([], [], "o", color="C0", ms=3, label="learned interval")
    ax.set_xlabel("Lower note (Hz)")
    ax.set_ylabel("Interval above it (semitones)")
    ax.set_ylim(0, gen.SPAN + 0.5)
    ax.set_yticks(range(0, 25, 2))
    ax.legend(loc="lower right", fontsize=8)


def plot_comparison(harmonic_dir="results",
                    odd_dir="results/phase8_bohlen_pierce",
                    inharmonic_dir="results/phase8c_inharmonic",
                    out_dir="results/phase8_bohlen_pierce"):
    sources = [
        ("harmonic", Path(harmonic_dir),
         [(1.0, "1:1"), (1.25, "5:4"), (1.333, "4:3"), (1.5, "3:2"),
          (1.667, "5:3"), (2.0, "2:1"), (2.5, "5:2"), (3.0, "3:1")]),
        ("odd", Path(odd_dir),
         [(1.0, "1:1"), (1.286, "9:7"), (1.4, "7:5"), (1.5, "3:2"),
          (1.667, "5:3"), (1.857, "13:7"), (2.333, "7:3"), (3.0, "3:1")]),
        ("inharmonic", Path(inharmonic_dir),
         [(1.0, "1:1"), (1.189, "m3"), (1.260, "M3"), (1.414, "TT"),
          (1.682, "9:5"), (2.0, "2:1"), (2.828, "2√2:1")]),
    ]
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(20, 9))

    F0 = 220.0
    ratios_grid = np.linspace(1.0, 3.1, 600)
    for col, (partials, src, marks) in enumerate(sources):
        diss = np.array([total_dissonance(F0, F0 * r, partials=partials)
                         for r in ratios_grid])
        axes[0, col].plot(ratios_grid, diss, color="C3", lw=2)
        axes[0, col].set_xlabel("Frequency ratio")
        axes[0, col].set_ylabel("Sethares dissonance")
        axes[0, col].set_title(f"Reward landscape — {partials} partials")
        axes[0, col].grid(alpha=0.3)
        for r, name in marks:
            axes[0, col].axvline(r, color="gray", ls=":", alpha=0.5)
            axes[0, col].text(r, diss.max() * 1.02, name,
                              fontsize=7, ha="center", color="gray")

        draw_learned_intervals(axes[1, col], src, partials)
        axes[1, col].set_title(f"Learned intervals — {partials} partials")
        axes[1, col].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    out_file = out_path / "bohlen_pierce_summary.png"
    plt.savefig(out_file, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")
    return out_file


if __name__ == "__main__":
    plot_comparison()
