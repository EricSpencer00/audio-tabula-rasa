"""
REINFORCE training loop for the Phase 1 / 8 interval generator.

Each step draws lower notes and latents, tries several nearby intervals
for each, and reinforces the ones that beat the others *in the same
context*. Comparing across contexts instead would mostly reward low
notes or wide intervals. The reward is roughness plus a minimum spacing
that rules out unison; no interval is ever named.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.generator.interval_generator import IntervalGenerator
from src.reward.psychoacoustic import interval_reward, ratio_label


def compute_rewards(freqs: torch.Tensor, partials="harmonic") -> torch.Tensor:
    """Score each (f1, f2) pair with `interval_reward`."""
    f = freqs.detach().cpu().numpy()
    return torch.as_tensor(interval_reward(f[:, 0], f[:, 1],
                                           partials=partials))


def train(
    n_steps: int = 9000,
    batch_size: int = 1024,
    repeats: int = 8,
    lr: float = 0.0025,
    log_every: int = 100,
    seed: int = 0,
    out_dir: str = "results",
    partials="harmonic",
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    gen = IntervalGenerator()
    # No momentum: some minima are only a few cents wide, and momentum
    # carries the policy over the far edge.
    opt = torch.optim.Adam([
        {"params": [gen.interval], "lr": lr},      # semitones per step
        {"params": [gen.log_std], "lr": 0.01},
    ], betas=(0.0, 0.99))
    decay = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1.0 - 0.98 * s / max(1, n_steps))

    history = []
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for step in range(n_steps):
        freqs, log_prob = gen.sample(batch_size, repeats)
        r = compute_rewards(freqs, partials).view(batch_size, repeats)
        advantage = (r - r.mean(1, keepdim=True)) \
            / (r.std(1, keepdim=True) + 1e-12)
        loss = -(log_prob * advantage.float().flatten()).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        decay.step()

        if step % log_every == 0 or step == n_steps - 1:
            with torch.no_grad():
                f, _ = gen.sample(1024)
            ratios = (f[:, 1] / f[:, 0]).numpy()
            entry = {
                "step": step,
                "mean_reward": float(compute_rewards(f, partials).mean()),
                "median_ratio": float(np.median(ratios)),
                "top_intervals": Counter(
                    ratio_label(1000.0, 1000.0 * x) if x < 2.05
                    else "wider than an octave" for x in ratios
                ).most_common(3),
            }
            history.append(entry)
            print(f"[{step:5d}] reward={entry['mean_reward']:+.4f}  "
                  f"median_ratio={entry['median_ratio']:.3f}  "
                  f"top={entry['top_intervals']}")

    torch.save(gen.state_dict(), out_path / "interval_generator.pt")
    with open(out_path / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved model and history to {out_path}/")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--partials", type=str, default="harmonic",
                        choices=["harmonic", "odd", "inharmonic"])
    args = parser.parse_args()
    train(
        n_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        out_dir=args.out_dir,
        partials=args.partials,
    )
