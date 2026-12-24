"""
Phase 1 / 8 interval generator: given a lower note, choose an interval.

The older ``ToyIntervalGenerator`` chose both frequencies. That lets it
avoid roughness by moving to an extreme register (110 Hz against 880 Hz)
instead of choosing an interval, so its output said little about timbre.
Here the lower note is random context and the policy controls only the
interval above it.

A policy with one continuous latent and shared weights collapses to a
single answer. This one has a *discrete* latent: each latent value keeps
its own interval for each bin of the lower note, so different latents can
settle on different intervals. The table starts evenly spread over
``[0, SPAN]`` semitones. No interval, scale or ratio is built in.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn

from src.generator.policy import sample_gaussian
from src.generator.toy_generator import ToyIntervalGenerator


class IntervalGenerator(nn.Module):
    ROOT_MIN = 220.0        # lower note: one octave above this, log-uniform
    ROOT_MAX = 440.0
    SPAN = 25.0             # semitones: two octaves plus one
    STD_INIT = 0.003        # semitones (0.3 cents)
    STD_MIN = 0.001

    def __init__(self, n_latents: int = 64, n_root_bins: int = 24):
        super().__init__()
        self.n_latents = n_latents
        self.n_root_bins = n_root_bins
        spread = (torch.arange(n_latents) + torch.rand(n_latents)) / n_latents
        self.interval = nn.Parameter(
            (self.SPAN * spread)[:, None].repeat(1, n_root_bins))
        self.log_std = nn.Parameter(
            torch.full((n_latents, n_root_bins), math.log(self.STD_INIT)))

    def forward(self, latent: torch.Tensor, root_pos: torch.Tensor):
        """Mean and std (semitones) for latents and lower notes; `root_pos`
        is the lower note's position in its octave, in [0, 1]."""
        b = (root_pos * self.n_root_bins).long().clamp(0, self.n_root_bins - 1)
        std = torch.exp(self.log_std[latent, b].clamp(
            math.log(self.STD_MIN), 0.0))
        return self.interval[latent, b], std

    def sample(self, batch_size: int, repeats: int = 1):
        """Return ``(freqs, log_prob)``; freqs is (batch * repeats, 2) in Hz.

        With ``repeats > 1``, consecutive rows share latent and lower note,
        so a trainer can compare alternatives in the same context.
        """
        pos = torch.rand(batch_size).repeat_interleave(repeats)
        latent = torch.randint(self.n_latents, (batch_size,))
        mean, std = self.forward(latent.repeat_interleave(repeats), pos)
        semitones, log_prob, _ = sample_gaussian(mean, std, 0.0, self.SPAN)
        # float64: float32 Hz would round away sub-cent differences.
        root = self.ROOT_MIN * (self.ROOT_MAX / self.ROOT_MIN) ** pos.double()
        freqs = torch.stack([root, root * 2 ** (semitones.double() / 12)], 1)
        return freqs, log_prob

    def bin_roots(self) -> torch.Tensor:
        """Lower note at the centre of each bin, in Hz."""
        pos = (torch.arange(self.n_root_bins).double() + 0.5) / self.n_root_bins
        return self.ROOT_MIN * (self.ROOT_MAX / self.ROOT_MIN) ** pos

    def settled_intervals(self) -> torch.Tensor:
        """(n_latents, n_root_bins) mean intervals in semitones."""
        return self.interval.detach().clamp(0.0, self.SPAN)


def load_interval_checkpoint(results_dir):
    """Load a phase 1 / 8 checkpoint, or None if there is none. Runs from
    before ``IntervalGenerator`` load as ``ToyIntervalGenerator``."""
    for name, cls in (("interval_generator.pt", IntervalGenerator),
                      ("toy_generator.pt", ToyIntervalGenerator)):
        path = Path(results_dir) / name
        if path.exists():
            gen = cls()
            gen.load_state_dict(torch.load(path, map_location="cpu",
                                           weights_only=True))
            return gen.eval()
    return None
