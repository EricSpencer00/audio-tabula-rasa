"""
Post-hoc scoring of the interval generators against the true minima of the
roughness curve. Training never uses this module.
"""
from functools import lru_cache

import numpy as np

from src.reward.psychoacoustic import pairwise_dissonance

TIMBRES = ("harmonic", "odd", "inharmonic")


@lru_cache(maxsize=None)
def roughness_minima(root_hz: float, partials="harmonic",
                     max_cents: int = 2700) -> np.ndarray:
    """Local minima (cents above `root_hz`) found by scanning every
    0.25 cents, from one semitone up to `max_cents`."""
    c = np.arange(100.0, max_cents, 0.25)
    d = pairwise_dissonance(root_hz, root_hz * 2 ** (c / 1200), 6, partials)
    return c[1:-1][(d[1:-1] < d[:-2]) & (d[1:-1] <= d[2:])]


def precision(freqs, partials, tol_cents: float = 10.0) -> float:
    """Fraction of (low, high) pairs within `tol_cents` of a minimum."""
    f = np.sort(np.asarray(freqs, dtype=np.float64), axis=1)
    cents = 1200 * np.log2(f[:, 1] / f[:, 0])
    return float(np.mean([
        np.abs(roughness_minima(round(lo), partials) - c).min() <= tol_cents
        for lo, c in zip(f[:, 0], cents)]))


def unison_fraction(freqs, min_semitones: float = 1.5) -> float:
    """Fraction of pairs closer than the reward's minimum spacing."""
    f = np.asarray(freqs, dtype=np.float64)
    return float(np.mean(
        np.abs(12 * np.log2(f[:, 1] / f[:, 0])) < min_semitones - 0.01))


def coverage(settled_semitones, roots, partials, tol_cents: float = 5.0,
             up_to_cents: float = 1210.0):
    """Which minima up to the octave does some latent settle on?

    Uses each latent's mean, not samples, because enough random samples
    would land near everything. Returns ``(found, total, missed)`` with
    missed as ``(root_hz, cents)`` pairs.
    """
    settled = np.asarray(settled_semitones, dtype=np.float64) * 100
    found, missed = 0, []
    for b, root in enumerate(np.asarray(roots, dtype=np.float64)):
        for m in roughness_minima(float(root), partials):
            if m > up_to_cents:
                continue
            if np.abs(settled[:, b] - m).min() <= tol_cents:
                found += 1
            else:
                missed.append((round(float(root), 1), round(float(m), 1)))
    return found, found + len(missed), missed


def identify_timbre(freqs) -> tuple:
    """Guess the training timbre from intervals alone: the one whose minima
    they match best. Returns ``(name, {timbre: precision})``."""
    scores = {t: precision(freqs, t) for t in TIMBRES}
    return max(scores, key=scores.get), scores
