"""Score 4-voice generator output against Bach chorale empirical
distributions extracted by :mod:`src.reward.corpus_stats`.

The reward has four components:

  * ``per_voice_pc``     — mean log-prob of pitch-class transitions in
    each voice, averaged across the four voices
  * ``per_voice_interval`` — mean log-prob of melodic intervals per voice
  * ``vertical``        — mean log-prob of vertical intervals between
    adjacent voice pairs (S-A, A-T, T-B), at each simultaneous note
  * ``cadence``         — log-prob of the bass voice's final note's
    pitch class

Everything is reported as ``exp(mean_log_prob)`` so values live in
``[0, 1]`` and bigger is better — comparable to the ``theory_judge``
sub-scores. The composite is a simple unweighted sum scaled so that a
perfect match scores ~4 (same magnitude as ``theory_judge`` parts).

Voice ordering follows ``CounterpointGenerator``: voice 0 is the
lowest band (Bass), voice 3 is the highest (Soprano).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.reward.corpus_stats import (
    INTERVAL_LO,
    INTERVAL_BINS,
    VOICE_NAMES,
    load_cached_stats,
)


_STATS: Dict[str, np.ndarray] | None = None


def _stats() -> Dict[str, np.ndarray]:
    global _STATS
    if _STATS is None:
        _STATS = load_cached_stats()
    return _STATS


# CounterpointGenerator voice 0 = lowest band = Bass; voice 3 = highest = Soprano.
_GEN_VOICE_TO_BACH = ["Bass", "Tenor", "Alto", "Soprano"]


def _interval_bin(semis: float) -> int:
    s = int(round(semis))
    return max(0, min(INTERVAL_BINS - 1, s - INTERVAL_LO))


def _freqs_to_midi(freqs: np.ndarray) -> np.ndarray:
    """Convert Hz to MIDI (A4=440=69). Returns float midi."""
    f = np.clip(np.asarray(freqs, dtype=np.float64), 20.0, 20000.0)
    return 69.0 + 12.0 * np.log2(f / 440.0)


def chorale_reward_breakdown(voices: np.ndarray) -> Dict[str, float]:
    """Score a (V=4, N) frequency array against Bach chorale stats.

    Returns a breakdown dict with the four exp(mean_log_prob) scores
    and a composite ``corpus_total``. ``voices[v]`` is voice ``v``'s
    note frequencies in Hz; lower ``v`` = lower band per the
    ``CounterpointGenerator`` convention.
    """
    if voices.ndim != 2 or voices.shape[0] != 4:
        # Not 4 voices — return zeros so the reward gracefully degrades
        # rather than crashing the training loop on other generators.
        return {"per_voice_pc": 0.0, "per_voice_interval": 0.0,
                "vertical": 0.0, "cadence": 0.0, "corpus_total": 0.0}

    stats = _stats()
    V, N = voices.shape
    midis = _freqs_to_midi(voices)
    pcs = (midis.round().astype(int) % 12)

    # --- Per-voice pitch-class transitions ---
    pc_lps = []
    for v in range(V):
        mat = stats[f"pc_trans_{_GEN_VOICE_TO_BACH[v]}"]
        for t in range(N - 1):
            p = mat[pcs[v, t], pcs[v, t + 1]]
            pc_lps.append(np.log(max(float(p), 1e-12)))
    per_voice_pc = float(np.exp(np.mean(pc_lps))) if pc_lps else 0.0

    # --- Per-voice melodic intervals ---
    iv_lps = []
    for v in range(V):
        dist = stats[f"interval_{_GEN_VOICE_TO_BACH[v]}"]
        diffs = np.diff(midis[v])
        for d in diffs:
            iv_lps.append(np.log(max(float(dist[_interval_bin(d)]), 1e-12)))
    per_voice_interval = float(np.exp(np.mean(iv_lps))) if iv_lps else 0.0

    # --- Vertical intervals: S-A, A-T, T-B at each timestep ---
    vd = stats["vertical_interval"]
    vt_lps = []
    pairs = [(3, 2), (2, 1), (1, 0)]  # (S,A), (A,T), (T,B)
    for t in range(N):
        for hi, lo in pairs:
            iv = midis[hi, t] - midis[lo, t]
            vt_lps.append(np.log(max(float(vd[_interval_bin(iv)]), 1e-12)))
    vertical = float(np.exp(np.mean(vt_lps))) if vt_lps else 0.0

    # --- Cadence: bass final note pitch-class ---
    cad = stats["cadence_pc"]
    bass_final_pc = int(pcs[0, -1])
    cadence = float(cad[bass_final_pc])

    composite = per_voice_pc + per_voice_interval + vertical + cadence
    return {
        "per_voice_pc": per_voice_pc,
        "per_voice_interval": per_voice_interval,
        "vertical": vertical,
        "cadence": cadence,
        "corpus_total": composite,
    }


def chorale_reward(voices: np.ndarray) -> float:
    return chorale_reward_breakdown(voices)["corpus_total"]


def chorale_reward_per_note(voices: np.ndarray) -> np.ndarray:
    """Per-note credit for the 4-voice array, shape (N,).

    Each note (at position t, summed across voices) gets credit from
    the events it participated in: its own pitch-class transition into
    (or out of) t, its own interval, vertical intervals at t. We return
    a flat (N,) array (not per-voice) so it can be combined with a
    per-step log-prob if/when the generator exposes one.
    """
    if voices.ndim != 2 or voices.shape[0] != 4:
        return np.zeros(0, dtype=np.float32)
    stats = _stats()
    V, N = voices.shape
    midis = _freqs_to_midi(voices)
    pcs = (midis.round().astype(int) % 12)
    pn = np.zeros(N, dtype=np.float64)

    for v in range(V):
        mat = stats[f"pc_trans_{_GEN_VOICE_TO_BACH[v]}"]
        iv_dist = stats[f"interval_{_GEN_VOICE_TO_BACH[v]}"]
        for t in range(N):
            local = 0.0
            if t + 1 < N:
                local += np.log(max(float(mat[pcs[v, t], pcs[v, t + 1]]),
                                    1e-12))
                local += np.log(max(float(iv_dist[
                    _interval_bin(midis[v, t + 1] - midis[v, t])]), 1e-12))
            if t > 0:
                local += np.log(max(float(mat[pcs[v, t - 1], pcs[v, t]]),
                                    1e-12))
                local += np.log(max(float(iv_dist[
                    _interval_bin(midis[v, t] - midis[v, t - 1])]), 1e-12))
            pn[t] += local / V

    # Vertical contribution per timestep
    vd = stats["vertical_interval"]
    pairs = [(3, 2), (2, 1), (1, 0)]
    for t in range(N):
        for hi, lo in pairs:
            iv = midis[hi, t] - midis[lo, t]
            pn[t] += np.log(max(float(vd[_interval_bin(iv)]), 1e-12)) / 3.0

    # Convert to exp-scaled per-note reward (bounded 0..1) for safer
    # advantage normalization in the training loop.
    pn = np.exp(pn / max(1.0, V + 3))
    return pn.astype(np.float32)
