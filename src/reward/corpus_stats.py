"""Extract empirical distributions from Bach's chorale corpus.

Bach's 4-voice chorales are public-domain symbolic data shipped with
music21. They are a tight, well-defined orchestration target: four
named parts (soprano, alto, tenor, bass), all sharing a key and a
phrase structure. We extract four kinds of empirical distribution that
together capture what makes a passage "chorale-like":

  * ``pc_transition[voice]`` — (12, 12) pitch-class transition prob
  * ``interval[voice]``      — (25,)  signed semitone-interval prob,
    centered at zero, range -12..+12
  * ``vertical_interval``    — (25,)  signed interval between adjacent
    voice pairs at simultaneous note onsets
  * ``cadence_pc``           — (12,)  pitch-class probability of the
    bass at the final note of each phrase

We score generated music against these by log-likelihood (or
KL-divergence). All distributions are smoothed with a small additive
prior so the score is finite when the generator emits something unseen
in the corpus.

The extractor caches its output to ``results/corpus_stats.npz`` so
training doesn't re-parse 400 chorales on every run.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

log = logging.getLogger(__name__)


VOICE_NAMES = ("Soprano", "Alto", "Tenor", "Bass")

# Interval grid: -12..+12 semitones (octave down to octave up).
INTERVAL_LO, INTERVAL_HI = -12, 12
INTERVAL_BINS = INTERVAL_HI - INTERVAL_LO + 1   # = 25

_CACHE = Path("results/corpus_stats.npz")


def _clip_interval(semis: int) -> int:
    return max(INTERVAL_LO, min(INTERVAL_HI, int(semis)))


def _walk_bach_chorales(max_pieces: int = 200):
    """Yield ``(voice_name, midi_seq, beat_times, midi_seq_dur)`` for
    each voice of each chorale we can parse. ``beat_times`` is the
    onset offset in quarter-notes, useful for aligning voices.
    """
    from music21 import corpus, stream
    # corpus.chorales.Iterator gives a stream of Bach chorale objects.
    # Some corpus files don't have 4 named parts — skip those.
    it = corpus.chorales.Iterator()
    count = 0
    for piece in it:
        if count >= max_pieces:
            return
        try:
            parts_by_name: Dict[str, stream.Part] = {}
            for p in piece.parts:
                name = (p.partName or "").strip()
                if name in VOICE_NAMES:
                    parts_by_name[name] = p
            if len(parts_by_name) != 4:
                continue
            yielded_any = False
            for vname in VOICE_NAMES:
                p = parts_by_name[vname]
                midi_seq: List[int] = []
                beat_times: List[float] = []
                durations: List[float] = []
                for n in p.recurse().notes:
                    if hasattr(n, "pitch"):
                        midi_seq.append(int(n.pitch.midi))
                        beat_times.append(float(n.offset))
                        durations.append(float(n.quarterLength))
                if midi_seq:
                    yield vname, midi_seq, beat_times, durations
                    yielded_any = True
            if yielded_any:
                count += 1
        except Exception as e:    # noqa: BLE001
            log.debug("skip chorale: %s", e)
            continue


def _interval_to_bin(semis: int) -> int:
    """Map signed semitone interval to a (25,) bin index."""
    return _clip_interval(semis) - INTERVAL_LO


def extract_stats(max_pieces: int = 200,
                  smoothing: float = 1.0) -> Dict[str, np.ndarray]:
    """Walk the Bach chorale corpus and accumulate empirical
    distributions. ``smoothing`` is the additive Dirichlet prior so
    unseen events don't produce -inf log-prob.
    """
    pc_transition = {v: np.full((12, 12), smoothing, dtype=np.float64)
                     for v in VOICE_NAMES}
    interval = {v: np.full(INTERVAL_BINS, smoothing, dtype=np.float64)
                for v in VOICE_NAMES}
    vertical_interval = np.full(INTERVAL_BINS, smoothing, dtype=np.float64)
    cadence_pc = np.full(12, smoothing, dtype=np.float64)

    # We need *aligned* note onsets per piece to compute vertical
    # intervals. Stash all four voices' (offset, midi) per piece.
    cur_piece: Dict[str, List[Tuple[float, int]]] = {v: [] for v in VOICE_NAMES}
    last_voice_index = -1
    pieces_processed = 0

    def flush_piece():
        nonlocal pieces_processed
        if not all(cur_piece[v] for v in VOICE_NAMES):
            for v in VOICE_NAMES:
                cur_piece[v].clear()
            return
        # Per-voice transition & interval
        for v in VOICE_NAMES:
            seq = [m for _, m in cur_piece[v]]
            for a, b in zip(seq[:-1], seq[1:]):
                pc_transition[v][a % 12, b % 12] += 1.0
                interval[v][_interval_to_bin(b - a)] += 1.0
            # Cadence: final bass note ≈ phrase end (chorales end on tonic)
            if v == "Bass":
                cadence_pc[seq[-1] % 12] += 1.0
        # Vertical intervals: at each unique offset, take adjacent voice
        # pairs (S-A, A-T, T-B) and bin their pitch differences.
        # Voices may have different note grids; for simplicity we align
        # on the soprano's grid and take the most-recent note in each
        # other voice (typical chorale-counting heuristic).
        offsets = sorted({t for v in VOICE_NAMES for t, _ in cur_piece[v]})
        pointers = {v: 0 for v in VOICE_NAMES}
        current = {v: None for v in VOICE_NAMES}
        for off in offsets:
            for v in VOICE_NAMES:
                seq = cur_piece[v]
                while pointers[v] < len(seq) and seq[pointers[v]][0] <= off:
                    current[v] = seq[pointers[v]][1]
                    pointers[v] += 1
            if all(current[v] is not None for v in VOICE_NAMES):
                # Adjacent voice intervals
                pairs = [(current["Soprano"], current["Alto"]),
                         (current["Alto"],    current["Tenor"]),
                         (current["Tenor"],   current["Bass"])]
                for hi, lo in pairs:
                    vertical_interval[_interval_to_bin(hi - lo)] += 1.0
        for v in VOICE_NAMES:
            cur_piece[v].clear()
        pieces_processed += 1

    # Walk corpus, batching events per piece. _walk_bach_chorales yields
    # voice-major, but we want piece-major. Reuse the piece iterator
    # directly here for clarity.
    from music21 import corpus, stream
    it = corpus.chorales.Iterator()
    for piece in it:
        if pieces_processed >= max_pieces:
            break
        try:
            parts_by_name: Dict[str, stream.Part] = {}
            for p in piece.parts:
                name = (p.partName or "").strip()
                if name in VOICE_NAMES:
                    parts_by_name[name] = p
            if len(parts_by_name) != 4:
                continue
            for vname in VOICE_NAMES:
                p = parts_by_name[vname]
                for n in p.recurse().notes:
                    if hasattr(n, "pitch"):
                        cur_piece[vname].append((float(n.offset),
                                                 int(n.pitch.midi)))
            flush_piece()
        except Exception as e:    # noqa: BLE001
            log.debug("skip chorale during stat extraction: %s", e)
            for v in VOICE_NAMES:
                cur_piece[v].clear()
            continue

    # Normalize transition matrices row-wise; intervals over total
    for v in VOICE_NAMES:
        row_sums = pc_transition[v].sum(axis=1, keepdims=True)
        pc_transition[v] /= row_sums
        interval[v] /= interval[v].sum()
    vertical_interval /= vertical_interval.sum()
    cadence_pc /= cadence_pc.sum()

    out: Dict[str, np.ndarray] = {}
    for v in VOICE_NAMES:
        out[f"pc_trans_{v}"] = pc_transition[v].astype(np.float32)
        out[f"interval_{v}"] = interval[v].astype(np.float32)
    out["vertical_interval"] = vertical_interval.astype(np.float32)
    out["cadence_pc"] = cadence_pc.astype(np.float32)
    out["_pieces"] = np.array(pieces_processed, dtype=np.int32)
    return out


def load_cached_stats(rebuild: bool = False,
                      max_pieces: int = 200) -> Dict[str, np.ndarray]:
    if not rebuild and _CACHE.is_file():
        d = np.load(_CACHE)
        return {k: d[k] for k in d.files}
    print(f"Extracting Bach chorale stats from music21 corpus "
          f"(max_pieces={max_pieces})...", flush=True)
    stats = extract_stats(max_pieces=max_pieces)
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(_CACHE, **stats)
    print(f"Saved corpus stats to {_CACHE} "
          f"(processed {int(stats['_pieces'])} chorales)", flush=True)
    return stats


if __name__ == "__main__":
    stats = load_cached_stats(rebuild=True, max_pieces=200)
    for k, v in stats.items():
        print(f"  {k}: shape={v.shape} sum={v.sum():.3f}")
