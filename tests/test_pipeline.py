"""End-to-end smoke test plus the physics-only guarantee."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.pipeline import PHASES, run_pipeline
from src.reward.psychoacoustic import (
    partial_layout, pairwise_dissonance, total_dissonance,
)

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_pipeline_end_to_end(tmp_path):
    rows = run_pipeline("smoke", tmp_path, seed=0, workers=2)
    assert [r["phase"] for r in rows] == list(PHASES)
    for r in rows:
        assert all(math.isfinite(r[k])
                   for k in ("random", "untrained", "trained"))
    for phase in PHASES.values():
        d = tmp_path / phase.subdir
        assert (d / phase.checkpoint).is_file()
        assert (d / "history.json").is_file()
    wavs = {p.name for p in (tmp_path / "audio").glob("*.wav")}
    assert len(wavs) == 14 and "song.wav" in wavs
    assert "missing" not in (tmp_path / "REPORT.txt").read_text()
    assert len(json.loads((tmp_path / "summary.json").read_text())["phases"]) \
        == len(PHASES)


def test_pipeline_never_loads_corpus_or_ai_judges():
    """Backs the README claim: no music-derived reward in the pipeline."""
    code = (
        "import sys, src.pipeline, src.render.render_phases, "
        "src.render.render_song\n"
        "banned = ('src.reward.corpus', 'src.reward.theory', 'src.analysis."
        "qwen', 'src.analysis.mock', 'src.train.rlaif', 'music21')\n"
        "print([m for m in sys.modules if m.startswith(banned)])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True,
                         capture_output=True, check=True).stdout
    assert out.strip() == "[]"


def _reference_dissonance(f1, f2, ks, amps):
    """Sethares (1993), written out term by term."""
    total = 0.0
    for ki, ai in zip(ks, amps):
        for kj, aj in zip(ks, amps):
            a, b = ki * f1, kj * f2
            s = 0.24 / (0.0207 * min(a, b) + 18.96)
            d = abs(a - b)
            total += ai * aj * (math.exp(-3.5 * s * d)
                                - math.exp(-5.75 * s * d))
    return total


@pytest.mark.parametrize("partials", ["harmonic", "odd", "inharmonic", 0.3])
def test_vectorised_dissonance_matches_reference(partials):
    rng = np.random.default_rng(0)
    f1, f2 = np.exp(rng.uniform(np.log(110), np.log(880), (2, 20)))
    ks, amps = partial_layout(6, partials)
    expected = [_reference_dissonance(a, b, ks, amps) for a, b in zip(f1, f2)]
    np.testing.assert_allclose(pairwise_dissonance(f1, f2, 6, partials),
                               expected, rtol=1e-10)


@pytest.mark.parametrize("n", [1, 2, 5, 6, 7])
def test_timbre_mix_endpoints_for_any_partial_count(n):
    for alpha, name in ((1.0, "harmonic"), (0.0, "odd")):
        assert total_dissonance(220, 300, n, alpha) \
            == pytest.approx(total_dissonance(220, 300, n, name))
