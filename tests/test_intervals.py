"""Phases 1 and 8: no unison, and timbre decides the learned intervals."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis import consonance_minima as cm
from src.generator.interval_generator import (
    IntervalGenerator, load_interval_checkpoint,
)
from src.generator.toy_generator import ToyIntervalGenerator
from src.reward.psychoacoustic import (
    consonance_reward, interval_reward, voice_spread_penalty,
)
from src.train.reinforce import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("partials", cm.TIMBRES)
@pytest.mark.parametrize("root", [220.0, 330.0, 440.0])
def test_unison_is_never_the_best_interval(partials, root):
    cents = np.arange(0, 2501)
    r = interval_reward(root, root * 2 ** (cents / 1200), partials=partials)
    assert cents[r.argmax()] >= 150
    # Every interval inside the minimum spacing loses to the spacing itself,
    # so a policy that starts there is pushed out, not trapped.
    assert (r[:150] < r[150]).all()


def test_interval_reward_matches_the_scalar_terms():
    for low, high in ((220.0, 225.0), (220.0, 330.0), (400.0, 220.0)):
        expected = (consonance_reward(low, high)
                    - 2.0 * voice_spread_penalty([low, high]))
        assert float(interval_reward(low, high)) == pytest.approx(expected)


def test_repeats_share_the_context():
    torch.manual_seed(0)
    f, lp = IntervalGenerator().sample(5, repeats=4)
    assert f.shape == (20, 2) and lp.shape == (20,)
    roots = f[:, 0].view(5, 4)
    assert (roots == roots[:, :1]).all()
    assert len(roots[:, 0].unique()) == 5
    assert (f[:, 1] >= f[:, 0]).all()


def test_minima_move_with_timbre():
    def near(partials, ratio):
        c = 1200 * np.log2(ratio)
        return np.abs(cm.roughness_minima(300.0, partials) - c).min() < 5
    assert all(near("harmonic", r) for r in (5/4, 4/3, 3/2, 5/3, 2))
    assert all(near("odd", r) for r in (7/5, 5/3, 9/5, 7/3, 3))
    assert not near("odd", 4/3) and not near("odd", 3/2)
    assert not near("harmonic", 7/5) and not near("harmonic", 9/5)


def test_coverage_needs_settled_latents_not_luck():
    torch.manual_seed(0)
    gen = IntervalGenerator()
    found, total, missed = cm.coverage(gen.settled_intervals(),
                                       gen.bin_roots(), "harmonic")
    assert found + len(missed) == total
    assert found < 0.6 * total          # an untrained table does not pass
    exact = [[m / 100] for m in cm.roughness_minima(300.0, "harmonic")]
    assert cm.coverage(exact, [300.0], "harmonic")[2] == []


@pytest.mark.parametrize("partials", ["harmonic", "odd"])
def test_training_finds_this_timbres_minima(partials, tmp_path):
    """A short run at a larger step size; the full recipe is checked by
    scripts/timbre_experiment.py."""
    train(n_steps=400, lr=0.03, batch_size=1024, partials=partials,
          log_every=400, out_dir=str(tmp_path))
    gen = load_interval_checkpoint(tmp_path)
    with torch.no_grad():
        f = gen.sample(2048)[0].numpy()
    guess, scores = cm.identify_timbre(f)
    assert cm.unison_fraction(f) == 0.0
    assert guess == partials and scores[partials] > 0.7


def test_older_checkpoints_still_load(tmp_path):
    assert load_interval_checkpoint(tmp_path) is None
    torch.save(ToyIntervalGenerator().state_dict(),
               tmp_path / "toy_generator.pt")
    assert isinstance(load_interval_checkpoint(tmp_path), ToyIntervalGenerator)


def test_training_never_sees_the_answers():
    """The minima are for scoring only."""
    code = ("import sys, src.train.reinforce; "
            "print('src.analysis.consonance_minima' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True,
                         capture_output=True, check=True).stdout
    assert out.strip() == "False"
