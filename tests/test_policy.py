"""The policy gradient reaches the mean, in the helper and in every trainer."""
import math

import numpy as np
import pytest
import torch

from src.generator.policy import sample_gaussian
from src.pipeline import PHASES, _counterpoint
from src.train import (
    autoregressive_melody_train, cadence_progression_train,
    counterpoint_train, melodic_rhythm_train, melody_train, reinforce,
    rhythm_train, triad_train,
)


def test_log_prob_gradient_matches_score_function():
    """d/dmean log N(x; mean, std) = (x - mean) / std^2."""
    torch.manual_seed(0)
    mean = torch.zeros(500, requires_grad=True)
    std = torch.full((500,), 0.3)
    action, log_prob, _ = sample_gaussian(mean, std)
    grad, = torch.autograd.grad(log_prob.sum(), mean)
    assert torch.allclose(grad, action / 0.3 ** 2, atol=1e-4)
    assert grad.abs().max() > 1.0


def test_clamp_limits_action_but_not_score():
    torch.manual_seed(0)
    mean, std = torch.zeros(1000), torch.ones(1000)
    action, log_prob, _ = sample_gaussian(mean, std, -0.5, 0.5)
    assert action.min() == -0.5 and action.max() == 0.5
    clamped_lp = torch.distributions.Normal(mean, std).log_prob(action)
    inside = action.abs() < 0.5
    assert torch.allclose(log_prob[inside], clamped_lp[inside])
    # Outside the range the score belongs to the farther, less likely draw.
    assert (log_prob[~inside] < clamped_lp[~inside]).all()


def test_policy_gradient_climbs_a_known_reward():
    """Maximise -(x - 1)^2 from 0. With a dead mean gradient this stays at 0."""
    torch.manual_seed(0)
    mean = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([mean], lr=0.05)
    for _ in range(200):
        x, lp, _ = sample_gaussian(mean.expand(64), torch.full((64,), 0.2))
        r = -(x - 1.0) ** 2
        loss = -(lp * (r - r.mean())).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert abs(mean.item() - 1.0) < 0.1


@pytest.mark.parametrize("module,train", [
    (reinforce, reinforce.train),
    (triad_train, triad_train.train_triads),
    (triad_train, triad_train.train_progressions),
    (cadence_progression_train,
     cadence_progression_train.train_cadence_progressions),
    (melody_train, melody_train.train_melodies),
    (rhythm_train, rhythm_train.train_rhythms),
    (melodic_rhythm_train, melodic_rhythm_train.train_melodic_rhythm),
    (counterpoint_train, counterpoint_train.train_counterpoint),
    (autoregressive_melody_train,
     autoregressive_melody_train.train_autoregressive_melody),
], ids=lambda v: getattr(v, "__name__", "").split(".")[-1])
def test_trainers_sample_through_the_shared_helper(module, train, tmp_path,
                                                   monkeypatch):
    """Trainers once kept private copies of the sampling code, and four of
    them had a zero mean gradient. rsample() is what made that possible."""
    def forbidden(*_a, **_k):
        raise AssertionError("rsample() used in a score-function trainer")
    monkeypatch.setattr(torch.distributions.Normal, "rsample", forbidden)
    train(n_steps=1, batch_size=4, out_dir=str(tmp_path))


def test_melody_training_improves_reward(tmp_path):
    history = melody_train.train_melodies(n_steps=150, lr=1e-3, log_every=149,
                                          out_dir=str(tmp_path))
    assert history[-1]["mean_reward"] > history[0]["mean_reward"] + 1.0


def test_pipeline_scores_with_the_trainers_default_weights():
    """evaluate() must report the reward that was actually optimised."""
    import inspect
    sig = inspect.signature(counterpoint_train.train_counterpoint).parameters
    kw = {k: sig[k].default for k in sig if k.endswith("_weight")}
    torch.manual_seed(0)
    v = PHASES["phase7"].build().sample(4)[0]
    np.testing.assert_allclose(_counterpoint(2)["score"](v),
                               counterpoint_train._score(v, **kw))
    assert math.isfinite(float(_counterpoint(2)["score"](v).mean()))
