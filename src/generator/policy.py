"""
The one place where a Gaussian policy is sampled and scored.

REINFORCE needs d(log_prob)/d(params) with the action held *constant*.
Two easy mistakes break that, and both have been made in this repo:

  1. ``x = dist.rsample(); dist.log_prob(x)`` without a detach. Then
     x = mean + std * eps, so (x - mean) / std = eps and log_prob no
     longer depends on the mean: its gradient is exactly zero.
  2. Clamping (or scale-snapping) x and scoring the *modified* value.
     The policy never proposed that value, so the score-function
     estimator is biased whenever a sample leaves the range.

``sample_gaussian`` avoids both: it draws a constant action, scores that
raw draw, and treats the clamp as part of the environment.
"""
import torch


def sample_gaussian(mean: torch.Tensor, std: torch.Tensor, lo=None, hi=None):
    """Sample ``Normal(mean, std)`` for a score-function gradient.

    Returns ``(action, log_prob, entropy)``, each shaped like ``mean``.
    ``action`` is clamped to ``[lo, hi]`` when bounds are given;
    ``log_prob`` always refers to the unclamped draw.
    """
    dist = torch.distributions.Normal(mean, std)
    raw = dist.sample()
    log_prob = dist.log_prob(raw)
    action = raw
    if lo is not None or hi is not None:
        action = torch.clamp(raw, min=lo, max=hi)
    return action, log_prob, dist.entropy()
