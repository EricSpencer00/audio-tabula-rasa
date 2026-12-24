"""Integration tests for theory judge training pipeline.

Runs minimal training steps to verify the full loop:
generator -> theory judge -> per-note REINFORCE -> weight update.

These tests are fast (~1s each) since theory scoring doesn't render audio.
"""
import numpy as np
import pytest
import torch
from pathlib import Path

from src.generator.chord_generator import (
    ChordProgressionGenerator, TriadGenerator,
)
from src.generator.counterpoint_generator import CounterpointGenerator
from src.generator.melodic_rhythm_generator import MelodicRhythmGenerator
from src.generator.melody_generator import (
    ExpressiveMelodyGenerator, MelodyGenerator,
)
from src.generator.autoregressive_melody import (
    AutoregressiveMelodyGenerator, ExpressiveAutoregressiveMelodyGenerator,
)
from src.generator.rhythm_generator import RhythmGenerator
from src.generator.toy_generator import ToyIntervalGenerator
from src.generator.interval_generator import IntervalGenerator
from src.train.rlaif_train import _ADAPTERS, _render_and_score


class _TheoryJudgeForTest:
    """Minimal theory judge matching the real _TheoryJudge interface."""
    is_theory = True

    def score(self, data, output_format="freqs"):
        from src.reward.theory_judge import (
            theory_reward, theory_reward_breakdown, theory_reward_per_note,
        )
        per_note = None
        if output_format == "voices":
            freqs_flat = data.flatten()
            score = theory_reward(freqs_flat, voices=data)
            breakdown = theory_reward_breakdown(freqs_flat, voices=data)
            per_note = theory_reward_per_note(freqs_flat)
        elif output_format == "expressive":
            n = len(data) // 3
            f, d, v = data[:n], data[n:2*n], data[2*n:]
            score = theory_reward(f, durations=d, velocities=v)
            breakdown = theory_reward_breakdown(f, durations=d, velocities=v)
            per_note = theory_reward_per_note(f, durations=d, velocities=v)
        else:
            score = theory_reward(data)
            breakdown = theory_reward_breakdown(data)
            per_note = theory_reward_per_note(data)
        critique = " | ".join(f"{k}={val:.2f}" for k, val in breakdown.items())
        return type("R", (), {"score": score, "critique": critique,
                              "per_note": per_note})()


class TestRenderAndScore:
    """Test _render_and_score with theory judge for all output formats."""

    def test_expressive_format(self):
        adapter = _ADAPTERS["melody_v7"]
        gen = adapter.build()
        torch.manual_seed(0)
        with torch.no_grad():
            freqs, _ = gen.sample(2)
        scores, phys, critiques, pn = _render_and_score(
            freqs.numpy(), adapter, _TheoryJudgeForTest())
        assert scores.shape == (2,)
        assert phys.shape == (2,)
        assert len(critiques) == 2
        assert pn is not None
        assert pn.shape == (2, 16)

    def test_voices_format(self):
        adapter = _ADAPTERS["counterpoint"]
        gen = adapter.build()
        torch.manual_seed(0)
        with torch.no_grad():
            freqs, _ = gen.sample(2)
        scores, phys, critiques, pn = _render_and_score(
            freqs.numpy(), adapter, _TheoryJudgeForTest())
        assert scores.shape == (2,)
        assert pn is not None

    def test_freqs_format(self):
        adapter = _ADAPTERS["melody"]
        gen = adapter.build()
        torch.manual_seed(0)
        with torch.no_grad():
            freqs, _ = gen.sample(2)
        scores, phys, critiques, pn = _render_and_score(
            freqs.numpy(), adapter, _TheoryJudgeForTest())
        assert scores.shape == (2,)
        assert pn is not None


class TestTrainingStep:
    """Test a single REINFORCE training step with theory judge."""

    def test_expressive_training_step(self):
        """Full forward-score-backward cycle for expressive generator."""
        adapter = _ADAPTERS["melody_v7"]
        gen = adapter.build()
        gen._freq_std_clamp = -2.0
        gen.scale_snap = 0.8
        opt = torch.optim.Adam(gen.parameters(), lr=1e-3)

        torch.manual_seed(42)
        params_before = {k: v.clone() for k, v in gen.named_parameters()}

        freqs, log_prob = gen.sample(4)
        freqs_np = freqs.detach().cpu().numpy()

        scores, phys, critiques, per_note_rewards = _render_and_score(
            freqs_np, adapter, _TheoryJudgeForTest())

        rewards = scores + 0.05 * phys
        adv = rewards - rewards.mean()

        per_note_lp = getattr(gen, "_last_per_note_lp", None)
        assert per_note_lp is not None, "Expressive generator must have per-note LP"
        assert per_note_rewards is not None

        pn_adv = torch.tensor(per_note_rewards, dtype=torch.float32)
        pn_adv = (pn_adv - pn_adv.mean()) / max(float(pn_adv.std()), 0.01)
        per_note_loss = -(per_note_lp * pn_adv).sum(-1).mean()
        scalar_loss = -(log_prob * torch.tensor(adv)).mean()
        loss = 0.3 * scalar_loss + 0.7 * per_note_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        # Verify weights actually changed
        changed = False
        for k, v in gen.named_parameters():
            if not torch.allclose(params_before[k], v):
                changed = True
                break
        assert changed, "Weights should update after training step"

    def test_scale_snap_produces_in_key(self):
        """With scale_snap=1.0, all notes should be perfectly in key."""
        from src.reward.theory_judge import key_adherence, SCALES
        adapter = _ADAPTERS["melody_v7"]
        gen = adapter.build()
        gen.scale_snap = 1.0

        torch.manual_seed(0)
        with torch.no_grad():
            combined, _ = gen.sample(1)
        arr = combined[0].numpy()
        f = arr[:16]
        ka = key_adherence(f, root_hz=261.63, scale=SCALES["major"])
        assert ka > 0.99, f"With scale_snap=1.0, key_adherence should be ~1.0, got {ka}"

    def test_freq_std_clamp_reduces_spread(self):
        """Clamping freq std should reduce pitch spread across samples."""
        adapter = _ADAPTERS["melody_v7"]

        gen_wide = adapter.build()
        gen_tight = adapter.build()
        gen_tight._freq_std_clamp = -2.0

        torch.manual_seed(0)
        with torch.no_grad():
            wide, _ = gen_wide.sample(10)
        torch.manual_seed(0)
        with torch.no_grad():
            tight, _ = gen_tight.sample(10)

        # Compare frequency spread (std across samples for each note position)
        wide_f = wide[:, :16].numpy()
        tight_f = tight[:, :16].numpy()
        assert tight_f.std() < wide_f.std(), \
            "Tighter std clamp should reduce frequency spread"


class TestAutoregressiveTheoryTraining:
    """Tests for AutoregressiveMelodyGenerator + theory judge wiring.

    The AR generator is position-aware (GRU + position embedding) so it
    should learn cadence patterns the Gaussian feedforward cannot.
    Required for that experiment: per-note log-probs, freq-std clamp, and
    scale-snap parity with melody_v7.
    """

    def test_per_note_log_prob_exposed(self):
        adapter = _ADAPTERS["autoregressive"]
        gen = adapter.build()
        torch.manual_seed(0)
        freqs, log_prob = gen.sample(3)
        pn_lp = getattr(gen, "_last_per_note_lp", None)
        assert pn_lp is not None, \
            "AutoregressiveMelodyGenerator must expose _last_per_note_lp"
        assert pn_lp.shape == (3, 16)
        # Per-note LPs should sum to the scalar log_prob (within float tol).
        assert torch.allclose(pn_lp.sum(-1), log_prob, atol=1e-4)

    def test_freq_std_clamp_reduces_spread(self):
        """Use one generator and toggle the clamp — isolates the clamp's
        effect from random init differences."""
        adapter = _ADAPTERS["autoregressive"]
        gen = adapter.build()

        torch.manual_seed(0)
        with torch.no_grad():
            wide, _ = gen.sample(30)
        gen._freq_std_clamp = -2.0
        torch.manual_seed(0)
        with torch.no_grad():
            tight, _ = gen.sample(30)

        assert tight.numpy().std() < wide.numpy().std(), \
            "Tighter std clamp should reduce frequency spread"

    def test_scale_snap_produces_in_key(self):
        from src.reward.theory_judge import key_adherence, SCALES
        adapter = _ADAPTERS["autoregressive"]
        gen = adapter.build()
        gen.scale_snap = 1.0

        torch.manual_seed(0)
        with torch.no_grad():
            freqs, _ = gen.sample(1)
        ka = key_adherence(freqs[0].numpy(), root_hz=261.63,
                           scale=SCALES["major"])
        assert ka > 0.99, \
            f"With scale_snap=1.0, key_adherence should be ~1.0, got {ka}"

    def test_training_step_runs(self):
        """Full forward-score-backward cycle for AR generator + theory judge."""
        adapter = _ADAPTERS["autoregressive"]
        gen = adapter.build()
        gen._freq_std_clamp = -2.0
        gen.scale_snap = 0.8
        opt = torch.optim.Adam(gen.parameters(), lr=1e-3)

        torch.manual_seed(7)
        params_before = {k: v.clone() for k, v in gen.named_parameters()}

        freqs, log_prob = gen.sample(4)
        freqs_np = freqs.detach().cpu().numpy()

        scores, phys, critiques, per_note_rewards = _render_and_score(
            freqs_np, adapter, _TheoryJudgeForTest())

        rewards = scores + 0.05 * phys
        adv = rewards - rewards.mean()

        per_note_lp = getattr(gen, "_last_per_note_lp", None)
        assert per_note_lp is not None
        assert per_note_rewards is not None
        assert per_note_lp.shape == per_note_rewards.shape

        pn_adv = torch.tensor(per_note_rewards, dtype=torch.float32)
        pn_adv = (pn_adv - pn_adv.mean()) / max(float(pn_adv.std()), 0.01)
        per_note_loss = -(per_note_lp * pn_adv).sum(-1).mean()
        scalar_loss = -(log_prob * torch.tensor(adv)).mean()
        loss = 0.3 * scalar_loss + 0.7 * per_note_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        changed = any(not torch.allclose(params_before[k], v)
                      for k, v in gen.named_parameters())
        assert changed, "Weights should update after training step"


class TestReinforceGradientFlow:
    """Regression test for the rsample-without-detach bug.

    Without ``.detach()`` between ``rsample()`` and ``log_prob``,
    ``sample = mean + std*eps`` keeps gradient through ``mean``, so
    ``log_prob = -log(std*sqrt(2pi)) - eps^2/2`` is independent of
    ``mean`` and ``d(log_prob)/d(mean) = 0``. Every generator must
    produce non-zero gradients on its head when computing
    ``-log_prob.sum().backward()``.
    """

    @pytest.mark.parametrize("name,build,sample_kwargs", [
        ("toy", lambda: ToyIntervalGenerator(), {}),
        ("interval", lambda: IntervalGenerator(), {}),
        ("melody", lambda: MelodyGenerator(n_notes=8), {}),
        ("expressive_melody", lambda: ExpressiveMelodyGenerator(n_notes=8), {}),
        ("autoregressive",
         lambda: AutoregressiveMelodyGenerator(n_notes=8), {}),
        ("autoregressive_expressive",
         lambda: ExpressiveAutoregressiveMelodyGenerator(n_notes=8), {}),
        ("counterpoint",
         lambda: CounterpointGenerator(n_voices=2, n_notes=4), {}),
        ("triad", lambda: TriadGenerator(), {}),
        ("chord_progression",
         lambda: ChordProgressionGenerator(n_chords=2, n_voices=3), {}),
        ("rhythm", lambda: RhythmGenerator(n_onsets=4), {}),
        ("melodic_rhythm",
         lambda: MelodicRhythmGenerator(n_notes=4), {}),
    ])
    def test_reinforce_gradient_nonzero(self, name, build, sample_kwargs):
        torch.manual_seed(0)
        gen = build()
        out = gen.sample(2, **sample_kwargs)
        # All sample() returns end with log_prob; extract it.
        log_prob = out[-1]

        loss = -log_prob.sum()
        loss.backward()

        total_norm = 0.0
        for n, p in gen.named_parameters():
            if p.grad is not None:
                total_norm += float(p.grad.norm()) ** 2
        total_norm = total_norm ** 0.5
        assert total_norm > 1e-4, (
            f"{name}: total gradient norm {total_norm:.2e} ~ 0 — REINFORCE "
            "score-function gradient is dead. rsample() likely not detached "
            "before log_prob."
        )


class TestAutoregressiveExpressiveTheoryTraining:
    """ExpressiveAutoregressiveMelodyGenerator: AR over (freq, dur, vel).

    Combines AR position awareness (for contour + cadence) with the
    expressive output shape (so rhythm_analysis, tension_resolution, and
    dynamic_shaping reward modules are non-zero). Adapter name:
    ``autoregressive_expressive``.
    """

    def test_combined_shape_and_layout(self):
        adapter = _ADAPTERS["autoregressive_expressive"]
        gen = adapter.build()
        torch.manual_seed(0)
        with torch.no_grad():
            combined, log_prob = gen.sample(3)
        n = gen.n_notes
        assert combined.shape == (3, 3 * n)
        assert log_prob.shape == (3,)
        f = combined[:, :n].numpy()
        d = combined[:, n:2 * n].numpy()
        v = combined[:, 2 * n:].numpy()
        # Frequencies within [F_MIN, F_MAX]
        assert (f >= gen.F_MIN - 1e-3).all() and (f <= gen.F_MAX + 1e-3).all()
        # Durations within [DUR_MIN, DUR_MAX]
        assert (d >= gen.DUR_MIN - 1e-3).all() and (d <= gen.DUR_MAX + 1e-3).all()
        # Velocities within [VEL_MIN, VEL_MAX]
        assert (v >= gen.VEL_MIN - 1e-3).all() and (v <= gen.VEL_MAX + 1e-3).all()

    def test_per_note_log_prob_exposed(self):
        adapter = _ADAPTERS["autoregressive_expressive"]
        gen = adapter.build()
        torch.manual_seed(0)
        combined, log_prob = gen.sample(3)
        pn_lp = getattr(gen, "_last_per_note_lp", None)
        assert pn_lp is not None, \
            "ExpressiveAutoregressiveMelodyGenerator must expose _last_per_note_lp"
        assert pn_lp.shape == (3, gen.n_notes)
        # Per-note LPs should sum to the scalar log_prob (within float tol).
        # Both freq + dur contribute (velocities are deterministic, no LP).
        assert torch.allclose(pn_lp.sum(-1), log_prob, atol=1e-3)

    def test_output_format_is_expressive(self):
        """Adapter must declare expressive format so theory judge uses dur/vel."""
        adapter = _ADAPTERS["autoregressive_expressive"]
        assert adapter.output_format == "expressive"

    def test_scale_snap_produces_in_key(self):
        from src.reward.theory_judge import key_adherence, SCALES
        adapter = _ADAPTERS["autoregressive_expressive"]
        gen = adapter.build()
        gen.scale_snap = 1.0

        torch.manual_seed(0)
        with torch.no_grad():
            combined, _ = gen.sample(1)
        f = combined[0, :gen.n_notes].numpy()
        ka = key_adherence(f, root_hz=261.63, scale=SCALES["major"])
        assert ka > 0.99, \
            f"With scale_snap=1.0, key_adherence should be ~1.0, got {ka}"

    def test_rhythm_and_dynamics_modules_nonzero(self):
        """Composite reward must include the expressive-only modules now
        that the AR generator emits durations and velocities."""
        from src.reward.theory_judge import theory_reward_breakdown
        adapter = _ADAPTERS["autoregressive_expressive"]
        gen = adapter.build()
        torch.manual_seed(0)
        with torch.no_grad():
            combined, _ = gen.sample(1)
        n = gen.n_notes
        arr = combined[0].numpy()
        f, d, v = arr[:n], arr[n:2 * n], arr[2 * n:]
        br = theory_reward_breakdown(f, durations=d, velocities=v)
        assert br.get("rhythm_analysis", 0.0) != 0.0, \
            "rhythm_analysis must contribute (durations now present)"
        assert br.get("dynamic_shaping", 0.0) != 0.0, \
            "dynamic_shaping must contribute (velocities now present)"

    def test_training_step_runs(self):
        """Full forward-score-backward cycle for expressive AR + theory."""
        adapter = _ADAPTERS["autoregressive_expressive"]
        gen = adapter.build()
        gen._freq_std_clamp = -2.0
        gen.scale_snap = 0.8
        opt = torch.optim.Adam(gen.parameters(), lr=1e-3)

        torch.manual_seed(7)
        params_before = {k: v.clone() for k, v in gen.named_parameters()}

        combined, log_prob = gen.sample(4)
        combined_np = combined.detach().cpu().numpy()

        scores, phys, critiques, per_note_rewards = _render_and_score(
            combined_np, adapter, _TheoryJudgeForTest())

        rewards = scores + 0.05 * phys
        adv = rewards - rewards.mean()

        per_note_lp = getattr(gen, "_last_per_note_lp", None)
        assert per_note_lp is not None
        assert per_note_rewards is not None
        assert per_note_lp.shape == per_note_rewards.shape

        pn_adv = torch.tensor(per_note_rewards, dtype=torch.float32)
        pn_adv = (pn_adv - pn_adv.mean()) / max(float(pn_adv.std()), 0.01)
        per_note_loss = -(per_note_lp * pn_adv).sum(-1).mean()
        scalar_loss = -(log_prob * torch.tensor(adv)).mean()
        loss = 0.3 * scalar_loss + 0.7 * per_note_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        changed = any(not torch.allclose(params_before[k], v)
                      for k, v in gen.named_parameters())
        assert changed, "Weights should update after training step"
