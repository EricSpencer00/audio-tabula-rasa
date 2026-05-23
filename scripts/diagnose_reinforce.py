"""Diagnose REINFORCE on AR + theory judge.

Prints reward stats, per-note advantage breakdown by position, gradient
norms by parameter group, and a snap-mixing log_prob trace.

Usage:
    python -m scripts.diagnose_reinforce
"""
import numpy as np
import torch

from src.generator.melody_generator import _snap_to_scale
from src.train.rlaif_train import _ADAPTERS, _TheoryJudge, _render_and_score


def _stats_step(gen, opt, judge, adapter, batch_size, running):
    rrm, rrv, rc = running
    freqs, log_prob = gen.sample(batch_size)
    judge_scores, phys, _, per_note_rewards = _render_and_score(
        freqs.detach().cpu().numpy(), adapter, judge)
    reward_np = judge_scores + 0.05 * phys
    rewards = torch.tensor(reward_np, dtype=torch.float32)
    for r in reward_np:
        rc += 1
        d = r - rrm
        rrm += d / rc
        rrv += d * (r - rrm)
    std = max(np.sqrt(rrv / rc), 0.01)
    adv = (rewards - rrm) / std

    pn_lp = gen._last_per_note_lp
    pn_adv = torch.tensor(per_note_rewards, dtype=torch.float32)
    pn_adv_norm = (pn_adv - pn_adv.mean()) / max(float(pn_adv.std()), 0.01)
    loss = (0.3 * -(log_prob * adv).mean()
            + 0.7 * -(pn_lp * pn_adv_norm).sum(-1).mean())
    opt.zero_grad()
    loss.backward()
    grads = {
        "gru": float(torch.norm(gen.gru.weight_ih.grad)),
        "pos": float(torch.norm(gen.position_emb.weight.grad)),
        "out": float(torch.norm(gen.out_proj.weight.grad))
                if hasattr(gen, "out_proj")
                else float(torch.norm(gen.freq_head.weight.grad)),
    }
    opt.step()
    return reward_np, adv, pn_lp, pn_adv_norm, per_note_rewards, grads, \
        (rrm, rrv, rc)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    judge = _TheoryJudge(pn_weights={"cadence": 5.0})

    for snap in (0.0, 0.8):
        print(f"\n=== AR with scale_snap={snap} ===")
        adapter = _ADAPTERS["autoregressive"]
        gen = adapter.build()
        gen._freq_std_clamp = -2.0
        gen.scale_snap = snap
        opt = torch.optim.Adam(gen.parameters(), lr=1e-4)
        running = (0.0, 1.0, 0)
        print(f'{"step":>4} {"R_mean":>7} {"R_std":>7} {"adv_std":>7} '
              f'{"gn_gru":>8} {"gn_pos":>8} {"gn_out":>8}')
        for step in range(3):
            reward_np, adv, pn_lp, pn_adv, pn_raw, grads, running = \
                _stats_step(gen, opt, judge, adapter, 16, running)
            print(f'{step:>4d} {reward_np.mean():>7.3f} {reward_np.std():>7.3f} '
                  f'{float(adv.std()):>7.3f} '
                  f'{grads["gru"]:>8.4f} {grads["pos"]:>8.4f} {grads["out"]:>8.4f}')

    # Trace the snap-mixing log_prob to show why snap=0 produces zero
    # gradients on means: rsample without detach makes
    # d(log_prob)/d(mean) cancel out (sample - mean reduces to std*eps
    # which has no mean dependence). Snap mixes in a non-differentiable
    # value, restoring a non-zero gradient through mean.
    print("\n=== Snap-mixing log_prob trace (scale_snap=0.8) ===")
    gen = _ADAPTERS["autoregressive"].build()
    gen._freq_std_clamp = -2.0
    gen.scale_snap = 0.8
    torch.manual_seed(42)
    h = gen._expand_init(2, "cpu")
    prev = torch.zeros(2, 1)
    pos = torch.zeros(2, dtype=torch.long)
    pe = gen.position_emb(pos)
    h_new = gen.gru(torch.cat([prev, pe], dim=1), h)
    params = gen.out_proj(h_new)
    mean_raw, log_std = params[:, 0], params[:, 1].clamp(-4.0, gen._freq_std_clamp)
    mean = torch.sigmoid(mean_raw) * (gen._log_hi - gen._log_lo) + gen._log_lo
    std = torch.exp(log_std)
    dist = torch.distributions.Normal(mean, std)
    sample = dist.rsample().clamp(gen._log_lo, gen._log_hi)
    snapped = _snap_to_scale(sample.unsqueeze(0), gen._scale_table).squeeze(0)
    mixed = 0.2 * sample + 0.8 * snapped
    print(f"mean:   {mean.detach().tolist()}")
    print(f"sample: {sample.detach().tolist()}  lp={dist.log_prob(sample).detach().tolist()}")
    print(f"mixed:  {mixed.detach().tolist()}  lp={dist.log_prob(mixed).detach().tolist()}")


if __name__ == "__main__":
    main()
