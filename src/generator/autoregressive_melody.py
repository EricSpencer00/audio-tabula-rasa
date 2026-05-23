"""
Phase-11 autoregressive melody generator.

A GRU emits N notes one at a time, conditioning each next-note
distribution on the embedding of the previous note(s). Same Phase-3
log-frequency Gaussian policy at each step, just temporally
unrolled — this is the architecture you reach for when you want
*motif* structure (repeated subsequences) to be learnable.

Output shape after sampling: (B, N) log-frequencies in [F_MIN, F_MAX].
"""
import math

import torch
import torch.nn as nn

from src.generator.melody_generator import _build_scale_table, _snap_to_scale


class AutoregressiveMelodyGenerator(nn.Module):
    F_MIN = 110.0
    F_MAX = 880.0

    def __init__(self, hidden: int = 96, n_notes: int = 16,
                 init_noise_dim: int = 8,
                 freq_std_clamp: float = 1.0,
                 scale_snap: float = 0.0,
                 scale_degrees: tuple = (0, 2, 4, 5, 7, 9, 11),
                 scale_root: int = -9):
        super().__init__()
        self.n_notes = n_notes
        self.hidden = hidden
        self.init_noise_dim = init_noise_dim
        self._log_lo = math.log(self.F_MIN)
        self._log_hi = math.log(self.F_MAX)
        self._freq_std_clamp = freq_std_clamp
        self.scale_snap = scale_snap
        self._scale_table = _build_scale_table(scale_degrees, scale_root)

        # Initial hidden state is conditioned on a latent z so the
        # generator can produce different "melodies" given different
        # z's. Without z, all melodies collapse to the same trajectory.
        self.init_proj = nn.Sequential(
            nn.Linear(init_noise_dim, hidden),
            nn.Tanh(),
        )
        # Input at each step is the previous note (1 scalar in
        # normalized log-freq) + position embedding
        self.position_emb = nn.Embedding(n_notes, 8)
        self.gru = nn.GRUCell(input_size=1 + 8, hidden_size=hidden)
        self.out_proj = nn.Linear(hidden, 2)   # mean, log_std

    def _expand_init(self, batch_size: int, device: str):
        z = torch.randn(batch_size, self.init_noise_dim, device=device)
        h = self.init_proj(z)
        return h

    def sample(self, batch_size: int, device: str = "cpu"):
        h = self._expand_init(batch_size, device)
        # Bootstrap with a neutral starting "note" embedding
        prev_log = torch.zeros(batch_size, 1, device=device)
        notes = []
        log_probs = []
        for t in range(self.n_notes):
            pos = torch.full((batch_size,), t, dtype=torch.long, device=device)
            pe = self.position_emb(pos)
            inp = torch.cat([prev_log, pe], dim=1)
            h = self.gru(inp, h)
            params = self.out_proj(h)
            mean_raw = params[:, 0]
            log_std = params[:, 1].clamp(min=-4.0, max=self._freq_std_clamp)
            mean = (torch.sigmoid(mean_raw)
                    * (self._log_hi - self._log_lo)
                    + self._log_lo)
            std = torch.exp(log_std)
            dist = torch.distributions.Normal(mean, std)
            sample_log = dist.rsample().detach().clamp(min=self._log_lo, max=self._log_hi)
            if self.scale_snap > 0:
                # Snap unsqueezed to (B, 1, ...) to match _snap_to_scale's
                # expected shape (operates on last dim).
                snapped = _snap_to_scale(sample_log.unsqueeze(0),
                                         self._scale_table).squeeze(0)
                sample_log = ((1 - self.scale_snap) * sample_log
                              + self.scale_snap * snapped)
            log_probs.append(dist.log_prob(sample_log))
            # Feed the normalized log-freq as the next input
            prev_log = ((sample_log - self._log_lo)
                        / (self._log_hi - self._log_lo)).unsqueeze(-1)
            notes.append(torch.exp(sample_log))

        freqs = torch.stack(notes, dim=1)
        per_note_lp = torch.stack(log_probs, dim=1)
        log_prob = per_note_lp.sum(dim=-1)
        self._last_per_note_lp = per_note_lp
        return freqs, log_prob

    def entropy_at(self, batch_size: int, device: str = "cpu"):
        """Quick estimate of the policy's entropy over a fresh batch."""
        h = self._expand_init(batch_size, device)
        prev_log = torch.zeros(batch_size, 1, device=device)
        total_entropy = 0.0
        for t in range(self.n_notes):
            pos = torch.full((batch_size,), t, dtype=torch.long, device=device)
            pe = self.position_emb(pos)
            inp = torch.cat([prev_log, pe], dim=1)
            h = self.gru(inp, h)
            params = self.out_proj(h)
            mean_raw = params[:, 0]
            log_std = params[:, 1].clamp(min=-4.0, max=1.0)
            mean = (torch.sigmoid(mean_raw)
                    * (self._log_hi - self._log_lo)
                    + self._log_lo)
            std = torch.exp(log_std)
            dist = torch.distributions.Normal(mean, std)
            total_entropy = total_entropy + dist.entropy().mean()
            # Use the dist mean as the next input — deterministic
            sample_log = mean
            prev_log = ((sample_log - self._log_lo)
                        / (self._log_hi - self._log_lo)).unsqueeze(-1)
        return total_entropy / self.n_notes


class ExpressiveAutoregressiveMelodyGenerator(nn.Module):
    """AR generator that emits (freq, dur, vel) per step.

    Combines the position-aware GRU of ``AutoregressiveMelodyGenerator``
    with the expressive output shape of ``ExpressiveMelodyGenerator``, so
    the theory judge's rhythm/dynamics/tension modules (which need
    durations and velocities) contribute to the composite score.

    ``sample()`` returns ``(combined, log_prob)`` where ``combined`` has
    shape ``(B, 3*n_notes)`` laid out as ``[freqs | durations | velocities]``.
    ``_last_per_note_lp`` is ``freq_lp + dur_lp`` (velocities are
    deterministic).
    """

    F_MIN, F_MAX = 110.0, 880.0
    DUR_MIN, DUR_MAX = 0.10, 0.80
    VEL_MIN, VEL_MAX = 0.3, 1.0

    def __init__(self, hidden: int = 128, n_notes: int = 16,
                 init_noise_dim: int = 16,
                 freq_std_clamp: float = 1.0,
                 scale_snap: float = 0.0,
                 scale_degrees: tuple = (0, 2, 4, 5, 7, 9, 11),
                 scale_root: int = -9):
        super().__init__()
        self.n_notes = n_notes
        self.hidden = hidden
        self.init_noise_dim = init_noise_dim
        self._log_lo = math.log(self.F_MIN)
        self._log_hi = math.log(self.F_MAX)
        self._log_dur_lo = math.log(self.DUR_MIN)
        self._log_dur_hi = math.log(self.DUR_MAX)
        self._freq_std_clamp = freq_std_clamp
        self.scale_snap = scale_snap
        self._scale_table = _build_scale_table(scale_degrees, scale_root)

        self.init_proj = nn.Sequential(
            nn.Linear(init_noise_dim, hidden),
            nn.Tanh(),
        )
        # Position embedding + previous (freq, dur, vel) normalized scalars
        self.position_emb = nn.Embedding(n_notes, 8)
        self.gru = nn.GRUCell(input_size=3 + 8, hidden_size=hidden)
        self.freq_head = nn.Linear(hidden, 2)   # mean, log_std
        self.dur_head = nn.Linear(hidden, 2)    # mean, log_std
        self.vel_head = nn.Linear(hidden, 1)    # deterministic sigmoid

    def _expand_init(self, batch_size: int, device: str):
        z = torch.randn(batch_size, self.init_noise_dim, device=device)
        return self.init_proj(z)

    def sample(self, batch_size: int, device: str = "cpu"):
        h = self._expand_init(batch_size, device)
        prev_freq = torch.zeros(batch_size, 1, device=device)
        prev_dur = torch.zeros(batch_size, 1, device=device)
        prev_vel = torch.zeros(batch_size, 1, device=device)
        freqs, durs, vels = [], [], []
        freq_lps, dur_lps = [], []
        freq_ents, dur_ents = [], []
        for t in range(self.n_notes):
            pos = torch.full((batch_size,), t, dtype=torch.long, device=device)
            pe = self.position_emb(pos)
            inp = torch.cat([prev_freq, prev_dur, prev_vel, pe], dim=1)
            h = self.gru(inp, h)

            fp = self.freq_head(h)
            freq_mean = (torch.sigmoid(fp[:, 0])
                         * (self._log_hi - self._log_lo) + self._log_lo)
            freq_std = torch.exp(fp[:, 1].clamp(-4.0, self._freq_std_clamp))
            fd = torch.distributions.Normal(freq_mean, freq_std)
            log_freq = fd.rsample().detach().clamp(self._log_lo, self._log_hi)
            if self.scale_snap > 0:
                snapped = _snap_to_scale(log_freq.unsqueeze(0),
                                         self._scale_table).squeeze(0)
                log_freq = ((1 - self.scale_snap) * log_freq
                            + self.scale_snap * snapped)
            freq_lps.append(fd.log_prob(log_freq))
            freq_ents.append(fd.entropy())

            dp = self.dur_head(h)
            dur_mean = (torch.sigmoid(dp[:, 0])
                        * (self._log_dur_hi - self._log_dur_lo)
                        + self._log_dur_lo)
            dur_std = torch.exp(dp[:, 1].clamp(-4.0, 0.0))
            dd = torch.distributions.Normal(dur_mean, dur_std)
            log_dur = dd.rsample().detach().clamp(self._log_dur_lo, self._log_dur_hi)
            dur_lps.append(dd.log_prob(log_dur))
            dur_ents.append(dd.entropy())

            vel = (torch.sigmoid(self.vel_head(h).squeeze(-1))
                   * (self.VEL_MAX - self.VEL_MIN) + self.VEL_MIN)

            freq_hz = torch.exp(log_freq)
            dur_s = torch.exp(log_dur)
            freqs.append(freq_hz)
            durs.append(dur_s)
            vels.append(vel)

            # Feed normalized values into next step.
            prev_freq = ((log_freq - self._log_lo)
                         / (self._log_hi - self._log_lo)).unsqueeze(-1)
            prev_dur = ((log_dur - self._log_dur_lo)
                        / (self._log_dur_hi - self._log_dur_lo)).unsqueeze(-1)
            prev_vel = ((vel - self.VEL_MIN)
                        / (self.VEL_MAX - self.VEL_MIN)).unsqueeze(-1)

        freqs_t = torch.stack(freqs, dim=1)
        durs_t = torch.stack(durs, dim=1)
        vels_t = torch.stack(vels, dim=1)
        combined = torch.cat([freqs_t, durs_t, vels_t], dim=-1)

        freq_lp = torch.stack(freq_lps, dim=1)   # (B, N)
        dur_lp = torch.stack(dur_lps, dim=1)
        per_note_lp = freq_lp + dur_lp
        log_prob = per_note_lp.sum(-1)
        self._last_per_note_lp = per_note_lp
        # (B, N) — sum of freq + dur entropy per step. Used by training
        # loop for an entropy bonus that fights premature policy collapse.
        self._last_entropy = (torch.stack(freq_ents, dim=1)
                              + torch.stack(dur_ents, dim=1))
        return combined, log_prob
