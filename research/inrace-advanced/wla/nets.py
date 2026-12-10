"""Torch networks for both tracks (real LSTM/GRU/Transformer/GNN/TFT, CPU friendly sizes).

Shared input convention for a batch of driver rows:
  x    [N, L, F]  float, history window oldest -> newest, right-padded (valid steps first)
  lens [N]        number of valid steps (>= 1; the last valid step is lap t)
  cats [N, 3]     DriverId/TeamId/EventName indices of lap t (0 = unknown)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CatEmbed(nn.Module):
    def __init__(self, sizes: list[int], dim: int = 4):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(s, dim, padding_idx=0) for s in sizes])
        self.out_dim = dim * len(sizes)

    def forward(self, cats):
        return torch.cat([e(cats[:, i]) for i, e in enumerate(self.embs)], -1)


def last_step(x, lens):
    return x[torch.arange(x.shape[0], device=x.device), lens.to(x.device) - 1]


# ---------------------------------------------------------------- driver encoders


class MLPEncoder(nn.Module):
    """mode='current' uses only lap t; mode='flat' flattens the whole window plus its padding mask."""

    def __init__(self, n_feat, lookback, hidden, dropout, mode="current"):
        super().__init__()
        self.mode, self.lookback = mode, lookback
        d_in = n_feat if mode == "current" else (n_feat + 1) * lookback
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))  # fmt: skip
        self.out_dim = hidden

    def forward(self, x, lens):
        if self.mode == "current":
            return self.net(last_step(x, lens))
        n, L, _ = x.shape
        mask = (torch.arange(L, device=x.device)[None, :] < lens.to(x.device)[:, None]).float()
        return self.net(torch.cat([x * mask[..., None], mask[..., None]], -1).reshape(n, -1))


class RNNEncoder(nn.Module):
    def __init__(self, n_feat, hidden, layers, dropout, cell="lstm"):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_feat, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out_dim = hidden

    def forward(self, x, lens):
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if isinstance(h, tuple) else h
        return self.drop(h[-1])  # hidden state of the last valid step, never carried across races


class TransformerEncoder(nn.Module):
    """Small causal temporal encoder; position = lap distance from t (0 = current)."""

    def __init__(self, n_feat, lookback, hidden, layers, dropout, heads=4):
        super().__init__()
        self.inp = nn.Linear(n_feat, hidden)
        self.pos = nn.Embedding(lookback, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_dim = hidden
        self.lookback = lookback

    def forward(self, x, lens):
        n, L, _ = x.shape
        steps = torch.arange(L, device=x.device)[None, :]
        dist = (lens.to(x.device)[:, None] - 1 - steps).clamp(min=0, max=self.lookback - 1)  # laps before t
        h = self.inp(x) + self.pos(dist)
        pad = steps >= lens.to(x.device)[:, None]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        h = self.enc(h, mask=causal, src_key_padding_mask=pad)
        return last_step(h, lens)


# ---------------------------------------------------------------- Track A: snapshot model


class SnapshotScorer(nn.Module):
    """Driver encoder + shared scorer. Winner: masked softmax per snapshot. Podium: independent sigmoid."""

    def __init__(self, encoder, cat_sizes, hidden, dropout):
        super().__init__()
        self.encoder = encoder
        self.cat = CatEmbed(cat_sizes)
        self.head = nn.Sequential(nn.Linear(encoder.out_dim + self.cat.out_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))  # fmt: skip

    def forward(self, x, lens, cats, snap_mask, **_):
        # x: [B*D valid rows ...] flattened over valid entries of snap_mask
        h = torch.cat([self.encoder(x, lens), self.cat(cats)], -1)
        s = self.head(h).squeeze(-1)
        out = torch.full(snap_mask.shape, -1e9, device=s.device)
        out[snap_mask] = s
        return out


class LinearScorer(nn.Module):
    """Conditional logit: linear score of the current-lap features, softmax within the snapshot."""

    def __init__(self, n_feat):
        super().__init__()
        self.lin = nn.Linear(n_feat, 1)

    def forward(self, x, lens, cats, snap_mask, **_):
        s = self.lin(last_step(x, lens)).squeeze(-1)
        out = torch.full(snap_mask.shape, -1e9, device=s.device)
        out[snap_mask] = s
        return out


class GNNScorer(nn.Module):
    """Current-state driver graph. Edges: self-loop, car ahead, car behind, teammate.

    Edge features: differences of standardized GapToLeader / PaceRel3 / Position plus edge type.
    Aggregation is a masked mean, so the model is equivariant to driver order.
    """

    EDGE_TYPES = 4

    def __init__(self, n_feat, cat_sizes, hidden, dropout, layers=2, edge_idx=(0, 1, 2)):
        super().__init__()
        self.cat = CatEmbed(cat_sizes)
        self.inp = nn.Linear(n_feat + self.cat.out_dim, hidden)
        self.edge_idx = list(edge_idx)
        e_dim = len(self.edge_idx) + self.EDGE_TYPES
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(hidden + e_dim, hidden), nn.ReLU()) for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, lens, cats, snap_mask, pos=None, team=None, **_):
        B, D = snap_mask.shape
        cur = last_step(x, lens)
        node = torch.zeros(B, D, cur.shape[-1] + self.cat.out_dim, device=cur.device)
        node[snap_mask] = torch.cat([cur, self.cat(cats)], -1)
        h = F.relu(self.inp(node))
        m = snap_mask
        pair = m[:, :, None] & m[:, None, :]
        eye = torch.eye(D, dtype=torch.bool, device=x.device)[None]
        ahead = (pos[:, :, None] - 1 == pos[:, None, :]) & pair  # j is directly ahead of i
        behind = (pos[:, :, None] + 1 == pos[:, None, :]) & pair
        mate = (team[:, :, None] == team[:, None, :]) & (team[:, :, None] > 0) & pair & ~eye
        types = torch.stack([eye & pair, ahead, behind, mate], -1).float()  # [B, D, D, 4]
        adj = types.sum(-1) > 0
        feats = node[..., self.edge_idx]
        efeat = torch.cat([feats[:, None, :, :] - feats[:, :, None, :], types], -1)  # j relative to i
        for msg, upd in zip(self.msg, self.upd):
            hj = h[:, None, :, :].expand(B, D, D, h.shape[-1])
            mm = msg(torch.cat([hj, efeat], -1)) * adj[..., None]
            agg = mm.sum(2) / adj.sum(2, keepdim=True).clamp(min=1)
            h = self.drop(F.relu(upd(torch.cat([h, agg], -1)))) * m[..., None]
        s = self.head(h).squeeze(-1)
        return s.masked_fill(~m, -1e9)


# ---------------------------------------------------------------- Track B: sequence-to-one regressors


class SeqRegressor(nn.Module):
    def __init__(self, encoder, cat_sizes, n_out, hidden, dropout, n_cls_heads=0):
        super().__init__()
        self.encoder = encoder
        self.cat = CatEmbed(cat_sizes)
        self.head = nn.Sequential(nn.Linear(encoder.out_dim + self.cat.out_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_out))  # fmt: skip

    def forward(self, x, lens, cats):
        return self.head(torch.cat([self.encoder(x, lens), self.cat(cats)], -1))


# ---------------------------------------------------------------- Temporal Fusion Transformer


class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, -1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    """Gated residual network (Lim et al. 2021, eq. 2-4) with optional static context."""

    def __init__(self, d_in, d_hidden, d_out, dropout, d_ctx=0):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_ctx, d_hidden, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.glu = GLU(d_hidden, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.fc2(F.elu(h))
        return self.norm(self.skip(x) + self.glu(self.drop(h)))


class VariableSelection(nn.Module):
    """Per-variable GRN embeddings + softmax selection weights conditioned on static context."""

    def __init__(self, n_vars, d_var, d_model, dropout, d_ctx=0):
        super().__init__()
        self.n_vars = n_vars
        self.var_grns = nn.ModuleList([GRN(d_var, d_model, d_model, dropout) for _ in range(n_vars)])
        self.weight_grn = GRN(n_vars * d_var, d_model, n_vars, dropout, d_ctx)

    def forward(self, xs, c=None):
        # xs: list of n_vars tensors [..., d_var]
        flat = torch.cat(xs, -1)
        if c is not None and flat.dim() == 3:
            c = c[:, None, :].expand(-1, flat.shape[1], -1)
        w = torch.softmax(self.weight_grn(flat, c), -1)  # [..., n_vars]
        emb = torch.stack([g(x) for g, x in zip(self.var_grns, xs)], -2)  # [..., n_vars, d_model]
        return (w[..., None] * emb).sum(-2), w


class TFT(nn.Module):
    """Temporal Fusion Transformer for direct one-step (or fixed-H) forecasting from a history window.

    Inputs are split by availability:
      static   : DriverId/TeamId/EventName embeddings + pre-race strength (grid, quali gap, team form)
      observed : time-varying values known only up to lap t (positions, gaps, pace, tyre age, flags, weather)
      known    : values known in advance for every lap in the window and for t+h (race progress / laps
                 remaining / lap index); NO future tyres, weather, pit or SC are used.
    Components: static covariate encoders (4 contexts), variable selection networks, LSTM encoder with
    static-initialised state, gated skip + add&norm, static enrichment, interpretable multi-head
    attention with causal + padding mask, position-wise GRN, and a dense output head.
    """

    def __init__(self, cat_sizes, n_static_num, n_observed, n_known, n_out, d_model=32, heads=4, dropout=0.1):
        super().__init__()
        self.cat = nn.ModuleList([nn.Embedding(s, d_model, padding_idx=0) for s in cat_sizes])
        self.static_num = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_static_num)])
        self.obs = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_observed)])
        self.known = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_known)])
        n_static = len(cat_sizes) + n_static_num
        self.static_vsn = VariableSelection(n_static, d_model, d_model, dropout)
        self.ctx_select, self.ctx_enrich, self.ctx_h, self.ctx_c = (GRN(d_model, d_model, d_model, dropout) for _ in range(4))
        self.hist_vsn = VariableSelection(n_observed + n_known, d_model, d_model, dropout, d_ctx=d_model)
        self.fut_vsn = VariableSelection(n_known, d_model, d_model, dropout, d_ctx=d_model)
        self.lstm_enc = nn.LSTM(d_model, d_model, batch_first=True)
        self.lstm_dec = nn.LSTM(d_model, d_model, batch_first=True)
        self.post_lstm_gate = GLU(d_model, d_model)
        self.post_lstm_norm = nn.LayerNorm(d_model)
        self.enrich = GRN(d_model, d_model, d_model, dropout, d_ctx=d_model)
        self.heads = heads
        self.d_head = d_model // heads
        self.q = nn.Linear(d_model, self.d_head * heads)
        self.k = nn.Linear(d_model, self.d_head * heads)
        self.v = nn.Linear(d_model, self.d_head)  # shared value projection = interpretable attention
        self.attn_out = nn.Linear(self.d_head, d_model)
        self.post_attn_gate = GLU(d_model, d_model)
        self.post_attn_norm = nn.LayerNorm(d_model)
        self.pos_grn = GRN(d_model, d_model, d_model, dropout)
        self.final_gate = GLU(d_model, d_model)
        self.final_norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_out)
        self.drop = nn.Dropout(dropout)
        self.last_attention = None
        self.last_weights = None

    def forward(self, static_num, cats, observed, known_hist, known_fut, lens):
        """static_num [N,S]; cats [N,3]; observed [N,L,O]; known_hist [N,L,K]; known_fut [N,1,K]."""
        N, L, _ = observed.shape
        s_vars = [e(cats[:, i]) for i, e in enumerate(self.cat)] + [f(static_num[:, i:i + 1]) for i, f in enumerate(self.static_num)]
        s, s_w = self.static_vsn(s_vars)
        c_sel, c_enr, c_h, c_c = self.ctx_select(s), self.ctx_enrich(s), self.ctx_h(s), self.ctx_c(s)
        h_vars = [f(observed[..., i:i + 1]) for i, f in enumerate(self.obs)] + [f(known_hist[..., i:i + 1]) for i, f in enumerate(self.known)]
        hist, h_w = self.hist_vsn(h_vars, c_sel)
        f_vars = [f(known_fut[..., i:i + 1]) for i, f in enumerate(self.known)]
        fut, _ = self.fut_vsn(f_vars, c_sel)
        packed = nn.utils.rnn.pack_padded_sequence(hist, lens.cpu(), batch_first=True, enforce_sorted=False)
        enc_out, (hn, cn) = self.lstm_enc(packed, (c_h[None], c_c[None]))
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(enc_out, batch_first=True, total_length=L)
        dec_out, _ = self.lstm_dec(fut, (hn, cn))
        seq_in = torch.cat([hist, fut], 1)
        seq = torch.cat([enc_out, dec_out], 1)
        seq = self.post_lstm_norm(seq_in + self.post_lstm_gate(self.drop(seq)))
        enr = self.enrich(seq, c_enr[:, None, :].expand(-1, seq.shape[1], -1))
        # attention: only the decoder (forecast) position is needed as query
        T = L + 1
        steps = torch.arange(T, device=seq.device)[None, :]
        valid = (steps < lens.to(seq.device)[:, None]) | (steps == L)
        q = self.q(enr[:, -1:, :]).view(N, 1, self.heads, self.d_head).transpose(1, 2)
        k = self.k(enr).view(N, T, self.heads, self.d_head).transpose(1, 2)
        v = self.v(enr)  # [N, T, d_head] shared across heads
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.d_head)  # [N, H, 1, T]
        att = att.masked_fill(~valid[:, None, None, :], -1e9)
        att = torch.softmax(att, -1)
        self.last_attention = att.detach().mean(1)
        self.last_weights = {"static": s_w.detach(), "historical": h_w.detach()}
        ctx = (att.mean(1)) @ v  # mean over heads of head-specific weights on shared values
        a = self.attn_out(ctx)  # [N, 1, d]
        x = self.post_attn_norm(enr[:, -1:, :] + self.post_attn_gate(self.drop(a)))
        x = self.pos_grn(x)
        x = self.final_norm(seq[:, -1:, :] + self.final_gate(x))
        return self.out(x[:, 0])
