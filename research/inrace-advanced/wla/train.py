"""Shared torch training loop: AdamW, early stopping on whole inner-validation races, best-state restore."""

from __future__ import annotations

import copy
import os
import random
import time

import numpy as np
import torch


DEVICE = torch.device(os.getenv("WLA_DEVICE", "cpu"))


def to_dev(obj):
    """Move tensors (or a dict of tensors) to DEVICE; numpy arrays and other values are left alone."""
    if isinstance(obj, dict):
        return {k: to_dev(v) for k, v in obj.items()}
    return obj.to(DEVICE) if torch.is_tensor(obj) else obj


def cpu_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def right_pad(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left-padded window index [N, L] (-1 pad) -> right-padded (valid steps first) + lengths."""
    lens = (idx >= 0).sum(1)
    out = np.full_like(idx, -1)
    L = idx.shape[1]
    for n_valid in np.unique(lens):
        m = lens == n_valid
        out[m, :n_valid] = idx[m, L - n_valid:]
    return out, lens.astype(np.int64)


class Windows:
    """Gathers history windows from a feature matrix; padding index -1 -> an all-zero row."""

    def __init__(self, X: np.ndarray, idx_left: np.ndarray):
        self.X = torch.from_numpy(np.vstack([X, np.zeros((1, X.shape[1]), np.float32)]))
        r, lens = right_pad(idx_left)
        self.idx = torch.from_numpy(np.where(r < 0, len(X), r))
        self.lens = torch.from_numpy(lens)

    def get(self, rows):
        rows = torch.as_tensor(rows)
        return self.X[self.idx[rows]], self.lens[rows]


def fit(model, train_step, val_loss, n_batches, lr=1e-3, weight_decay=1e-4, epochs=50, patience=7, log=None, max_minutes=None):
    """train_step(batch_i) -> loss tensor; val_loss() -> float. Returns curves; model holds the best state."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, wait, curves = float("inf"), None, 0, []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        order = range(n_batches)  # train_step reshuffles its own rows when b == 0
        total = 0.0
        for b in order:
            opt.zero_grad()
            loss = train_step(int(b))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
        model.eval()
        with torch.no_grad():
            v = float(val_loss())
        curves.append({"epoch": epoch, "train_loss": total / max(n_batches, 1), "val_loss": v, "seconds": time.time() - t0})
        if log:
            log(curves[-1])
        if v < best - 1e-6:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
        if max_minutes and (time.time() - t0) / 60 > max_minutes:
            curves[-1]["stopped"] = "time budget"
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"curves": curves, "best_val_loss": best, "best_epoch": int(np.argmin([c["val_loss"] for c in curves])),
            "train_seconds": time.time() - t0}  # fmt: skip


def train_epochs(model, train_step, n_batches, epochs, lr=1e-3, weight_decay=1e-4):
    """Fixed-length training (used to refit on the full history with the early-stopped epoch count)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    t0, curve = time.time(), []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for b in range(n_batches):
            opt.zero_grad()
            loss = train_step(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
        curve.append({"epoch": epoch, "train_loss": total / max(n_batches, 1), "seconds": time.time() - t0})
    return curve


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
