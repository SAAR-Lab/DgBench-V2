from __future__ import annotations

import copy
import math
import os
import random
from contextlib import nullcontext
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .graphs import adjacency
from .models import build

SPACE = {"lr": [1e-3, 3e-3, 1e-2], "d": [32, 64, 128], "layers": [1, 2, 3], "p": [0.0, 0.1, 0.3], "wd": [1e-5, 1e-4, 1e-3]}
DEFAULT_CFG = {"lr": 3e-3, "d": 64, "layers": 2, "p": 0.1, "wd": 1e-4}
_STATE: dict = {"device": None}


def configs(n: int, seed: int = 12345) -> list[dict]:
    r = random.Random(seed)
    out = [dict(DEFAULT_CFG)]
    while len(out) < n:
        c = {k: r.choice(v) for k, v in SPACE.items()}
        if c not in out:
            out.append(c)
    return out


def cfg_list() -> list[dict]:
    return configs(config.active()["train"]["n_cfg"])


def device() -> str:
    if _STATE["device"] is None:
        _STATE["device"] = os.environ.get("DGB_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    return _STATE["device"]


def set_device(dev: str) -> None:
    _STATE["device"] = dev
    os.environ["DGB_DEVICE"] = dev
    if dev.startswith("cuda"):
        torch.cuda.set_device(torch.device(dev))


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s % 2**32)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _amp(dev: str):
    dt = os.environ.get("DGB_AMP", "")
    if not dev.startswith("cuda") or dt in ("", "none"):
        return nullcontext(), None
    dtype = torch.bfloat16 if dt == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    return torch.autocast("cuda", dtype=dtype), scaler


def fit(model: nn.Module, xtr, ytr, xva, yva, lr: float, wd: float, epochs: int, patience: int, batch: int, min_steps: int, weights=None):
    dev = device()
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    xt, yt = torch.as_tensor(xtr, device=dev), torch.as_tensor(ytr, device=dev, dtype=torch.long)
    xv, yv = torch.as_tensor(xva, device=dev), torch.as_tensor(yva, device=dev, dtype=torch.long)
    w = torch.as_tensor(weights, device=dev, dtype=torch.float32) if weights is not None else None
    n = len(xt)
    steps = max(1, math.ceil(n / batch))
    max_ep = max(epochs, math.ceil(min_steps / steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max_ep)
    ctx, scaler = _amp(dev)
    best, state, wait, ep = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
    for ep in range(max_ep):
        model.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, batch):
            ix = perm[s : s + batch]
            opt.zero_grad(set_to_none=True)
            with ctx:
                loss = F.cross_entropy(model(xt[ix]).float(), yt[ix], weight=w)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        sched.step()
        model.eval()
        with torch.no_grad(), ctx:
            vl = sum(F.cross_entropy(model(xv[s : s + 4096]).float(), yv[s : s + 4096], reduction="sum").item() for s in range(0, len(xv), 4096)) / len(xv)
        if not math.isfinite(vl):
            break
        if vl < best - 1e-4:
            best, state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait > patience and (ep + 1) * steps >= min_steps:
                break
    model.load_state_dict(state)
    model.eval()
    return model, best, ep + 1


@torch.no_grad()
def predict(model: nn.Module, x) -> np.ndarray:
    dev = next(model.parameters()).device
    ctx, _ = _amp(str(dev))
    out = []
    for s in range(0, len(x), 4096):
        with ctx:
            out.append(F.softmax(model(torch.as_tensor(x[s : s + 4096], device=dev)).float(), -1).cpu())
    return torch.cat(out).numpy()


def metrics(p: np.ndarray, y: np.ndarray, ncls: int, exclude: Sequence[int] | None = None) -> dict:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    p = np.clip(p, 1e-7, 1)
    p = p / p.sum(1, keepdims=True)
    pred = p.argmax(1)
    labels = list(range(ncls))
    present = np.bincount(y, minlength=ncls) > 0
    out = {
        "macro_f1": float(f1_score(y, pred, labels=np.flatnonzero(present), average="macro", zero_division=0)),
        "acc": float((pred == y).mean()),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "logloss": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "brier": float(((p - np.eye(ncls)[y]) ** 2).sum(1).mean()),
        "per_class_f1": [round(float(v), 4) for v in f1_score(y, pred, labels=labels, average=None, zero_division=0)],
    }
    if exclude:
        keep = ~np.isin(y, exclude)
        labs = [c for c in np.flatnonzero(present) if c not in exclude]
        out["macro_f1_excl"] = float(f1_score(y[keep], pred[keep], labels=labs, average="macro", zero_division=0))
    return out


def train_eval(model: str, edges, k: int, xtr, ytr, xva, yva, xte, yte, ncls: int, cfg: dict, seed: int, enc: str = "linear", weights=None,
               evaluate: bool = True, exclude=None, keep_pred: bool = False, recover=None) -> dict:
    tr = config.active()["train"]
    seed_all(seed)
    net = build(model, adjacency(edges, k), xtr.shape[2], ncls, cfg, enc)
    net, vl, ep = fit(net, xtr, ytr, xva, yva, lr=cfg["lr"], wd=cfg["wd"], epochs=tr["epochs"], patience=tr["patience"], batch=tr["batch"],
                      min_steps=tr["min_steps"], weights=weights)
    out = {"val_loss": float(vl), "epochs": int(ep), "params": int(sum(p.numel() for p in net.parameters())), "edges": len(edges), "n_train": int(len(ytr))}
    if evaluate:
        pt = predict(net, xte)
        out.update(metrics(pt, yte, ncls, exclude))
        out["n_test"] = int(len(yte))
        if keep_pred:
            out["_pred"] = pt.argmax(1)
        if recover is not None and hasattr(net, "edge_scores"):
            from .graphs import edge_recovery

            xs = torch.as_tensor(xva[:1024], device=next(net.parameters()).device)
            sc = net.edge_scores(xs)
            if sc is not None:
                out.update(edge_recovery(sc, recover))
    del net
    if device().startswith("cuda"):
        torch.cuda.empty_cache()
    return out
