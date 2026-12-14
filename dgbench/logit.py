from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .train import device


def products(z: np.ndarray, edges: Sequence[tuple[int, int]]) -> np.ndarray:
    if not edges:
        return z
    e = np.asarray(edges)
    return np.hstack([z, z[:, e[:, 0]] * z[:, e[:, 1]]])


def fit_logit(x: np.ndarray, y: np.ndarray, ncls: int, c_reg: float = 1e4, max_iter: int = 500, standardize: bool = False, dev: str | None = None):
    dev = dev or device()
    xt = torch.as_tensor(x, dtype=torch.float64, device=dev)
    mu = xt.mean(0, keepdim=True) if standardize else torch.zeros(1, xt.shape[1], dtype=torch.float64, device=dev)
    sd = xt.std(0, keepdim=True).clamp_min(1e-8) if standardize else torch.ones(1, xt.shape[1], dtype=torch.float64, device=dev)
    xt = (xt - mu) / sd
    yt = torch.as_tensor(y, dtype=torch.long, device=dev)
    n, p = xt.shape
    w = torch.zeros(p, ncls, dtype=torch.float64, device=dev, requires_grad=True)
    b = torch.zeros(ncls, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=20, line_search_fn="strong_wolfe")
    lam = 1.0 / (c_reg * n)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xt @ w + b, yt) + 0.5 * lam * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"w": w.detach(), "b": b.detach(), "mu": mu, "sd": sd}


def predict_logit(model: dict, x: np.ndarray) -> np.ndarray:
    xt = (torch.as_tensor(x, dtype=torch.float64, device=model["w"].device) - model["mu"]) / model["sd"]
    return torch.softmax(xt @ model["w"] + model["b"], -1).cpu().numpy()


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def audit(za: np.ndarray, ya: np.ndarray, zt: np.ndarray, yt: np.ndarray, edges, ncls: int, c_reg: float = 1.0) -> np.ndarray:
    m = fit_logit(products(za, edges), ya, ncls, c_reg=c_reg, standardize=True)
    return predict_logit(m, products(zt, edges))
