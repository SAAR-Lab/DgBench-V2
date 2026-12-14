from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from . import config
from .train import device


def stratified_subsample(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    if len(y) <= cap:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    quota = np.maximum(1, np.floor(counts / len(y) * cap).astype(int))
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), min(q, n), replace=False) for c, q, n in zip(classes, quota, counts)])
    return np.sort(idx)


@lru_cache(maxsize=None)
def available(name: str) -> bool:
    if name in ("rf", "hgb", "logreg"):
        return True
    if os.environ.get(f"DGB_DISABLE_{name.upper()}") == "1":
        return False
    try:
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(60, 4)), np.arange(60) % 3
        _make(name, 0, 3).fit(x, y).predict_proba(x[:5])
        return True
    except Exception as e:
        print(f"{name} unavailable: {str(e).splitlines()[0][:200]}")
        return False


def _make(name: str, seed: int, ncls: int):
    prof = config.active()["train"]
    dev = device()
    if name == "tabicl":
        from tabicl import TabICLClassifier

        return TabICLClassifier(n_estimators=prof.get("tabicl_estimators", 8), device=dev, random_state=seed,
                                allow_auto_download=os.environ.get("HF_HUB_OFFLINE") != "1")
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier

        return TabPFNClassifier(device=dev, random_state=seed, ignore_pretraining_limits=True)
    raise ValueError(name)


def fit_predict(name: str, xa: np.ndarray, ya: np.ndarray, xt: np.ndarray, ncls: int, seed: int) -> tuple[np.ndarray, int]:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cap = config.active()["train"]["tab_context"]
    if name == "rf":
        mdl = RandomForestClassifier(500, n_jobs=int(os.environ.get("DGB_TAB_JOBS", "1")), random_state=seed)
    elif name == "hgb":
        mdl = HistGradientBoostingClassifier(max_iter=300, random_state=seed)
    elif name == "logreg":
        mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    else:
        idx = stratified_subsample(ya, cap, seed)
        xa, ya = xa[idx], ya[idx]
        mdl = _make(name, seed, ncls)
    mdl.fit(xa, ya)
    p = np.zeros((len(xt), ncls))
    cls = np.asarray(mdl.classes_)
    p[:, cls] = np.concatenate([mdl.predict_proba(xt[s : s + 4000]) for s in range(0, len(xt), 4000)])
    return p, int(len(ya))
