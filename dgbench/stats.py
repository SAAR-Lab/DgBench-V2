from __future__ import annotations

import math

import numpy as np
from scipy import stats


def nb_ttest(d, ratio: float = 0.25, margin: float = 0.02) -> dict:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    j = len(d)
    nan = {"mean": float(d.mean()) if j else np.nan, "lo": np.nan, "hi": np.nan, "lo90": np.nan, "hi90": np.nan, "p": np.nan, "J": j,
           "se": np.nan, "mdd": np.nan, "margin_min": np.nan, "tost_p": np.nan, "equiv": False}
    if j < 2:
        return nan
    sd = d.std(ddof=1)
    se = math.sqrt((1 / j + ratio) * sd**2)
    if not se > 0:
        return dict(nan, se=0.0, lo=d.mean(), hi=d.mean(), lo90=d.mean(), hi90=d.mean(), p=0.0 if d.mean() else 1.0, margin_min=abs(d.mean()))
    m = d.mean()
    df = j - 1
    q95, q90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    lo90, hi90 = m - q90 * se, m + q90 * se
    tost = max(stats.t.sf((m + margin) / se, df), stats.t.sf((margin - m) / se, df))
    return {"mean": m, "lo": m - q95 * se, "hi": m + q95 * se, "lo90": lo90, "hi90": hi90, "p": float(2 * stats.t.sf(abs(m / se), df)), "J": j,
            "se": se, "mdd": (q95 + stats.t.ppf(0.8, df)) * se, "margin_min": max(-lo90, hi90), "tost_p": float(tost), "equiv": bool(tost < 0.05)}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    if not len(q):
        return out
    o = np.argsort(q)
    adj = np.empty_like(q)
    adj[o] = np.minimum(1, np.maximum.accumulate(q[o] * (len(q) - np.arange(len(q)))))
    out[ok] = adj
    return out


def random_effects(means, ses) -> dict:
    y, s = np.asarray(means, float), np.asarray(ses, float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    if len(y) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "tau2": np.nan, "k": 0, "p": np.nan, "i2": np.nan}
    w = 1 / s**2
    fe = (w * y).sum() / w.sum()
    q = (w * (y - fe) ** 2).sum()
    df = len(y) - 1
    c = w.sum() - (w**2).sum() / w.sum()
    tau2 = max(0.0, (q - df) / c) if df > 0 and c > 0 else 0.0
    wr = 1 / (s**2 + tau2)
    m = (wr * y).sum() / wr.sum()
    se = math.sqrt(1 / wr.sum())
    return {"mean": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "tau2": tau2, "k": int(len(y)), "p": float(2 * stats.norm.sf(abs(m / se))),
            "i2": float(max(0.0, (q - df) / q)) if q > 0 else 0.0, "se": se, "weights": (wr / wr.sum()).round(4).tolist()}


def slope_vs_inv_n(n, gap) -> dict:
    x, y = 1 / np.asarray(n, float), np.asarray(gap, float)
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan}
    r = stats.linregress(x[ok], y[ok])
    return {"slope": r.slope, "intercept": r.intercept, "r2": r.rvalue**2, "slope_se": r.stderr}
