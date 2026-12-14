from __future__ import annotations

import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import config
from .. import graphs as gr
from ..env import paths, process_budget
from ..logit import audit
from ..tabular import fit_predict
from ..train import cfg_list, metrics, train_eval

PF_RANGE = {("case33", "bolted"): (0.2, 10.0), ("case118", "bolted"): (10.0, 500.0), ("case33", "hif"): (0.005, 0.2), ("case118", "hif"): (0.5, 10.0)}
NOISE = {"low": (0.001, 0.05), "base": (0.002, 0.1), "high": (0.005, 0.25)}
N_REGIONS = 20


def _net(name: str):
    import pandapower.networks as pn

    return pn.case33bw() if name == "case33" else pn.case118()


def topology(net) -> tuple[list, dict]:
    pos = {b: i for i, b in enumerate(net.bus.index)}
    e = {tuple(sorted((pos[r.from_bus], pos[r.to_bus]))) for _, r in net.line[net.line.in_service].iterrows()}
    e |= {tuple(sorted((pos[r.hv_bus], pos[r.lv_bus]))) for _, r in net.trafo[net.trafo.in_service].iterrows()}
    return sorted(x for x in e if x[0] != x[1]), pos


def line_classes(name: str, net) -> tuple[dict, int]:
    lines = list(net.line[net.line.in_service].index)
    if name == "case33":
        return {l: c + 1 for c, l in enumerate(lines)}, len(lines) + 1
    from sklearn.cluster import SpectralClustering

    e, pos = topology(net)
    a = gr.adjacency(e, len(net.bus)) + 1e-6
    lab = SpectralClustering(N_REGIONS, affinity="precomputed", random_state=0).fit_predict(a)
    raw = {l: int(lab[pos[net.line.at[l, "from_bus"]]]) for l in lines}
    ids = {r: i + 1 for i, r in enumerate(sorted(set(raw.values())))}
    return {l: ids[raw[l]] for l in lines}, len(ids) + 1


def _simulate_class(args) -> tuple[np.ndarray, np.ndarray, int]:
    import pandapower as pp

    warnings.filterwarnings("ignore")
    name, regime, c, n = args
    rng = np.random.default_rng([sum(map(ord, name)), sum(map(ord, regime)), c])
    net = _net(name)
    k = len(net.bus)
    lc, ncls = line_classes(name, net)
    pool = [l for l, v in lc.items() if v == c]
    lp, lq = net.load.p_mw.values.copy(), net.load.q_mvar.values.copy()
    nb0, nl0, ns0 = len(net.bus), len(net.line), len(net.shunt)
    xs, meta, fails = [], [], 0
    while len(xs) < n and fails < 50 * n:
        s = rng.uniform(0.6, 1.2) * rng.uniform(0.8, 1.2, len(lp))
        net.load.p_mw, net.load.q_mvar = lp * s, lq * s
        try:
            pp.runpp(net, numba=False)
        except Exception:
            fails += 1
            continue
        pre = np.stack([net.res_bus.vm_pu.values[:k], net.res_bus.va_degree.values[:k]], 1)
        line, alpha, rf = -1, np.nan, np.nan
        if c == 0:
            s2 = s * rng.uniform(0.9, 1.1, len(lp))
            net.load.p_mw, net.load.q_mvar = lp * s2, lq * s2
        else:
            line = pool[rng.integers(len(pool))]
            alpha = rng.uniform(0.1, 0.9)
            pf = float(np.exp(rng.uniform(*np.log(PF_RANGE[(name, regime)]))))
            fb, tb, length = net.line.at[line, "from_bus"], net.line.at[line, "to_bus"], net.line.at[line, "length_km"]
            vn = net.bus.at[fb, "vn_kv"]
            mid = pp.create_bus(net, vn_kv=vn)
            prm = {q: net.line.at[line, q] for q in ("r_ohm_per_km", "x_ohm_per_km", "c_nf_per_km", "max_i_ka")}
            pp.create_line_from_parameters(net, fb, mid, alpha * length, **prm)
            pp.create_line_from_parameters(net, mid, tb, (1 - alpha) * length, **prm)
            net.line.at[line, "in_service"] = False
            pp.create_shunt(net, mid, q_mvar=0.0, p_mw=pf)
            rf = vn**2 / pf
        ok = True
        try:
            pp.runpp(net, numba=False, max_iteration=30)
            dur = np.stack([net.res_bus.vm_pu.values[:k], net.res_bus.va_degree.values[:k]], 1)
        except Exception:
            ok = False
        if c:
            net.shunt.drop(net.shunt.index[ns0:], inplace=True)
            net.line.drop(net.line.index[nl0:], inplace=True)
            net.bus.drop(net.bus.index[nb0:], inplace=True)
            net.line.at[line, "in_service"] = True
        net.load.p_mw, net.load.q_mvar = lp, lq
        if not ok:
            fails += 1
            continue
        xs.append(np.concatenate([pre, dur], 1).astype(np.float32))
        meta.append((line, alpha, rf))
    return np.stack(xs), np.array(meta, float), fails


def _simulate_all(tasks: list[tuple], workers: int, log=print) -> list:
    while True:
        if workers <= 1:
            return [_simulate_class(t) for t in tasks]
        try:
            with ProcessPoolExecutor(min(workers, len(tasks))) as ex:
                return list(ex.map(_simulate_class, tasks))
        except BrokenProcessPool:
            workers //= 2
            log(f"   power simulation: a worker died (memory), retrying with {workers} processes")


def dataset_path(grid: str, regime: str) -> Path:
    return paths().data / "power" / f"{grid}_{regime}_{config.active()['power']['npc']}.npz"


def prepare(workers: int | None = None, log=print) -> list[Path]:
    p = config.active()["power"]
    out = []
    for grid in p["grids"]:
        for regime in p["regimes"]:
            dst = dataset_path(grid, regime)
            art = paths().artifacts / "power" / dst.name
            out.append(dst)
            if dst.exists():
                continue
            if art.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(art, dst)
                continue
            net = _net(grid)
            e, _ = topology(net)
            _, ncls = line_classes(grid, net)
            t0 = time.time()
            res = _simulate_all([(grid, regime, c, p["npc"]) for c in range(ncls)], workers or process_budget(), log)
            x = np.concatenate([r[0] for r in res])
            y = np.concatenate([np.full(len(r[0]), c) for c, r in enumerate(res)])
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, X=x, y=y, meta=np.concatenate([r[1] for r in res]), E=np.array(e), ncls=ncls)
            art.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(dst, art)
            log(f"power {grid}/{regime}: {x.shape} in {time.time() - t0:.0f}s, failures {sum(r[2] for r in res)}")
    return out


@lru_cache(maxsize=4)
def raw(grid: str, regime: str) -> dict:
    return dict(np.load(dataset_path(grid, regime)))


@lru_cache(maxsize=8)
def noisy(grid: str, regime: str, noise: str) -> np.ndarray:
    d = raw(grid, regime)
    x = d["X"].copy()
    sv, sa = NOISE[noise]
    r = np.random.default_rng([sum(map(ord, grid)), sum(map(ord, regime)), sum(map(ord, noise))])
    x[..., [0, 2]] += r.normal(0, sv, x[..., [0, 2]].shape).astype(np.float32)
    x[..., [1, 3]] += r.normal(0, sa, x[..., [1, 3]].shape).astype(np.float32)
    return x


def split(y: np.ndarray, rep: int, fold: int, m: int):
    nv = config.active()["power"]["nval"]
    tr, va, te = [], [], []
    for c in np.unique(y):
        ids = np.random.default_rng([rep, int(c)]).permutation(np.flatnonzero(y == c))
        f = len(ids) // 5
        test = ids[fold * f : (fold + 1) * f]
        rest = np.random.default_rng([rep, fold, int(c)]).permutation(np.setdiff1d(ids, test))
        va += rest[:nv].tolist()
        tr += rest[nv : nv + m].tolist()
        te += test.tolist()
    return np.array(tr), np.array(va), np.array(te)


def observed_mask(k: int, obs: float, rep: int) -> np.ndarray:
    if obs >= 1:
        return np.ones(k, bool)
    msk = np.zeros(k, bool)
    msk[np.random.default_rng(777 + rep).permutation(k)[: int(round(obs * k))]] = True
    return msk


@lru_cache(maxsize=2)
def data(grid: str, regime: str, noise: str, rep: int, fold: int, m: int, obs: float, view: str):
    d = raw(grid, regime)
    x, y = noisy(grid, regime, noise), d["y"]
    tr, va, te = split(y, rep, fold, m)
    k = x.shape[1]
    f = np.stack([x[..., 0], x[..., 1], x[..., 2] - x[..., 0], x[..., 3] - x[..., 1]], -1)
    mu, sd = f[tr].mean(0, keepdims=True), f[tr].std(0, keepdims=True) + 1e-6
    z = (f - mu) / sd
    msk = observed_mask(k, obs, rep)
    if view == "drop":
        z = z[:, msk, :]
    else:
        z[:, ~msk, :] = 0
        z = np.concatenate([z, np.broadcast_to(msk[None, :, None].astype(np.float32), z.shape[:2] + (1,))], -1)
    z = z.astype(np.float32)
    return z[tr], y[tr], z[va], y[va], z[te], y[te]


def base_edges(grid: str, regime: str, obs: float, view: str, rep: int) -> tuple[list, int]:
    d = raw(grid, regime)
    e = [tuple(v) for v in d["E"].tolist()]
    k = d["X"].shape[1]
    if view == "drop" and obs < 1:
        msk = observed_mask(k, obs, rep)
        return gr.kron_reduce(e, k, msk), int(msk.sum())
    return e, k


def graph(grid, regime, name, rep, fold, m, obs, view, xtr, draw: int = 0) -> tuple[list, int]:
    e, k = base_edges(grid, regime, obs, view, rep)
    rng = np.random.default_rng([rep, fold, m, draw, 303])
    if name == "grid":
        return e, k
    if name == "complete":
        return gr.all_pairs(k), k
    if name in ("none", "-", "learned"):
        return [], k
    if name == "rand_deg":
        return gr.rand_degree(e, rng), k
    if name == "rand_cnt":
        return gr.rand_count(len(e), k, rng), k
    if name == "corr":
        return gr.corr_graph(xtr[:, :, 2], len(e)), k
    if name == "grid2hop":
        return gr.two_hop(e, k), k
    raise ValueError(name)


@lru_cache(maxsize=1)
def _case33_near() -> np.ndarray:
    net = _net("case33")
    lc, ncls = line_classes("case33", net)
    ends = {c: {net.line.at[l, "from_bus"], net.line.at[l, "to_bus"]} for l, c in lc.items()}
    near = np.eye(ncls, dtype=bool)
    for a, ea in ends.items():
        for b, eb in ends.items():
            near[a, b] = bool(ea & eb)
    return near


def hop_metric(grid: str, regime: str, pred: np.ndarray, y: np.ndarray) -> dict:
    if grid != "case33":
        return {}
    return {"hop1_acc": float(_case33_near()[pred, y].mean())}


def _key(j):
    return j["grid"], j["regime"], j["noise"], j["rep"], j["fold"], j["m"], j["obs"], j["view"]


def job_net(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(*_key(j))
    ncls = int(raw(j["grid"], j["regime"])["ncls"])
    e, k = graph(j["grid"], j["regime"], j["graph"], j["rep"], j["fold"], j["m"], j["obs"], j["view"], xtr)
    recover = base_edges(j["grid"], j["regime"], j["obs"], j["view"], j["rep"])[0] if (j["model"] in ("learned", "ftt") or j["graph"] in ("complete", "none")) else None
    out = train_eval(j["model"], e, k, xtr, ytr, xva, yva, xte, yte, ncls, cfg_list()[j["cfg"]], 1000 * j["rep"] + 10 * j["fold"] + j["m"] + j.get("vseed", 0),
                     evaluate=j["phase"] != "tune", keep_pred=True, recover=recover if j["phase"] != "tune" else None)
    out.pop("per_class_f1", None)
    if "_pred" in out:
        out.update(hop_metric(j["grid"], j["regime"], out.pop("_pred"), yte))
    return out


def job_tab(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(*_key(j))
    ncls = int(raw(j["grid"], j["regime"])["ncls"])
    xa, ya = np.concatenate([xtr, xva]), np.concatenate([ytr, yva])
    pp, nctx = fit_predict(j["model"], xa.reshape(len(xa), -1), ya, xte.reshape(len(xte), -1), ncls, 10 * j["rep"] + j["fold"] + j.get("vseed", 0))
    out = metrics(pp, yte, ncls)
    out.pop("per_class_f1")
    out.update(hop_metric(j["grid"], j["regime"], pp.argmax(1), yte), n_context=nctx)
    return out


def job_audit(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(*_key(j))
    ncls = int(raw(j["grid"], j["regime"])["ncls"])
    xa, ya = np.concatenate([xtr, xva]), np.concatenate([ytr, yva])
    e, _ = graph(j["grid"], j["regime"], j["graph"], j["rep"], j["fold"], j["m"], j["obs"], j["view"], xa, j.get("draw", 0))
    out = metrics(audit(xa[:, :, 2], ya, xte[:, :, 2], yte, e, ncls), yte, ncls)
    out.pop("per_class_f1")
    out["edges"] = len(e)
    return out
