from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import stat
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import config
from .. import graphs as gr
from ..env import ensure_gfortran, paths, run
from ..logit import audit
from ..tabular import fit_predict
from ..train import cfg_list, metrics, train_eval

K, C = 52, 21
HARD = (3, 9, 15)
ASSETS = Path(__file__).resolve().parent.parent / "assets" / "tep"
BRAATZ_URL = "https://github.com/camaramm/tennessee-eastman-profBraatz.git"


def _works(exe: Path) -> bool:
    try:
        with tempfile.TemporaryDirectory() as t:
            res = subprocess.run([str(exe)], input="0 4243534565.0 1 20\n", text=True, cwd=t, capture_output=True, timeout=120)
            return res.returncode == 0 and (Path(t) / "run.dat").exists()
    except (OSError, subprocess.SubprocessError):
        return False


def simulator() -> Path:
    d = paths().data / "tep" / "sim"
    d.mkdir(parents=True, exist_ok=True)
    exe = d / "tesim_static"
    if not exe.exists():
        shutil.copy(ASSETS / "tesim_static", exe)
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    if _works(exe):
        return exe
    built = d / ("tesim.exe" if os.name == "nt" else "tesim")
    if built.exists() and _works(built):
        return built
    fc = ensure_gfortran()
    if not fc:
        raise RuntimeError("TEP simulator: the bundled Linux binary cannot run here and gfortran is unavailable. Run the simulation on "
                           "Linux (Kaggle, Colab, Narval), then import its archive or its artifacts/tep folder with IMPORT.")
    res = run([fc, "-O2", "-std=legacy", "-o", str(built), str(ASSETS / "temain_run.f"), str(ASSETS / "teprob.f")])
    if res.returncode or not _works(built):
        raise RuntimeError(f"TEP simulator: gfortran build failed: {res.stderr[-800:]}")
    return built


def dataset_name(p: dict) -> str:
    lo, hi = p["onset_range"]
    return f"tep_n{p['nrun']}_on{lo}-{hi}_post{p['post_onset']}"


def dataset_path(p: dict) -> Path:
    return paths().data / "tep" / dataset_name(p)


def prepare(workers: int | None = None, log=print) -> Path:
    p = config.active()["tep"]
    out = dataset_path(p)
    if (out / "X.npy").exists():
        return out
    art = paths().artifacts / "tep" / dataset_name(p)
    if (art / "X.npy").exists():
        shutil.copytree(art, out, dirs_exist_ok=True)
        return out
    exe = simulator()
    lo, hi = p["onset_range"]
    hours = math.ceil((hi + p["post_onset"]) / 20)
    rng = np.random.default_rng(20261214)
    jobs = [(c, r, float(2 * int(rng.integers(5 * 10**8, 2 * 10**9)) + 1), int(rng.integers(lo, hi + 1))) for c in range(C) for r in range(p["nrun"])]

    def one(job):
        c, _, s, onset = job
        with tempfile.TemporaryDirectory() as t:
            subprocess.run([str(exe)], input=f"{c} {s:.1f} {hours} {onset}\n", text=True, cwd=t, check=True, capture_output=True)
            return np.loadtxt(Path(t) / "run.dat", dtype=np.float32)

    t0 = time.time()
    with ThreadPoolExecutor(workers or os.cpu_count() or 2) as ex:
        xs = list(ex.map(one, jobs))
    x = np.stack(xs)
    if not np.isfinite(x).all():
        raise RuntimeError("TEP simulation produced non-finite values")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", x)
    np.savez(out / "meta.npz", y=np.array([j[0] for j in jobs]), seed=np.array([j[2] for j in jobs]), onset=np.array([j[3] for j in jobs]))
    art.mkdir(parents=True, exist_ok=True)
    for f in ("X.npy", "meta.npz"):
        shutil.copy(out / f, art / f)
    log(f"TEP: simulated {x.shape} in {time.time() - t0:.0f}s")
    return out


def prepare_benchmark(log=print) -> bool:
    d = paths().data / "tep" / "braatz"
    if (d / "d21_te.dat").exists():
        return True
    art = paths().artifacts / "tep" / "braatz"
    if (art / "d21_te.dat").exists():
        shutil.copytree(art, d, dirs_exist_ok=True)
        return True
    err = ""
    if shutil.which("git"):
        res = run(["git", "clone", "-q", "--depth", "1", BRAATZ_URL, str(d)])
        err = res.stderr[-200:]
    if not (d / "d21_te.dat").exists():
        err = _download_braatz(d) or err
    ok = (d / "d21_te.dat").exists()
    if ok:
        shutil.copytree(d, art, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))
    else:
        log(f"Braatz benchmark unavailable: {err}")
    return ok


def _download_braatz(d: Path) -> str:
    import io
    import urllib.request
    import zipfile

    for branch in ("master", "main"):
        url = BRAATZ_URL.removesuffix(".git") + f"/archive/refs/heads/{branch}.zip"
        try:
            raw = urllib.request.urlopen(url, timeout=60).read()
        except Exception as e:
            err = repr(e)[:200]
            continue
        d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for name in z.namelist():
                if name.endswith(".dat"):
                    (d / Path(name).name).write_bytes(z.read(name))
        return ""
    return err


@lru_cache(maxsize=1)
def raw():
    d = dataset_path(config.active()["tep"])
    meta = np.load(d / "meta.npz")
    return np.load(d / "X.npy", mmap_mode="r"), meta["y"], meta["onset"]


@lru_cache(maxsize=1)
def process_graph():
    g = json.loads((ASSETS / "tep_process_graph.json").read_text(encoding="utf-8"))
    idx = {n: i for i, n in enumerate(g["names"])}

    def ne(a, b):
        return tuple(sorted((idx[a], idx[b])))

    units = sorted({ne(a, b) for us in g["units"].values() for a, b in itertools.combinations(us, 2)})
    flows = sorted({ne(a, b) for a, b in g["flows"]})
    ctrl = sorted({ne(a, b) for a, b in g["control"]})
    proc = sorted(set(units) | set(flows) | set(ctrl))
    sub = {"units": units, "flows_ctrl": sorted(set(flows) | set(ctrl)), "units_flows": sorted(set(units) | set(flows)), "ctrl": ctrl,
           "units_ctrl": sorted(set(units) | set(ctrl))}
    return proc, sub


def split(rep: int, fold: int, m: int):
    p = config.active()["tep"]
    _, y, _ = raw()
    tr, va, te = [], [], []
    for c in range(C):
        ids = np.random.default_rng([rep, c]).permutation(np.flatnonzero(y == c))
        f = int(round(len(ids) * p["ntest_frac"]))
        test = ids[fold * f : (fold + 1) * f]
        rest = np.random.default_rng([rep, fold, c]).permutation(np.setdiff1d(ids, test))
        va += rest[: p["nval"]].tolist()
        tr += rest[p["nval"] : p["nval"] + m].tolist()
        te += test.tolist()
    return np.array(tr), np.array(va), np.array(te)


def windows(runs: np.ndarray, w: int):
    p = config.active()["tep"]
    x, y, onset = raw()
    xs, ys = [], []
    for r in runs:
        ends = np.arange(onset[r] + w - 1, onset[r] + p["post_onset"], p["stride"])
        seg = np.asarray(x[r])
        xs.append(np.stack([seg[e - w + 1 : e + 1].T for e in ends]))
        ys.append(np.full(len(ends), y[r]))
    return np.concatenate(xs), np.concatenate(ys)


def symlog(a: np.ndarray) -> np.ndarray:
    return np.sign(a) * np.log1p(np.abs(a))


def _normalizer(xtr, ytr):
    nrm = xtr[ytr == 0]
    mu, sd = nrm.mean((0, 2), keepdims=True), nrm.std((0, 2), keepdims=True) + 1e-6
    return lambda a: symlog(((a - mu) / sd).clip(-1e3, 1e3)).astype(np.float32)


@lru_cache(maxsize=2)
def data(rep: int, fold: int, m: int, w: int):
    tr, va, te = split(rep, fold, m)
    (xtr, ytr), (xva, yva), (xte, yte) = windows(tr, w), windows(va, w), windows(te, w)
    f = _normalizer(xtr, ytr)
    return f(xtr), ytr, f(xva), yva, f(xte), yte


def graph(name: str, rep: int, fold: int, m: int, xtr: np.ndarray, draw: int = 0) -> list:
    proc, sub = process_graph()
    rng = np.random.default_rng([rep, fold, m, draw, 101])
    if name == "process":
        return proc
    if name == "complete":
        return gr.all_pairs(K)
    if name in ("none", "-", "learned"):
        return []
    if name == "rand_deg":
        return gr.rand_degree(proc, rng)
    if name == "rand_cnt":
        return gr.rand_count(len(proc), K, rng)
    if name == "corr":
        return gr.corr_graph(xtr[:, :, -1], len(proc))
    if name in sub:
        return sub[name]
    if name.startswith("rewire_"):
        _, rho, real = name.split("_")
        return gr.rewire(proc, float(rho), K, np.random.default_rng([rep, fold, m, int(real), 202]))
    raise ValueError(name)


def job_net(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(j["rep"], j["fold"], j["m"], j["W"])
    cfg = dict(cfg_list()[j["cfg"]])
    if j.get("depth"):
        cfg["layers"] = j["depth"]
    e = graph(j["graph"], j["rep"], j["fold"], j["m"], xtr)
    recover = process_graph()[0] if j["model"] in ("learned", "ftt") or j["graph"] in ("complete", "none") else None
    out = train_eval(j["model"], e, K, xtr, ytr, xva, yva, xte, yte, C, cfg, 1000 * j["rep"] + 10 * j["fold"] + j["m"] + j.get("vseed", 0), enc=j["enc"],
                     evaluate=j["phase"] != "tune", exclude=HARD, recover=recover if j["phase"] != "tune" else None)
    return out


def tab_features(a: np.ndarray, model: str) -> np.ndarray:
    if model in ("rf", "logreg"):
        return a.reshape(len(a), -1)
    return np.concatenate([a[:, :, -1], a.mean(2), a.std(2)], 1)


def job_tab(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(j["rep"], j["fold"], j["m"], j["W"])
    xa, ya = np.concatenate([xtr, xva]), np.concatenate([ytr, yva])
    pp, nctx = fit_predict(j["model"], tab_features(xa, j["model"]), ya, tab_features(xte, j["model"]), C, 10 * j["rep"] + j["fold"] + j.get("vseed", 0))
    return dict(metrics(pp, yte, C, HARD), n_train=int(len(ya)), n_context=nctx, n_test=int(len(yte)))


def job_audit(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(j["rep"], j["fold"], j["m"], 10)
    xa, ya = np.concatenate([xtr, xva]), np.concatenate([ytr, yva])
    e = graph(j["graph"], j["rep"], j["fold"], j["m"], xa, j.get("draw", 0))
    out = metrics(audit(xa[:, :, -1], ya, xte[:, :, -1], yte, e, C), yte, C, HARD)
    out.pop("per_class_f1")
    out["edges"] = len(e)
    return out


@lru_cache(maxsize=1)
def bench_data():
    d = paths().data / "tep" / "braatz"

    def load(i, te):
        a = np.loadtxt(d / f"d{i:02d}{'_te' if te else ''}.dat", dtype=np.float32)
        return a.T if a.shape[0] == K else a

    w = 10
    xtr, ytr, xva, yva, xte, yte = [], [], [], [], [], []
    for c in range(22):
        a = load(c, False)
        cut = int(0.8 * len(a))
        for lo, hi, xx, yy in ((0, cut, xtr, ytr), (cut, len(a), xva, yva)):
            for e in range(lo + w - 1, hi, 2):
                xx.append(a[e - w + 1 : e + 1].T)
                yy.append(c)
        b = load(c, True)
        for e in range(w - 1, len(b)):
            xte.append(b[e - w + 1 : e + 1].T)
            yte.append(c if (c == 0 or e >= 160) else 0)
    xtr, xva, xte = map(np.stack, (xtr, xva, xte))
    ytr, yva, yte = map(np.array, (ytr, yva, yte))
    f = _normalizer(xtr, ytr)
    return f(xtr), ytr, f(xva), yva, f(xte), yte


def job_bench(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = bench_data()
    proc, _ = process_graph()
    s = j["seed"]
    if j["model"] in ("rf", "hgb", "logreg", "tabicl"):
        xa, ya = np.concatenate([xtr, xva]), np.concatenate([ytr, yva])
        pp, _ = fit_predict(j["model"], tab_features(xa, j["model"]), ya, tab_features(xte, j["model"]), 22, s)
        return metrics(pp, yte, 22)
    e = {"process": proc, "complete": gr.all_pairs(K), "none": [], "-": [], "rand_deg": gr.rand_degree(proc, np.random.default_rng(s))}[j["graph"]]
    return train_eval(j["model"], e, K, xtr, ytr, xva, yva, xte, yte, 22, cfg_list()[0], s)
