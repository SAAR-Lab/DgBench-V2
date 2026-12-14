from __future__ import annotations

import json
import os
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import config
from .. import graphs as gr
from ..env import hardware, paths
from ..tabular import fit_predict
from ..train import cfg_list, metrics, train_eval

RECORD = "22904220"
API = f"https://zenodo.org/api/records/{RECORD}"
COL = re.compile(r"^(?:bus)?(?P<bus>[A-Za-z0-9]+?)\.(?P<ph>[123])_(?P<q>vmag|vang|v_mag|v_ang)_(?P<st>pre|post)$", re.I)
QTY = [(q, s) for s in ("pre", "post") for q in ("vmag", "vang")]
N_ZONES = 12


def root() -> Path:
    return Path(os.environ.get("DGB_DERFAULT_DIR", paths().data / "derfault"))


COMPLETE = ".complete"


def _complete(d: Path) -> bool:
    return (d / COMPLETE).exists() and any(d.rglob("*.csv"))


def _fetch(url: str, dest: Path, size: int | None) -> None:
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, part)
    if size and part.stat().st_size != size:
        part.unlink(missing_ok=True)
        raise OSError(f"{dest.name}: incomplete download")
    part.replace(dest)


def download(log=print) -> bool:
    import shutil

    d = root()
    if _complete(d) or (os.environ.get("DGB_DERFAULT_DIR") and any(d.rglob("*.csv"))):
        return True
    art = paths().artifacts / "derfault"
    if _complete(art):
        shutil.copytree(art, d, dirs_exist_ok=True)
        return True
    if not hardware().online:
        log("DER-Fault: offline and no local copy (set DGB_DERFAULT_DIR)")
        return False
    try:
        meta = json.loads(urllib.request.urlopen(API, timeout=30).read())
        d.mkdir(parents=True, exist_ok=True)
        for f in meta.get("files", []):
            name = f.get("key") or f.get("filename")
            url = f.get("links", {}).get("self") or f.get("links", {}).get("download")
            size = f.get("size")
            if not (name and url):
                continue
            if (d / name).exists() and (not size or (d / name).stat().st_size == size):
                continue
            log(f"DER-Fault: downloading {name} ({(size or 0) / 2**20:.0f} MB)")
            _fetch(url, d / name, size)
        for z in d.glob("*.zip"):
            import zipfile

            zipfile.ZipFile(z).extractall(d)
        (d / COMPLETE).touch()
        shutil.copytree(d, art, dirs_exist_ok=True)
        return any(d.rglob("*.csv"))
    except Exception as e:
        log(f"DER-Fault download failed: {e!r}"[:300])
        return False


def _read_tables():
    import pandas as pd

    meas, labels = None, None
    for f in sorted(root().rglob("*.csv")):
        df = pd.read_csv(f, low_memory=False)
        cols = {c.lower(): c for c in df.columns}
        if "sampleid" not in cols:
            continue
        if any(COL.match(c.replace(" ", "")) for c in df.columns):
            meas = df if meas is None else meas.merge(df, on=cols["sampleid"], how="outer")
        elif any(c in cols for c in ("label", "fault_type", "class")):
            labels = df if labels is None else pd.concat([labels, df])
    if meas is None:
        raise FileNotFoundError("DER-Fault measurement table not found")
    if labels is not None:
        sid_m = [c for c in meas.columns if c.lower() == "sampleid"][0]
        sid_l = [c for c in labels.columns if c.lower() == "sampleid"][0]
        meas = meas.merge(labels, left_on=sid_m, right_on=sid_l, how="inner", suffixes=("", "_meta"))
    return meas


def _bus_id(v: str) -> str:
    m = re.search(r"(\d+)", str(v))
    return m.group(1) if m else str(v).lower()


def _topology(buses: list[str]) -> tuple[list[str], list, list] | None:
    cand = [Path(os.environ["DGB_DERFAULT_TOPOLOGY"])] if os.environ.get("DGB_DERFAULT_TOPOLOGY") else list(root().rglob("*.dss"))
    pat = re.compile(r"bus1=([^\s.]+).*?bus2=([^\s.]+)", re.I)
    pairs = []
    for f in cand:
        for line in f.read_text(errors="ignore").splitlines():
            if re.match(r"\s*new\s+(line|transformer)\.", line, re.I) and (m := pat.search(line)):
                pairs.append((_bus_id(m.group(1)), _bus_id(m.group(2))))
    if not pairs:
        return None
    ids = [_bus_id(b) for b in buses]
    full = sorted({b for p in pairs for b in p} | set(ids))
    idx = {b: i for i, b in enumerate(full)}
    e = gr.canon((idx[a], idx[b]) for a, b in pairs)
    observed = np.array([b in set(ids) for b in full])
    obs_order = [b for b in full if b in set(ids)]
    remap = {t: ids.index(b) for t, b in enumerate(obs_order)}
    reduced = gr.canon((remap[a], remap[b]) for a, b in gr.kron_reduce(e, len(full), observed))
    return full, e, reduced


def _zones(full: list[str], e: list) -> dict[str, int]:
    from sklearn.cluster import SpectralClustering

    lab = SpectralClustering(min(N_ZONES, max(2, len(full) // 3)), affinity="precomputed", random_state=0).fit_predict(gr.adjacency(e, len(full)) + 1e-6)
    return {b: int(lab[i]) + 1 for i, b in enumerate(full)}


NORMAL = ("normal", "no_fault", "nofault", "no fault", "none", "nf", "healthy")


def _type_codes(col) -> np.ndarray:
    if col.dtype != object:
        return col.to_numpy().astype(int)
    names = col.astype(str).str.strip()
    cats = sorted(names.unique(), key=lambda s: (s.lower() not in NORMAL, s))
    return names.map({c: i for i, c in enumerate(cats)}).to_numpy()


@lru_cache(maxsize=1)
def load() -> dict:
    df = _read_tables()
    parsed = {}
    for c in df.columns:
        m = COL.match(c.replace(" ", ""))
        if m:
            q = m["q"].lower().replace("_", "")
            parsed[c] = (m["bus"], int(m["ph"]) - 1, QTY.index((q, m["st"].lower())))
    buses = sorted({v[0] for v in parsed.values()})
    bi = {b: i for i, b in enumerate(buses)}
    x = np.zeros((len(df), len(buses), 3, 4), np.float32)
    present = np.zeros((len(buses), 3), bool)
    for c, (b, ph, q) in parsed.items():
        x[:, bi[b], ph, q] = df[c].to_numpy(np.float32)
        present[bi[b], ph] = True
    x = np.nan_to_num(x)
    lab_col = next(c for c in df.columns if c.lower() in ("label", "fault_type_label", "class", "fault_type"))
    y_type = _type_codes(df[lab_col])
    topo = _topology(buses)
    edges = topo[2] if topo else None
    fb_col = next((c for c in df.columns if c.lower() in ("fault_bus", "faultbus", "fault_location")), None)
    y_zone = None
    if fb_col is not None:
        fb = [_bus_id(v) for v in df[fb_col].to_numpy()]
        zone_of = _zones(topo[0], topo[1]) if topo else {}
        y_zone = np.array([zone_of.get(v, 0) if zone_of else int(v[:1]) if v[:1].isdigit() else 0 for v in fb])
        y_zone[y_type == 0] = 0
        _, y_zone = np.unique(y_zone, return_inverse=True)
    return {"x": x.reshape(len(df), len(buses), 12), "present": present, "y_type": y_type, "y_zone": y_zone, "edges": edges, "buses": buses}


def available(fetch: bool = True) -> bool:
    try:
        if not config.active()["derfault"]["enabled"]:
            return False
        if not (download() if fetch else any(root().rglob("*.csv"))):
            return False
        return len(load()["buses"]) > 0
    except Exception as e:
        print(f"DER-Fault unavailable: {e!r}"[:300])
        return False


def labels(task: str) -> np.ndarray:
    d = load()
    y = d["y_type"] if task == "type" else d["y_zone"]
    if y is None:
        raise ValueError("zone labels unavailable")
    return y


@lru_cache(maxsize=2)
def data(task: str, rep: int, fold: int, m: int):
    d = load()
    y = labels(task)
    x = d["x"]
    tr, va, te = [], [], []
    for c in np.unique(y):
        ids = np.random.default_rng([rep, int(c)]).permutation(np.flatnonzero(y == c))
        f = len(ids) // 5
        test = ids[fold * f : (fold + 1) * f]
        rest = np.random.default_rng([rep, fold, int(c)]).permutation(np.setdiff1d(ids, test))
        nv = max(2, len(rest) // 10)
        va += rest[:nv].tolist()
        tr += rest[nv : nv + m].tolist()
        te += test.tolist()
    tr, va, te = map(np.array, (tr, va, te))
    mu, sd = x[tr].mean(0, keepdims=True), x[tr].std(0, keepdims=True) + 1e-6
    z = ((x - mu) / sd).astype(np.float32)
    return z[tr], y[tr], z[va], y[va], z[te], y[te]


def graph(name: str, rep: int, fold: int, xtr: np.ndarray) -> list:
    d = load()
    k = len(d["buses"])
    rng = np.random.default_rng([rep, fold, 404])
    e = d["edges"] or []
    if name == "grid":
        if not e:
            raise ValueError("no topology available")
        return e
    if name == "complete":
        return gr.all_pairs(k)
    if name in ("none", "-", "learned"):
        return []
    if name == "rand_deg":
        return gr.rand_degree(e, rng)
    if name == "rand_cnt":
        return gr.rand_count(len(e) or 2 * k, k, rng)
    if name == "corr":
        return gr.corr_graph(xtr[:, :, 2], len(e) or 2 * k)
    raise ValueError(name)


def job_net(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(j["task"], j["rep"], j["fold"], j["m"])
    ncls = int(labels(j["task"]).max()) + 1
    e = graph(j["graph"], j["rep"], j["fold"], xtr)
    out = train_eval(j["model"], e, xtr.shape[1], xtr, ytr, xva, yva, xte, yte, ncls, cfg_list()[j["cfg"]], 1000 * j["rep"] + 10 * j["fold"] + j["m"],
                     evaluate=j["phase"] != "tune")
    out.pop("per_class_f1", None)
    return out


def job_tab(j: dict) -> dict:
    xtr, ytr, xva, yva, xte, yte = data(j["task"], j["rep"], j["fold"], j["m"])
    ncls = int(labels(j["task"]).max()) + 1
    xa, ya = np.concatenate([xtr, xva]), np.concatenate([ytr, yva])
    pp, nctx = fit_predict(j["model"], xa.reshape(len(xa), -1), ya, xte.reshape(len(xte), -1), ncls, 10 * j["rep"] + j["fold"])
    out = metrics(pp, yte, ncls)
    out.pop("per_class_f1")
    out["n_context"] = nctx
    return out
