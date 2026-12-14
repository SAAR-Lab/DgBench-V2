from __future__ import annotations

import itertools
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .. import graphs as gr
from ..env import paths
from ..logit import audit
from ..tabular import fit_predict
from ..train import cfg_list, metrics, train_eval

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "dga"
CODE2CLS = {201: "D1", 202: "D2", 301: "T1", 302: "T2", 303: "T3", 400: "DT"}
HARMONISE = {"LD": "D1", "HD": "D2", "LT": "T1", "MT": "T2", "HT": "T3"}
CANON = ["N", "PD", "D1", "D2", "T1", "T2", "T12", "T3", "DT"]
GAS7 = ["H2", "CH4", "C2H6", "C2H4", "C2H2", "CO", "CO2"]
REGISTRY = {"repo": ("dataApp_all_Df.xlsx", GAS7), "iectc10": ("iectc10.csv", GAS7), "ds589": ("ds589.csv", GAS7[:5]), "dga2000": ("dga2000.csv", GAS7[:5])}
CHEM = [("Oil", "H2"), ("Oil", "CH4"), ("Oil", "C2H6"), ("CH4", "C2H6"), ("C2H6", "C2H4"), ("C2H4", "C2H2"), ("CH4", "C2H2"), ("Cell", "CO"), ("Cell", "CO2"), ("CO", "CO2")]
N_FOLDS = 5
NEAR_TOL = 0.01


def data_dir() -> Path:
    d = paths().data / "dga"
    if not d.exists():
        shutil.copytree(ASSETS, d)
    return d


def _find(df: pd.DataFrame, name: str):
    low = {str(c).lower().strip(): c for c in df.columns}
    return low.get(name.lower())


def _load_xlsx(path: Path, gases: list[str]) -> pd.DataFrame:
    frames = []
    for name, df in pd.read_excel(path, sheet_name=None).items():
        cols = {g: _find(df, g) for g in gases}
        if any(v is None for v in cols.values()):
            continue
        lab = None
        for c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce").dropna().astype(int)
            if len(v) and v.isin(CODE2CLS.keys()).mean() > 0.9:
                lab = c
                break
        if lab is None:
            continue
        out = pd.DataFrame({g: pd.to_numeric(df[cols[g]], errors="coerce") for g in gases})
        out["label"] = pd.to_numeric(df[lab], errors="coerce").map(CODE2CLS)
        out["group"] = None
        for cand in [c for c in df.columns if str(c).lower().startswith(("equip", "transfo", "id"))]:
            v = df[cand].astype(str)
            if (v.str.upper().map({k: k for k in CODE2CLS.values()}) == out["label"]).mean() > 0.5:
                continue
            out["group"] = v.values
            break
        frames.append(out)
    d = pd.concat(frames, ignore_index=True).dropna(subset=gases + ["label"])
    return d


def _load_csv(path: Path, gases: list[str]) -> pd.DataFrame:
    d = pd.read_csv(path)
    out = d[gases].apply(pd.to_numeric, errors="coerce")
    out["label"] = d["label"].astype(str).str.strip().replace(HARMONISE)
    out["group"] = None
    return out.dropna(subset=gases + ["label"]).reset_index(drop=True)


class DB:
    def __init__(self, name: str):
        fn, gases = REGISTRY[name]
        path = data_dir() / fn
        if not path.exists():
            raise FileNotFoundError(path)
        d = _load_xlsx(path, gases) if fn.endswith(".xlsx") else _load_csv(path, gases)
        d = d.assign(_nog=d["group"].isna()).sort_values("_nog", kind="stable").drop(columns="_nog").reset_index(drop=True)
        dup = d.duplicated(subset=gases + ["label"], keep="first")
        self.n_raw, self.n_exact_dup = len(d), int(dup.sum())
        d = d.loc[~dup].reset_index(drop=True)
        self.classes = [c for c in CANON if c in set(d.label)]
        self.name, self.gases = name, gases
        self.x = d[gases].clip(lower=0).to_numpy(float)
        self.y = d.label.map({c: i for i, c in enumerate(self.classes)}).to_numpy()
        self.ncls = len(self.classes)
        has_group = d["group"].notna().any()
        self.groups = d["group"].fillna(pd.Series([f"row{i}" for i in range(len(d))])).astype(str).to_numpy() if has_group else None
        z = np.log1p(self.x)
        from scipy.spatial.distance import cdist

        dd = cdist(z, z, metric="chebyshev")
        np.fill_diagonal(dd, np.inf)
        pairs = np.argwhere(np.triu(dd < NEAR_TOL, 1))
        comp = gr.connected_components(len(z), pairs)
        if self.groups is not None:
            codes = pd.factorize(self.groups)[0]
            comp = gr.connected_components(len(z), np.vstack([pairs, np.array([(i, j) for g in np.unique(codes) for i, j in itertools.pairwise(np.flatnonzero(codes == g))]).reshape(-1, 2)]))
        self.near_groups = comp
        self.n_near_pairs = int(len(pairs))
        self.n_conflict = int(sum(self.y[i] != self.y[j] for i, j in pairs))
        self.nodes = gases + ["Oil"] + (["Cell"] if "CO" in gases else [])
        ni = {n: i for i, n in enumerate(self.nodes)}
        self.chem = gr.canon((ni[a], ni[b]) for a, b in CHEM if a in ni and b in ni)
        self.k = len(self.nodes)

    def folds(self, protocol: str, rep: int) -> list[tuple[np.ndarray, np.ndarray]]:
        from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

        groups = self.near_groups if protocol == "grouped" else self.groups
        if groups is not None:
            it = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep).split(self.x, self.y, groups)
        else:
            it = StratifiedKFold(N_FOLDS, shuffle=True, random_state=rep).split(self.x, self.y)
        return [(tr, te) for tr, te in it]

    def features_log(self, idx_fit: np.ndarray, *idx: np.ndarray) -> list[np.ndarray]:
        z = np.log1p(self.x)
        mu, sd = z[idx_fit].mean(0), z[idx_fit].std(0) + 1e-9
        return [(z[i] - mu) / sd for i in (idx_fit,) + idx]

    def features_eng(self, rows: np.ndarray) -> np.ndarray:
        x = self.x[rows]
        gi = {g: i for i, g in enumerate(self.gases)}
        tri = x[:, [gi["CH4"], gi["C2H4"], gi["C2H2"]]]
        pct = 100 * tri / (tri.sum(1, keepdims=True) + 1e-9)
        num, den = [gi["C2H2"], gi["CH4"], gi["C2H4"]], [gi["C2H4"], gi["H2"], gi["C2H6"]]
        return np.hstack([np.log1p(x), pct, np.log((x[:, num] + 1) / (x[:, den] + 1))])

    def node_tensor(self, z: np.ndarray) -> np.ndarray:
        t = np.zeros((len(z), self.k, 1), np.float32)
        t[:, : len(self.gases), 0] = z
        return t

    def audit_report(self) -> dict:
        return {"db": self.name, "n_raw": self.n_raw, "exact_duplicates": self.n_exact_dup, "n": int(len(self.y)), "classes": self.classes,
                "near_duplicate_pairs": self.n_near_pairs, "near_pairs_conflicting_labels": self.n_conflict,
                "near_groups": int(len(np.unique(self.near_groups))), "equipment_groups": None if self.groups is None else int(len(np.unique(self.groups)))}


def available_dbs() -> list[str]:
    return [n for n in config.active()["dga"]["dbs"] if (data_dir() / REGISTRY[n][0]).exists()]


@lru_cache(maxsize=4)
def db(name: str) -> DB:
    return DB(name)


def fold(j: dict) -> tuple[np.ndarray, np.ndarray]:
    tr, te = db(j["ds"]).folds(j["protocol"], j["rep"])[j["fold"]]
    frac = j.get("frac", 1.0)
    if frac < 1:
        y = db(j["ds"]).y
        rng = np.random.default_rng([j["rep"], j["fold"], int(100 * frac)])
        keep = [rng.choice(tr[y[tr] == c], max(2, int(round(frac * (y[tr] == c).sum()))), replace=False) for c in np.unique(y[tr]) if (y[tr] == c).sum() >= 2]
        tr = np.sort(np.concatenate(keep))
    return tr, te


def inner_split(d: DB, tr: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    yy = d.y[tr]
    cnt = np.bincount(yy)
    strat = yy if cnt[cnt > 0].min() >= 2 else None
    try:
        return tuple(train_test_split(tr, test_size=0.2, stratify=strat, random_state=seed))
    except ValueError:
        return tuple(train_test_split(tr, test_size=0.2, random_state=seed))


def graph(d: DB, name: str, rep: int, f: int, draw: int = 0) -> list:
    rng = np.random.default_rng([rep, f, draw, 505])
    if name == "chem":
        return d.chem
    if name == "complete":
        return gr.all_pairs(d.k)
    if name in ("none", "-", "learned"):
        return []
    if name == "rand_deg":
        return gr.rand_degree(d.chem, rng)
    if name == "rand_cnt":
        return gr.rand_count(len(d.chem), d.k, rng)
    raise ValueError(name)


def job_net(j: dict) -> dict:
    d = db(j["ds"])
    tr_all, te = fold(j)
    seed = 1000 * j["rep"] + j["fold"] + j.get("vseed", 0)
    tr, va = inner_split(d, tr_all, seed)
    ztr, zva, zte = d.features_log(tr, va, te)
    w = len(tr) / (d.ncls * np.maximum(np.bincount(d.y[tr], minlength=d.ncls), 1))
    out = train_eval(j["model"], graph(d, j["graph"], j["rep"], j["fold"]), d.k, d.node_tensor(ztr), d.y[tr], d.node_tensor(zva), d.y[va], d.node_tensor(zte),
                     d.y[te], d.ncls, cfg_list()[j["cfg"]], seed, weights=w, evaluate=j["phase"] != "tune")
    out.pop("per_class_f1", None)
    return out


def job_tab(j: dict) -> dict:
    d = db(j["ds"])
    tr, te = fold(j)
    if j["features"] == "ratios":
        xa, xt = d.features_eng(tr), d.features_eng(te)
    else:
        xa, xt = np.log1p(d.x[tr]), np.log1p(d.x[te])
    mu, sd = xa.mean(0), xa.std(0) + 1e-9
    pp, _ = fit_predict(j["model"], (xa - mu) / sd, d.y[tr], (xt - mu) / sd, d.ncls, 1000 * j["rep"] + j["fold"] + j.get("vseed", 0))
    out = metrics(pp, d.y[te], d.ncls)
    out.pop("per_class_f1")
    return out


def job_audit(j: dict) -> dict:
    d = db(j["ds"])
    tr, te = fold(j)
    g = len(d.gases)
    gi = {x: i for i, x in enumerate(d.gases)}
    chem = gr.canon((gi[a], gi[b]) for a, b in CHEM if a in gi and b in gi)
    parent = {}
    for a, b in CHEM:
        if a in ("Oil", "Cell") and b in gi:
            parent.setdefault(a, []).append(gi[b])
    chem2 = sorted(set(chem) | {tuple(sorted(p)) for ch in parent.values() for p in itertools.combinations(ch, 2)})
    if j["graph"] == "ratios":
        xa, xt, e = d.features_eng(tr), d.features_eng(te), []
    else:
        xa, xt = np.log1p(d.x[tr]), np.log1p(d.x[te])
        rng = np.random.default_rng([j["rep"], j["fold"], j.get("draw", 0), 606])
        e = {"none": [], "chem": chem, "chem2": chem2, "complete": gr.all_pairs(g), "rand": gr.rand_count(len(chem), g, rng),
             "rand_deg": gr.rand_degree(chem, rng)}[j["graph"]]
    out = metrics(audit(xa, d.y[tr], xt, d.y[te], e, d.ncls), d.y[te], d.ncls)
    out.pop("per_class_f1")
    out["edges"] = len(e)
    return out
