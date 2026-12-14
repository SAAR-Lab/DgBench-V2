from __future__ import annotations

import os
import zlib
from dataclasses import dataclass, field
from typing import Callable

from . import config
from .cache import key_of
from .runner import budget_left, execute, select, tune_and_select

GRAPH_FREE_NETS = [("learned", "learned"), ("ftt", "-")]
VERIFIABLE = {"synth", "replication", "tep_net", "tep_tab", "power_net", "power_tab", "dga_net", "dga_tab"}
WITHIN_SETTING = {"model", "arch", "graph", "cfg", "rep", "fold", "seed", "phase", "features", "draw"}
UNAVAILABLE: set[str] = set()


def _ready(name: str) -> bool:
    return os.environ.get("DGB_PLAN_ONLY") == "1" or name not in UNAVAILABLE


@dataclass
class Experiment:
    eid: str
    title: str
    week: int
    prepare: list[str]
    build: Callable[[Callable], list[list[dict]]]
    main: list[dict] = field(default_factory=list)


def _tabs(names) -> list[str]:
    from .tabular import available

    names = list(names) + (["tabpfn"] if os.environ.get("DGB_TABPFN") == "1" and "tabicl" in names else [])
    return [t for t in names if os.environ.get("DGB_PLAN_ONLY") == "1" or available(t)]


def _nets(archs: list[str], graphs: list[str], seq: list[str] = ()) -> list[tuple[str, str]]:
    out = [(a, g) for a in archs for g in graphs if not (a == "gtbias" and g == "complete")]
    return out + GRAPH_FREE_NETS + [(s, "-") for s in seq]


def e1_theory(log) -> list[list[dict]]:
    t, s = config.active()["theory"], config.active()["synthetic"]
    theory = [dict(kind="theory", family=f, k=k, ncls=c, lam=lam, seed=sd) for f in t["families"] for k in t["ks"] for c in t["classes"] for lam in t["lams"]
              for sd in range(t["seeds"])]
    grid = [dict(kind="synth", exp="grid", family=f, k=k, n=n, seed=sd, arch=a, graph=g, ktype="prod", lam=1.0) for f in s["families"] for k in s["ks"]
            for n in s["ns"] for sd in range(s["seeds"]) for a in s["archs"] + s["extra_archs"] for g in s["graphs"] if not (a == "gtbias" and g == "complete")]
    kinds = [dict(kind="synth", exp="kinds", family="er", k=s["kind_k"], n=n, seed=sd, arch=a, graph=g, ktype=kt, lam=1.0) for kt in s["kinds"] for n in s["ns"]
             for sd in range(s["seeds"]) for a in ("attn", "gated") for g in s["graphs"]]
    lams = [dict(kind="synth", exp="lambda", family="er", k=s["kind_k"], n=n, seed=sd, arch=a, graph=g, ktype="prod", lam=lam) for lam in s["lams"]
            for n in s["ns"] for sd in range(s["seeds"]) for a in ("attn", "gated") for g in s["graphs"]]
    return [theory, grid + kinds + lams]


def e2_partial(log) -> list[list[dict]]:
    t, s = config.active()["theory"], config.active()["synthetic"]
    theory = [dict(kind="partial", k=k, lam=lam, seed=sd) for k in t["partial_ks"] for lam in t["partial_lams"] for sd in range(t["partial_seeds"])]
    lv = s["partial_levels"]
    graphs = [f"p{p}_r{r}" for p in lv for r in lv if (p, r) != (1.0, 1.0)] + ["true", "none", "complete"]
    gnn = [dict(kind="synth", exp="partial", family="er", k=s["partial_k"], n=n, seed=sd, arch=a, graph=g, ktype="prod", lam=1.0) for n in s["ns"]
           for sd in range(s["seeds"]) for a in s["partial_archs"] for g in graphs]
    return [theory, gnn]


def e3_replication(log) -> list[list[dict]]:
    r = config.active()["replication"]
    conds = [("ftt", "-"), ("learned", "learned"), ("attn", "true"), ("attn", "complete"), ("attn", "none"), ("attn", "rand_deg"), ("gtbias", "true"),
             ("gtbias", "none"), ("gated", "true"), ("gated", "complete"), ("mlp", "-")]
    return [[dict(kind="replication", gen=g, p=r["p"], n=n, seed=sd, arch=a, graph=gg) for g in r["generators"] for n in r["ns"] for sd in range(r["seeds"])
             for a, gg in conds]]


def e4_zoo(log) -> list[list[dict]]:
    s = config.active()["synthetic"]
    archs = list(dict.fromkeys(config.GNN_ARCHS))
    k = s["kind_k"]
    nets = _nets(archs, ["true", "complete", "rand_deg", "none"], ["mlp"])
    bases = [dict(kind="synth", exp="zoo", phase="tune", family="er", k=k, n=n, seed=0, arch=a, graph=g, ktype="prod", lam=1.0) for n in s["ns"] for a, g in nets]
    best = tune_and_select(bases, "E4 zoo", log)
    main = [dict(kind="synth", exp="zoo", phase="main", family="er", k=k, n=n, seed=sd, arch=a, graph=g, ktype="prod", lam=1.0,
                 cfg=select(best, dict(kind="synth", exp="zoo", phase="tune", family="er", k=k, n=n, seed=0, arch=a, graph=g, ktype="prod", lam=1.0)))
            for n in s["ns"] for sd in range(1, s["seeds"] + 1) for a, g in nets]
    return [main]


def _tep_base(a, g, m):
    return dict(kind="tep_net", phase="tune", model=a, graph=g, m=m, rep=0, fold=0, W=10, enc="linear")


def _tep_splits():
    p = config.active()["tep"]
    return [(r, f) for r in range(p["reps"]) for f in p["folds"]]


def e5_tep(log) -> list[list[dict]]:
    p = config.active()["tep"]
    if not _ready("tep"):
        log("   E5: TEP data unavailable (simulator needs Linux or gfortran; or import a simulated dataset with IMPORT)")
        return []
    nets = _nets(p["archs"], p["graphs"], p["seq"])
    best = tune_and_select([_tep_base(a, g, m) for m in p["ms"] for a, g in nets], "E5 TEP", log)

    def job(a, g, m, r, f, **kw):
        return dict(kind="tep_net", phase="main", model=a, graph=g, m=m, rep=r, fold=f, W=kw.pop("W", 10), enc=kw.pop("enc", "linear"),
                    cfg=select(best, _tep_base(a, kw.pop("base_graph", g), m)), **kw)

    splits = _tep_splits()
    main = [job(a, g, m, r, f) for m in p["ms"] for a, g in nets for r, f in splits]
    tab = [dict(kind="tep_tab", model=t, m=m, rep=r, fold=f, W=10) for m in p["ms"] for t in _tabs(p["tab"]) for r, f in splits]
    ab = []
    for m in p["ab_ms"]:
        for a in p["ab_archs"]:
            for r, f in splits:
                ab += [job(a, f"rewire_{rho}_{q}", m, r, f, base_graph="process") for rho in p["rho"] for q in range(p["rho_real"])]
                ab += [job(a, sg, m, r, f, base_graph="process") for sg in ("units", "flows_ctrl", "units_flows", "ctrl", "units_ctrl")]
                ab += [job(a, g, m, r, f, W=w, base_graph=g) for w in p["windows"] if w != 10 for g in ("process", "complete", "none")]
                ab += [job(a, g, m, r, f, enc="tcn", base_graph=g) for g in ("process", "complete", "none")]
                ab += [job(a, g, m, r, f, depth=d, base_graph=g) for d in p["depths"] for g in ("process", "complete", "rand_deg", "none")]
        ab += [dict(kind="tep_tab", model="rf", m=m, rep=r, fold=f, W=w) for w in p["windows"] if w != 10 for r, f in splits]
    stages = [main, tab, ab]
    if _ready("tep_bench"):
        bench = [dict(kind="tep_bench", model=a, graph=g, seed=s) for s in p["bench_seeds"] for a in p["bench_archs"] for g in ("process", "complete", "rand_deg", "none")]
        bench += [dict(kind="tep_bench", model=t, graph="-", seed=s) for s in p["bench_seeds"] for t in ("rf", "hgb", "mlp", "tcn")]
        stages.append(bench)
    return stages


def e6_recovery(log) -> list[list[dict]]:
    p, s = config.active()["tep"], config.active()["synthetic"]
    syn = [dict(kind="synth", exp="recovery", family=fam, k=k, n=n, seed=sd, arch=a, graph=g, ktype="prod", lam=1.0) for fam in s["families"] for k in s["ks"]
           for n in s["ns"] for sd in range(s["seeds"]) for a, g in (("learned", "learned"), ("ftt", "-"), ("gtbias", "none"))]
    if not _ready("tep"):
        log("   E6: TEP data unavailable, only the synthetic recovery part runs")
        return [syn]
    conds = (("learned", "learned"), ("ftt", "-"), ("gtbias", "none"), ("attn", "complete"))
    best = tune_and_select([_tep_base(a, g, m) for m in p["ms"] for a, g in conds], "E6 recovery", log)
    tep = [dict(kind="tep_net", phase="main", model=a, graph=g, m=m, rep=r, fold=f, W=10, enc="linear", cfg=select(best, _tep_base(a, g, m)))
           for m in p["ms"] for a, g in conds for r, f in _tep_splits()]
    return [tep, syn]


def _power_settings(lc: bool = False):
    p = config.active()["power"]
    out = []
    for grid in p["grids"]:
        for obs in p["obs"]:
            for view in p["views"]:
                if obs >= 1 and view != "mask":
                    continue
                for m in (p["lc_ms"] if lc else p["ms"]):
                    out.append(dict(grid=grid, regime="bolted", noise="base", obs=obs, view=view, m=m))
    return out


def _power_robust():
    p = config.active()["power"]
    m = sorted(p["ms"])[len(p["ms"]) // 2]
    return [dict(grid=g, regime=rg, noise=nz, obs=1.0, view="mask", m=m) for g in p["grids"] for rg in p["regimes"] for nz in p["noise"]
            if (rg, nz) != ("bolted", "base")]


def _power_splits():
    p = config.active()["power"]
    return [(r, f) for r in range(p["reps"]) for f in p["folds"]]


def _power_base(gk: tuple, a: str, g: str) -> dict:
    p = config.active()["power"]
    m_tune = sorted(p["ms"])[len(p["ms"]) // 2]
    return dict(kind="power_net", phase="tune", model=a, graph=g, rep=0, fold=0, grid=gk[0], obs=gk[1], view=gk[2], regime="bolted", noise="base", m=m_tune)


def _power_tuned(nets: list[tuple[str, str]], tkeys, label: str, log) -> dict[str, int]:
    return tune_and_select([_power_base(gk, a, g) for gk in tkeys for a, g in nets], label, log)


def e7_power(log) -> list[list[dict]]:
    from .domains import derfault

    p = config.active()["power"]
    stages = []
    if _ready("power"):
        nets = _nets(p["archs"], p["graphs"], ["mlp"])
        settings = _power_settings()
        tkeys = sorted({(st["grid"], st["obs"], st["view"]) for st in settings})
        best = _power_tuned(nets, tkeys, "E7 power", log)
        splits = _power_splits()
        main = [dict(kind="power_net", phase="main", model=a, graph=g, rep=r, fold=f, cfg=select(best, _power_base((st["grid"], st["obs"], st["view"]), a, g)), **st)
                for st in settings for a, g in nets for r, f in splits]
        tab = [dict(kind="power_tab", model=t, rep=r, fold=f, **st) for st in settings for t in _tabs(p["tab"]) for r, f in splits]
        rob_nets = [(a, g) for a in ("attn", "gated") for g in ("grid", "complete", "rand_deg", "none") if a in p["archs"]]
        rob = [dict(kind="power_net", phase="main", model=a, graph=g, rep=r, fold=f, cfg=select(best, _power_base((st["grid"], 1.0, "mask"), a, g)), **st)
               for st in _power_robust() for a, g in rob_nets for r, f in splits]
        rob += [dict(kind="power_tab", model=t, rep=r, fold=f, **st) for st in _power_robust() for t in _tabs(("rf", "tabicl")) if t in p["tab"] for r, f in splits]
        stages += [main, tab, rob]
    else:
        log("   E7: power-grid simulations unavailable, IEEE 33/118 part skipped")
    d = config.active()["derfault"]
    if d["enabled"] and derfault.available(fetch=os.environ.get("DGB_PLAN_ONLY") != "1"):
        has_topo = bool(derfault.load()["edges"])
        tasks = [t for t in d["tasks"] if t == "type" or derfault.load()["y_zone"] is not None]
        graphs = (["grid"] if has_topo else []) + ["complete", "rand_cnt", "corr", "none"] + (["rand_deg"] if has_topo else [])
        dn = _nets(d["archs"], graphs, ["mlp"])
        dbase = lambda t, m, a, g: dict(kind="der_net", phase="tune", task=t, m=m, model=a, graph=g, rep=0, fold=0)
        dbest = tune_and_select([dbase(t, m, a, g) for t in tasks for m in d["ms"] for a, g in dn], "E7 DER-Fault", log)
        dsp = [(r, f) for r in range(d["reps"]) for f in d["folds"]]
        stages.append([dict(kind="der_net", phase="main", task=t, m=m, model=a, graph=g, rep=r, fold=f, cfg=select(dbest, dbase(t, m, a, g)))
                       for t in tasks for m in d["ms"] for a, g in dn for r, f in dsp])
        stages.append([dict(kind="der_tab", task=t, m=m, model=mm, rep=r, fold=f) for t in tasks for m in d["ms"] for mm in _tabs(("rf", "hgb", "tabicl")) for r, f in dsp])
    return stages


def _frac(fr: float) -> dict:
    return {} if fr >= 1 else {"frac": fr}


def e8_curves(log) -> list[list[dict]]:
    p, dg = config.active()["power"], config.active()["dga"]
    stages = []
    if _ready("power"):
        nets = [(a, g) for a in ("attn", "gated") for g in ("grid", "complete", "rand_deg", "none")]
        sts = [st for st in _power_settings(lc=True) if st["obs"] == 1.0]
        best = _power_tuned(nets, sorted({(st["grid"], st["obs"], st["view"]) for st in sts}), "E8 power", log)
        pw = [dict(kind="power_net", phase="main", model=a, graph=g, rep=r, fold=f, cfg=select(best, _power_base((st["grid"], st["obs"], st["view"]), a, g)), **st)
              for st in sts for a, g in nets for r, f in _power_splits()]
        pw += [dict(kind="power_tab", model=t, rep=r, fold=f, **st) for st in sts for t in _tabs(("rf", "tabicl")) if t in p["tab"] for r, f in _power_splits()]
        stages.append(pw)
    dnets = [(a, g) for a in ("attn", "gated") for g in ("chem", "complete", "rand_deg", "none")]
    dbest = tune_and_select([_dga_base(ds, "grouped", a, g) for ds in _dbs() for a, g in dnets], "E8 DGA", log)
    dga = [dict(kind="dga_net", phase="main", ds=ds, protocol="grouped", model=a, graph=g, rep=r, fold=f, cfg=select(dbest, _dga_base(ds, "grouped", a, g)), **_frac(fr))
           for ds in _dbs() for fr in dg["fracs"] for a, g in dnets for r in range(dg["reps"]) for f in range(5)]
    dga += [dict(kind="dga_tab", ds=ds, protocol="grouped", model=t, features="ratios", rep=r, fold=f, **_frac(fr)) for ds in _dbs() for fr in dg["fracs"]
            for t in _tabs(("rf", "tabicl")) if t in dg["tab"] for r in range(dg["reps"]) for f in range(5)]
    stages.append(dga)
    return stages


def e9_audit(log) -> list[list[dict]]:
    p, a, dg = config.active()["tep"], config.active()["audit"], config.active()["dga"]
    draws = range(a["draws"])
    tep, pw = [], []
    if _ready("tep"):
        tep = [dict(kind="tep_audit", graph=g, m=m, rep=r, fold=f) for m in p["ms"] for r, f in _tep_splits()
               for g in ("none", "process", "corr", "complete", "units", "flows_ctrl", "units_flows", "ctrl", "units_ctrl")]
        tep += [dict(kind="tep_audit", graph=g, m=m, rep=r, fold=f, draw=d) for m in p["ms"] for r, f in _tep_splits() for g in ("rand_cnt", "rand_deg") for d in draws]
    for st in (_power_settings() if _ready("power") else []):
        big = st["grid"] != "case33"
        gs = ["none", "grid", "corr", "grid2hop"] + ([] if big else ["complete"])
        pw += [dict(kind="power_audit", graph=g, rep=r, fold=f, **st) for g in gs for r, f in _power_splits()]
        pw += [dict(kind="power_audit", graph=g, rep=r, fold=f, draw=d, **st) for g in ("rand_cnt", "rand_deg") for d in draws for r, f in _power_splits()]
    dga = [dict(kind="dga_audit", ds=ds, protocol=pr, graph=g, rep=r, fold=f) for ds in _dbs() for pr in dg["protocols"]
           for g in ("none", "chem", "chem2", "complete", "ratios") for r in range(dg["reps"]) for f in range(5)]
    dga += [dict(kind="dga_audit", ds=ds, protocol=pr, graph=g, rep=r, fold=f, draw=d) for ds in _dbs() for pr in dg["protocols"] for g in ("rand", "rand_deg")
            for d in range(dg["audit_draws"]) for r in range(dg["reps"]) for f in range(5)]
    return [st for st in (tep, pw, dga) if st]


def _dbs() -> list[str]:
    from .domains.dga import available_dbs

    return available_dbs()


def _dga_base(ds: str, pr: str, a: str, g: str) -> dict:
    return dict(kind="dga_net", phase="tune", ds=ds, protocol=pr, model=a, graph=g, rep=0, fold=0)


def e10_dga(log) -> list[list[dict]]:
    dg = config.active()["dga"]
    nets = _nets(dg["archs"], dg["graphs"], ["mlp"])
    base = _dga_base
    best = tune_and_select([base(ds, pr, a, g) for ds in _dbs() for pr in dg["protocols"] for a, g in nets], "E10 DGA", log)
    main = [dict(kind="dga_net", phase="main", ds=ds, protocol=pr, model=a, graph=g, rep=r, fold=f, cfg=select(best, base(ds, pr, a, g)))
            for ds in _dbs() for pr in dg["protocols"] for a, g in nets for r in range(dg["reps"]) for f in range(5)]
    tab = [dict(kind="dga_tab", ds=ds, protocol=pr, model=t, features=fe, rep=r, fold=f) for ds in _dbs() for pr in dg["protocols"] for t in _tabs(dg["tab"])
           for fe in ("raw", "ratios") for r in range(dg["reps"]) for f in range(5)]
    return [main, tab]


EXPERIMENTS: dict[str, Experiment] = {
    e.eid: e
    for e in [
        Experiment("E1", "Theory: excess-risk rate and synthetic phase diagram", 2, [], e1_theory),
        Experiment("E2", "Partial graphs: precision, recall and edge-inclusion rule", 2, [], e2_partial),
        Experiment("E3", "Replication of graph-based tabular deep learning (p=10, MVN and SCM)", 2, [], e3_replication),
        Experiment("E4", "Architecture zoo under equal-budget tuning (synthetic)", 2, [], e4_zoo),
        Experiment("E5", "Tennessee Eastman: main, tabular, ablations, Braatz benchmark", 2, ["tep", "tep_bench"], e5_tep),
        Experiment("E6", "Edge recovery: learned graphs and attention versus the domain graph", 3, ["tep"], e6_recovery),
        Experiment("E7", "Power grid: IEEE 33/118, observability, measured-only graph, DER-Fault", 2, ["power", "derfault"], e7_power),
        Experiment("E8", "Learning curves on real domains", 3, ["power", "dga"], e8_curves),
        Experiment("E9", "Interaction audit across domains", 3, ["tep", "power", "dga"], e9_audit),
        Experiment("E10", "Dissolved gas analysis: zoo, protocols, tabular baselines", 2, ["dga"], e10_dga),
    ]
}


def prepare(needs: set[str], log=print) -> dict:
    from .domains import derfault, dga, power, tep

    steps = {
        "tep": lambda: str(tep.prepare(log=log)),
        "tep_bench": lambda: tep.prepare_benchmark(log=log) or None,
        "power": lambda: [str(p) for p in power.prepare(log=log)],
        "derfault": lambda: derfault.download(log=log) if config.active()["derfault"]["enabled"] else False,
        "dga": lambda: [dga.db(n).audit_report() for n in dga.available_dbs()],
    }
    out = {}
    for name, fn in steps.items():
        if name not in needs:
            continue
        UNAVAILABLE.discard(name)
        try:
            res = fn()
        except Exception as e:
            log(f"{name}: dataset unavailable, the experiments that need it are skipped ({e!r})"[:400])
            res = None
        if res is None:
            UNAVAILABLE.add(name)
        else:
            out[name] = res
    return out


def run(eids: list[str], log=print, tune_only: bool = False) -> dict:
    needs = {n for e in eids for n in EXPERIMENTS[e].prepare}
    prepare(needs, log)
    summary = {}
    for e in eids:
        if not budget_left():
            log("time budget reached: remaining experiments skipped; export, then resume in a new session")
            break
        exp = EXPERIMENTS[e]
        log(f"=== {exp.eid}: {exp.title}")
        stages = [st for st in exp.build(log) if st]
        exp.main = [j for st in stages for j in st]
        if tune_only:
            continue
        if not stages:
            log(f"   {e}: nothing to run (data unavailable)")
            continue
        summary[e] = [execute(st, f"{e} stage {i + 1}/{len(stages)}", log=log) for i, st in enumerate(stages)]
    return summary


def setting_key(job: dict) -> str:
    return key_of({k: v for k, v in job.items() if k not in WITHIN_SETTING})


def verification_jobs(eids: list[str], log=print) -> list[dict]:
    v = config.active()["verify"]
    out = []
    for e in eids:
        exp = EXPERIMENTS[e]
        if not exp.main:
            exp.main = [j for st in exp.build(log) for j in st]
        for j in exp.main:
            if j["kind"] in VERIFIABLE and j.get("phase", "main") != "tune":
                if (zlib.crc32(setting_key(j).encode()) % 10000) / 10000 < v["fraction"]:
                    out.append(dict(j, vseed=v["seed_offset"]))
    return out


def verify(eids: list[str], log=print) -> dict:
    jobs = verification_jobs(eids, log)
    return execute(jobs, "verification", log=log)


def plan(eids: list[str], log=print) -> dict:
    from .runner import PLAN_TUNING, cache

    os.environ["DGB_PLAN_ONLY"] = "1"
    counts = {}
    c = cache()
    for e in eids:
        PLAN_TUNING.clear()
        try:
            jobs = [j for st in EXPERIMENTS[e].build(lambda *_: None) for j in st]
            done = sum(c.has(key_of(j)) for j in jobs)
            counts[e] = {"title": EXPERIMENTS[e].title, "week": EXPERIMENTS[e].week, "tuning_jobs": sum(PLAN_TUNING), "main_jobs": len(jobs), "main_done": done}
        except Exception as ex:
            counts[e] = {"title": EXPERIMENTS[e].title, "error": repr(ex)[:160]}
    os.environ.pop("DGB_PLAN_ONLY", None)
    return counts
