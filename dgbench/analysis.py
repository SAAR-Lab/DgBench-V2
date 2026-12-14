from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .env import paths
from .runner import cache
from .stats import holm, nb_ttest, random_effects, slope_vs_inv_n

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = ["#c2410c", "#f2f2f2", "#1d4ed8"]
DOMAIN_GRAPH = {"tep_net": "process", "power_net": "grid", "der_net": "grid", "dga_net": "chem", "synth": "true", "replication": "true"}
SETTING = {
    "tep_net": ["m", "W", "enc", "depth"], "power_net": ["grid", "regime", "noise", "obs", "view", "m"], "der_net": ["task", "m"],
    "dga_net": ["ds", "protocol", "frac"], "synth": ["exp", "family", "k", "n", "ktype", "lam"], "replication": ["gen", "n"],
}
SPLIT = {"tep_net": ["rep", "fold"], "power_net": ["rep", "fold"], "der_net": ["rep", "fold"], "dga_net": ["rep", "fold"], "synth": ["seed"], "replication": ["seed"]}
RATIO = {"tep_net": 0.25, "power_net": 0.25, "der_net": 0.25, "dga_net": 0.25, "synth": 0.0, "replication": 0.0}
TAB_KIND = {"tep_net": "tep_tab", "power_net": "power_tab", "der_net": "der_tab", "dga_net": "dga_tab"}
CONTROLS = ["complete", "rand_deg", "rand_cnt", "corr", "none"]


def out_dirs() -> dict[str, Path]:
    r = paths().results
    d = {"tables": r / "tables", "figures": r / "figures", "csv": r / "csv"}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def load() -> pd.DataFrame:
    rows = [r for r in cache() if "_error" not in r and "rows" not in r]
    df = pd.DataFrame(rows)
    for c in ("depth", "vseed", "frac", "draw"):
        if c not in df.columns:
            df[c] = np.nan
    df["depth"] = df["depth"].fillna(0)
    df["vseed"] = df["vseed"].fillna(0)
    df["frac"] = df["frac"].fillna(1.0)
    df["draw"] = df["draw"].fillna(0)
    return df


def load_rows(kind: str) -> pd.DataFrame:
    out = []
    for r in cache():
        if r.get("kind") == kind and "rows" in r:
            base = {k: v for k, v in r.items() if k not in ("rows", "_key")}
            out += [dict(base, **x) for x in r["rows"]]
    return pd.DataFrame(out)


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _logx(ax, values) -> None:
    from matplotlib.ticker import NullFormatter, NullLocator

    v = sorted({float(x) for x in values if np.isfinite(x) and x > 0})
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    if len(v) > 8:
        v = v[:: int(math.ceil(len(v) / 8))]
    ax.set_xticks(v, [f"{x:g}" for x in v])


def _save(fig, name: str) -> None:
    d = out_dirs()["figures"]
    fig.tight_layout()
    fig.savefig(d / f"{name}.pdf")
    fig.savefig(d / f"{name}.png", dpi=160)
    import matplotlib.pyplot as plt

    plt.close(fig)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False, "legend.fontsize": 7})
    return plt


def _net_frame(df: pd.DataFrame, kind: str, metric: str) -> pd.DataFrame:
    d = df[(df.kind == kind) & (df.get("phase", "main") != "tune") & (df.vseed == 0)].copy()
    if d.empty or metric not in d:
        return pd.DataFrame()
    if "model" not in d and "arch" in d:
        d["model"] = d["arch"]
    if "arch" in d and d["model"].isna().any():
        d["model"] = d["model"].fillna(d["arch"])
    for c in SETTING[kind]:
        if c not in d:
            d[c] = np.nan
    return d[d[metric].notna()]


def contrasts(df: pd.DataFrame, kind: str, metric: str = "macro_f1", sign: int = 1) -> pd.DataFrame:
    d = _net_frame(df, kind, metric)
    if d.empty:
        return pd.DataFrame()
    dom = DOMAIN_GRAPH[kind]
    keys, split = SETTING[kind], SPLIT[kind]
    tabs = df[(df.kind == TAB_KIND.get(kind, "")) & (df.vseed == 0)] if kind in TAB_KIND else pd.DataFrame()
    rows = []
    for st, g in d.groupby(keys, dropna=False):
        piv = g.pivot_table(index=split, columns=["model", "graph"], values=metric, aggfunc="mean")
        for model in sorted({m for m, gg in piv.columns if gg == dom}):
            a = piv[(model, dom)]
            comps = {c: piv[(model, c)] for c in CONTROLS if (model, c) in piv.columns}
            for other in ("learned", "ftt", "mlp"):
                col = next((cc for cc in piv.columns if cc[0] == other), None)
                if col is not None:
                    comps[other] = piv[col]
            if not tabs.empty:
                sel = tabs.copy()
                for k_, v in zip(keys, st if isinstance(st, tuple) else (st,)):
                    if k_ in sel and sel[k_].notna().any() and not (isinstance(v, float) and math.isnan(v)):
                        sel = sel[sel[k_] == v]
                if not sel.empty and metric in sel:
                    tp = sel.pivot_table(index=split, columns="model", values=metric, aggfunc="mean")
                    if len(tp.columns):
                        best = tp.mean().idxmax() if sign > 0 else tp.mean().idxmin()
                        comps[f"tab:{best}"] = tp[best]
            for cname, b in comps.items():
                both = pd.concat([a, b], axis=1).dropna()
                if len(both) < 2:
                    continue
                diff = sign * (both.iloc[:, 0] - both.iloc[:, 1])
                t = nb_ttest(diff.values, RATIO[kind])
                rows.append({**dict(zip(keys, st if isinstance(st, tuple) else (st,))), "model": model, "control": cname, "metric": metric,
                             "domain_mean": both.iloc[:, 0].mean(), "control_mean": both.iloc[:, 1].mean(), **t})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p"].values)
    return out


def pooled(con: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if con.empty:
        return con
    rows = []
    for st, g in con[~con.control.str.startswith("tab:")].groupby(keys + ["control"], dropna=False):
        g = g[g.model.isin([m for m in g.model.unique()])]
        re_ = random_effects(g["mean"].values, g["se"].values)
        rows.append({**dict(zip(keys + ["control"], st)), "archs": int(len(g)), **{k: v for k, v in re_.items() if k != "weights"}})
    return pd.DataFrame(rows)


def theory_summary() -> dict:
    t = load_rows("theory")
    out: dict = {}
    if t.empty:
        return out
    w = t[t.well_specified & t.excess.notna() & (t.pred > 0)].copy()
    w["ratio"] = w.excess / w.pred
    out["ratio_median"] = float(w.ratio.median())
    out["ratio_iqr"] = [float(w.ratio.quantile(0.25)), float(w.ratio.quantile(0.75))]
    out["cells"] = int(len(w))
    by = w.groupby(["family", "ncls", "lam"]).ratio.median().reset_index()
    by.to_csv(out_dirs()["csv"] / "theory_ratio_by_family.csv", index=False)
    asym = w[w.n >= 3000]
    out["ratio_median_n3000"] = float(asym.ratio.median()) if len(asym) else np.nan
    piv = t[t.excess.notna()].pivot_table(index=["family", "k", "ncls", "lam", "seed", "n"], columns="graph", values="excess")
    if {"complete", "true"} <= set(piv.columns):
        g = (piv["complete"] - piv["true"]).reset_index(name="gain")
        tr = t.groupby(["family", "k", "ncls", "lam", "seed"]).true_edges.first().reset_index()
        g = g.merge(tr, on=["family", "k", "ncls", "lam", "seed"])
        g["pred_gain"] = (g.ncls - 1) * (g.k * (g.k - 1) / 2 - g.true_edges) / (2 * g.n)
        gg = g[(g.lam > 0) & g.gain.notna()]
        out["gain_ratio_median"] = float((gg.gain / gg.pred_gain).median()) if len(gg) else np.nan
        g.to_csv(out_dirs()["csv"] / "theory_gain_complete_vs_true.csv", index=False)
    t.to_csv(out_dirs()["csv"] / "theory_rows.csv", index=False)
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    for i, (c, g) in enumerate(w.groupby("ncls")):
        ax[0].scatter(g.pred, g.excess, s=9, color=SERIES[i], label=f"C={c}", alpha=0.7, edgecolors="none")
    lim = [w.pred.min() * 0.8, w.pred.max() * 1.2]
    ax[0].plot(lim, lim, color=INK2, lw=1, ls="--")
    ax[0].set(xscale="log", yscale="log", xlabel="predicted excess log-loss d/(2n)", ylabel="measured excess log-loss")
    ax[0].legend()
    _style(ax[0])
    for i, (fam, g) in enumerate(w.groupby("family")):
        m = g.groupby("n").ratio.median()
        ax[1].plot(m.index, m.values, marker="o", ms=4, lw=2, color=SERIES[i], label=fam)
    ax[1].axhline(1, color=INK2, lw=1, ls="--")
    ax[1].set(xlabel="n", ylabel="measured / predicted")
    _logx(ax[1], w.n)
    ax[1].legend()
    _style(ax[1])
    _save(fig, "fig_theory_rate")
    return out


def partial_summary() -> dict:
    t = load_rows("partial")
    if t.empty:
        return {}
    t = t[t.excess.notna()].copy()
    t["pred_full"] = t.delta_inf + t.d / (2 * t.n)
    t["ratio"] = t.excess / t.pred_full
    out = {"ratio_median": float(t.ratio.median()), "ratio_iqr": [float(t.ratio.quantile(0.25)), float(t.ratio.quantile(0.75))]}
    rules = t[t.graph.isin(["oracle_rule", "estimated_rule", "true", "p0.5_r1.0", "complete", "none"])]
    tab = rules.groupby(["k", "lam", "n", "graph"]).excess.mean().unstack("graph")
    tab.to_csv(out_dirs()["csv"] / "partial_rules.csv")
    if {"estimated_rule", "p0.5_r1.0"} <= set(tab.columns):
        out["estimated_rule_wins_share"] = float((tab["estimated_rule"] < tab["p0.5_r1.0"]).mean())
    t.to_csv(out_dirs()["csv"] / "partial_rows.csv", index=False)
    pr = t[t.graph.str.match(r"^p[\d.]+_r[\d.]+$") | (t.graph == "true")].copy()
    pr["precision_lvl"] = pr.graph.map(lambda g: 1.0 if g == "true" else float(g[1:].split("_r")[0]))
    pr["recall_lvl"] = pr.graph.map(lambda g: 1.0 if g == "true" else float(g.split("_r")[1]))
    plt = _plt()
    ns = sorted(pr.n.unique())
    pick = [ns[0], ns[-1]] if len(ns) > 1 else ns
    fig, ax = plt.subplots(1, len(pick), figsize=(3.3 * len(pick), 2.8), squeeze=False)
    for i, n in enumerate(pick):
        h = pr[pr.n == n].pivot_table(index="precision_lvl", columns="recall_lvl", values="excess", aggfunc="mean")
        im = ax[0, i].imshow(h.values, cmap="Blues", origin="lower", aspect="auto")
        ax[0, i].set_xticks(range(len(h.columns)), [f"{v:g}" for v in h.columns])
        ax[0, i].set_yticks(range(len(h.index)), [f"{v:g}" for v in h.index])
        ax[0, i].set(xlabel="recall", ylabel="precision", title=f"excess log-loss, n={n}")
        for (r, c), v in np.ndenumerate(h.values):
            ax[0, i].text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=6, color=INK if v < np.nanmax(h.values) * 0.6 else "white")
        fig.colorbar(im, ax=ax[0, i], fraction=0.046)
    _save(fig, "fig_partial_precision_recall")
    return out


def synth_summary(df: pd.DataFrame) -> dict:
    out = {}
    for metric, sign in (("logloss", -1), ("macro_f1", 1)):
        con = contrasts(df, "synth", metric, sign)
        if con.empty:
            continue
        con.to_csv(out_dirs()["csv"] / f"synth_contrasts_{metric}.csv", index=False)
    d = _net_frame(df, "synth", "logloss")
    if not d.empty and (d.exp == "grid").any():
        g = d[d.exp == "grid"].pivot_table(index=["family", "k", "n", "seed", "model"], columns="graph", values="logloss", aggfunc="mean")
        if {"true", "complete"} <= set(g.columns):
            gain = (g["complete"] - g["true"]).reset_index(name="gain").dropna()
            gain.to_csv(out_dirs()["csv"] / "synth_phase_gain.csv", index=False)
            plt = _plt()
            from matplotlib.colors import LinearSegmentedColormap

            fams = sorted(gain.family.unique())
            fig, ax = plt.subplots(1, len(fams), figsize=(2.8 * len(fams), 2.6), squeeze=False)
            for i, f in enumerate(fams):
                h = gain[gain.family == f].groupby(["k", "n"]).gain.mean().unstack("n")
                v = float(np.nanmax(np.abs(h.values))) or 1.0
                im = ax[0, i].imshow(h.values, cmap=LinearSegmentedColormap.from_list("div", DIVERGING), vmin=-v, vmax=v, origin="lower", aspect="auto")
                ax[0, i].set_xticks(range(len(h.columns)), [f"{int(c)}" for c in h.columns], rotation=45)
                ax[0, i].set_yticks(range(len(h.index)), [str(int(c)) for c in h.index])
                ax[0, i].set(title=f"{f}: complete minus true", xlabel="n", ylabel="k")
                fig.colorbar(im, ax=ax[0, i], fraction=0.046, label="log-loss gain of the true graph")
            _save(fig, "fig_phase_diagram")
            by_n = gain.groupby("n").gain.mean()
            out["phase_gain_small_n"] = float(by_n.iloc[0])
            out["phase_gain_large_n"] = float(by_n.iloc[-1])
    rec = df[(df.kind == "synth") & df.get("edge_auc", pd.Series(dtype=float)).notna()] if "edge_auc" in df else pd.DataFrame()
    if not rec.empty:
        r = rec.groupby(["arch", "graph", "n"]).edge_auc.mean().reset_index()
        r.to_csv(out_dirs()["csv"] / "synth_edge_recovery.csv", index=False)
        out["synth_edge_auc_mean"] = float(rec.edge_auc.mean())
    return out


def replication_summary(df: pd.DataFrame) -> dict:
    d = df[(df.kind == "replication") & (df.vseed == 0)]
    if d.empty:
        return {}
    tab = d.groupby(["gen", "n", "arch", "graph"])[["macro_f1", "logloss"]].mean().reset_index()
    tab.to_csv(out_dirs()["csv"] / "replication_metrics.csv", index=False)
    out = {}
    if "edge_auc" in d:
        rec = d[d.edge_auc.notna()].groupby(["gen", "arch", "graph"])[["edge_auc", "corr_edge_auc"]].mean().reset_index()
        rec.to_csv(out_dirs()["csv"] / "replication_edge_recovery.csv", index=False)
        out["rep_ftt_edge_auc"] = float(d[d.arch == "ftt"].edge_auc.mean()) if (d.arch == "ftt").any() else np.nan
        out["rep_learned_edge_auc"] = float(d[d.arch == "learned"].edge_auc.mean()) if (d.arch == "learned").any() else np.nan
        out["rep_corr_edge_auc"] = float(d.corr_edge_auc.mean())
    con = contrasts(df, "replication", "logloss", -1)
    if not con.empty:
        con.to_csv(out_dirs()["csv"] / "replication_contrasts.csv", index=False)
        g = con[(con.model == "attn") & (con.control == "complete")].groupby("n")["mean"].mean()
        out["rep_gain_by_n"] = {int(k): float(v) for k, v in g.items()}
        plt = _plt()
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for i, (gen, gg) in enumerate(con[(con.model == "attn") & (con.control == "complete")].groupby("gen")):
            m = gg.groupby("n")[["mean", "lo", "hi"]].mean()
            ax.plot(m.index, m["mean"], marker="o", ms=4, lw=2, color=SERIES[i], label=gen.upper())
            ax.fill_between(m.index, m["lo"], m["hi"], color=SERIES[i], alpha=0.15, lw=0)
        ax.axhline(0, color=INK2, lw=1)
        ax.set(xlabel="n", ylabel="log-loss gain, true vs complete")
        _logx(ax, con.n)
        ax.legend()
        _style(ax)
        _save(fig, "fig_replication_gain")
    return out


def domain_summary(df: pd.DataFrame, kind: str, tag: str) -> dict:
    out = {}
    for metric, sign in (("macro_f1", 1), ("logloss", -1)):
        con = contrasts(df, kind, metric, sign)
        if con.empty:
            continue
        con.to_csv(out_dirs()["csv"] / f"{tag}_contrasts_{metric}.csv", index=False)
        pl = pooled(con, SETTING[kind])
        pl.to_csv(out_dirs()["csv"] / f"{tag}_pooled_{metric}.csv", index=False)
        if metric == "macro_f1":
            main = con[con.control.isin(["complete", "rand_deg", "none"])]
            out[f"{tag}_n_contrasts"] = int(len(con))
            out[f"{tag}_share_holm_sig_positive"] = float(((con.p_holm < 0.05) & (con["mean"] > 0)).mean())
            out[f"{tag}_share_equivalent"] = float(main.equiv.mean()) if len(main) else np.nan
            out[f"{tag}_median_margin_min"] = float(main.margin_min.median()) if len(main) else np.nan
            tab = con[con.control.str.startswith("tab:")]
            if len(tab):
                out[f"{tag}_gnn_minus_best_tab"] = float(tab["mean"].median())
            _latex(pl[pl.control.isin(["complete", "rand_deg", "rand_cnt", "none"])], f"{tag}_pooled", SETTING[kind])
    return out


def _latex(df: pd.DataFrame, name: str, keys: list[str]) -> None:
    if df.empty:
        return
    keep = [k for k in keys if k in df and df[k].nunique(dropna=True) > 1]
    cols = keep + ["control", "archs", "mean", "lo", "hi", "p"]
    t = df[cols].copy()
    for c in ("mean", "lo", "hi"):
        t[c] = t[c].map(lambda v: f"{v:+.3f}")
    t["p"] = t["p"].map(lambda v: "--" if not np.isfinite(v) else f"{v:.3f}" if v >= 0.001 else "<0.001")
    (out_dirs()["tables"] / f"{name}.tex").write_text(t.to_latex(index=False, escape=True), encoding="utf-8")


def tep_figures(df: pd.DataFrame) -> dict:
    d = _net_frame(df, "tep_net", "macro_f1")
    out = {}
    if d.empty:
        return out
    plt = _plt()
    rw = d[d.graph.str.startswith("rewire_") | d.graph.isin(["process", "rand_deg", "complete", "none"])].copy()
    rw = rw[(rw.W == 10) & (rw.enc == "linear") & (rw.depth == 0)]
    if rw.graph.str.startswith("rewire_").any():
        rw = rw[rw.m.isin(rw[rw.graph.str.startswith("rewire_")].m.unique())]
        rw["rho"] = rw.graph.map(lambda g: float(g.split("_")[1]) if g.startswith("rewire_") else (0.0 if g == "process" else np.nan))
        fig, ax = plt.subplots(1, rw.m.nunique(), figsize=(3.2 * rw.m.nunique(), 2.6), squeeze=False)
        for i, (m, g) in enumerate(rw.groupby("m")):
            for j, (a, ga) in enumerate(g.groupby("model")):
                cur = ga[ga.rho.notna()].groupby("rho").macro_f1.mean()
                if len(cur) > 1:
                    ax[0, i].plot(cur.index, cur.values, marker="o", ms=4, lw=2, color=SERIES[j], label=a)
                    for ref, ls in (("complete", "--"), ("none", ":")):
                        v = ga[ga.graph == ref].macro_f1.mean()
                        if np.isfinite(v):
                            ax[0, i].axhline(v, color=SERIES[j], lw=1, ls=ls)
            ax[0, i].set(title=f"m={int(m)} runs/class", xlabel="share of process edges rewired", ylabel="macro-F1")
            if ax[0, i].get_legend_handles_labels()[0]:
                ax[0, i].legend()
            _style(ax[0, i])
        _save(fig, "fig_tep_dose_response")
        slopes = [np.polyfit(g.rho, g.macro_f1, 1)[0] for _, g in rw[rw.rho.notna()].groupby(["m", "model"]) if g.rho.nunique() > 1]
        out["tep_dose_slope_median"] = float(np.median(slopes)) if slopes else np.nan
    for col, name in (("W", "window"), ("depth", "depth")):
        sub = d[d.graph.isin(["process", "complete", "none", "rand_deg"])]
        tab = sub.groupby(["m", "model", col, "graph"]).macro_f1.mean().unstack("graph")
        tab.to_csv(out_dirs()["csv"] / f"tep_{name}_ablation.csv")
    sg = d[d.graph.isin(["units", "flows_ctrl", "units_flows", "ctrl", "units_ctrl", "process", "none"])]
    sg.groupby(["m", "model", "graph"]).macro_f1.mean().unstack("graph").to_csv(out_dirs()["csv"] / "tep_subgraphs.csv")
    if "edge_auc" in d:
        rec = d[d.edge_auc.notna()]
        if len(rec):
            r = rec.groupby(["model", "graph", "m"])[["edge_auc", "edge_p_at_m"]].agg(["mean", "std"])
            r.to_csv(out_dirs()["csv"] / "tep_edge_recovery.csv")
            out["tep_learned_edge_auc"] = float(rec[rec.model == "learned"].edge_auc.mean()) if (rec.model == "learned").any() else np.nan
            out["tep_ftt_edge_auc"] = float(rec[rec.model == "ftt"].edge_auc.mean()) if (rec.model == "ftt").any() else np.nan
            fig, ax = plt.subplots(figsize=(3.4, 2.6))
            for i, ((mdl, g), gg) in enumerate(rec.groupby(["model", "graph"])):
                cur = gg.groupby("m").edge_auc.mean()
                ax.plot(cur.index, cur.values, marker="o", ms=4, lw=2, color=SERIES[i % 8], label=f"{mdl} ({g})")
            ax.axhline(0.5, color=INK2, lw=1, ls="--")
            ax.set(xlabel="training runs per class", ylabel="AUC vs process edges")
            _logx(ax, rec.m)
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
            _style(ax)
            _save(fig, "fig_tep_edge_recovery")
    return out


def learning_curves(df: pd.DataFrame) -> dict:
    out, rows = {}, []
    specs = [("tep_net", "m", "process", {}), ("power_net", "m", "grid", {"obs": 1.0, "view": "mask", "regime": "bolted", "noise": "base"}),
             ("dga_net", "frac", "chem", {"protocol": "grouped"})]
    for kind, xcol, dom, filt in specs:
        d = _net_frame(df, kind, "logloss")
        if d.empty:
            continue
        for k, v in filt.items():
            d = d[d[k] == v]
        if kind == "tep_net":
            d = d[(d.W == 10) & (d.enc == "linear") & (d.depth == 0)]
        grp = ["model"] + [c for c in ("grid", "ds") if c in d and d[c].notna().any()]
        for key, g in d.groupby(grp, dropna=False):
            piv = g.pivot_table(index=xcol, columns="graph", values="logloss", aggfunc="mean")
            if dom not in piv or "complete" not in piv:
                continue
            gap = (piv["complete"] - piv[dom]).dropna()
            ntr = g.groupby(xcol).n_train.mean().reindex(gap.index)
            fit = slope_vs_inv_n(ntr.values, gap.values)
            rows.append({"kind": kind, "key": str(key), **fit, "points": int(len(gap)), "gap_small": float(gap.iloc[0]) if len(gap) else np.nan,
                         "gap_large": float(gap.iloc[-1]) if len(gap) else np.nan})
    lc = pd.DataFrame(rows)
    if not lc.empty:
        lc.to_csv(out_dirs()["csv"] / "learning_curve_slopes.csv", index=False)
        out["lc_share_positive_slope"] = float((lc.slope > 0).mean())
        out["lc_share_gap_shrinks"] = float((lc.gap_large.abs() <= lc.gap_small.abs()).mean())
    return out


def audit_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [("tep_audit", "process", ["m"]), ("power_audit", "grid", ["grid", "obs", "view", "m"]), ("dga_audit", "chem", ["ds", "protocol"])]
    for kind, dom, keys in specs:
        d = df[df.kind == kind]
        if d.empty:
            continue
        rnd_cnt = "rand" if kind == "dga_audit" else "rand_cnt"
        for st, g in d.groupby(keys, dropna=False):
            piv = g.pivot_table(index=["rep", "fold"], columns="graph", values="logloss", aggfunc="mean")
            rnd = [c for c in (rnd_cnt, "rand_deg") if c in piv]
            if dom not in piv or "none" not in piv or not rnd:
                continue
            gain_dom = piv["none"] - piv[dom]
            gain_rnd = piv["none"] - piv[rnd].mean(1)
            sig = nb_ttest((gain_dom - gain_rnd).dropna().values, 0.25)
            dom_t = nb_ttest(gain_dom.dropna().values, 0.25)
            per_family = {f"signal_index_{'cnt' if c == rnd_cnt else 'deg'}": float((gain_dom - (piv["none"] - piv[c])).mean()) for c in rnd}
            rows.append({"kind": kind, **dict(zip(keys, st if isinstance(st, tuple) else (st,))), "gain_domain": gain_dom.mean(), "gain_random": gain_rnd.mean(),
                         "signal_index": sig["mean"], "signal_lo": sig["lo"], "signal_hi": sig["hi"], "signal_p": sig["p"], "domain_p": dom_t["p"], **per_family})
    a = pd.DataFrame(rows)
    if not a.empty:
        a.to_csv(out_dirs()["csv"] / "audit_signal_index.csv", index=False)
    return a


def domain_map(df: pd.DataFrame, audit: pd.DataFrame) -> None:
    if audit.empty:
        return
    pts = []
    for kind, akind, dom, keys in (("tep_net", "tep_audit", "process", ["m"]), ("power_net", "power_audit", "grid", ["grid", "obs", "view", "m"]),
                                   ("dga_net", "dga_audit", "chem", ["ds", "protocol"])):
        con = contrasts(df, kind, "macro_f1", 1)
        if con.empty:
            continue
        if kind == "tep_net":
            con = con[(con.W == 10) & (con.enc == "linear") & (con.depth == 0)]
        if kind == "dga_net":
            con = con[con.frac == 1.0]
        if kind == "power_net":
            con = con[(con.regime == "bolted") & (con.noise == "base")]
        g = con[con.control == "rand_deg"].groupby(keys)["mean"].mean().reset_index(name="gnn_gain")
        a = audit[audit.kind == akind][keys + ["signal_index"]]
        pts.append(g.merge(a, on=keys).assign(domain=kind.split("_")[0]))
    if not pts:
        return
    p = pd.concat(pts)
    p.to_csv(out_dirs()["csv"] / "domain_map.csv", index=False)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for i, (dname, g) in enumerate(p.groupby("domain")):
        ax.scatter(g.signal_index, g.gnn_gain, s=24, color=SERIES[i], label=dname.upper(), edgecolors="white", linewidths=1)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(0, color=INK2, lw=1)
    ax.set(xlabel="interaction signal index (log-loss, domain - random)", ylabel="GNN macro-F1 gain over rand_deg")
    ax.legend()
    _style(ax)
    _save(fig, "fig_domain_map")


def verification(df: pd.DataFrame) -> dict:
    v = df[df.vseed > 0]
    if v.empty:
        return {}
    rows = []
    for kind in ("synth", "replication", "tep_net", "power_net", "dga_net"):
        if not (v.kind == kind).any():
            continue
        base = contrasts(df, kind, "macro_f1", 1)
        dv = df.copy()
        sel = (dv.kind == kind) & (dv.vseed > 0)
        dv.loc[sel, "vseed"] = 0
        dv = dv[(dv.kind != kind) | sel]
        ver = contrasts(dv, kind, "macro_f1", 1)
        if base.empty or ver.empty:
            continue
        keys = SETTING[kind] + ["model", "control"]
        m = base.merge(ver, on=keys, suffixes=("", "_v"))
        m = m[m.J_v >= 2]
        if m.empty:
            continue
        rows.append({"kind": kind, "contrasts": int(len(m)), "sign_agreement": float((np.sign(m["mean"]) == np.sign(m["mean_v"])).mean()),
                     "ci_overlap": float(((m.lo <= m.hi_v) & (m.lo_v <= m.hi)).mean()), "median_abs_diff": float((m["mean"] - m["mean_v"]).abs().median()),
                     "significance_agreement": float(((m.p < 0.05) == (m.p_v < 0.05)).mean())})
    r = pd.DataFrame(rows)
    if not r.empty:
        r.to_csv(out_dirs()["csv"] / "verification_concordance.csv", index=False)
    return {f"verify_{row.kind}_sign_agreement": row.sign_agreement for row in r.itertuples()} if not r.empty else {}


def best_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, tab, keys in (("tep_net", "tep_tab", ["m"]), ("power_net", "power_tab", ["grid", "obs", "view", "m"]), ("dga_net", "dga_tab", ["ds", "protocol"])):
        d = df[(df.kind.isin([kind, tab])) & (df.vseed == 0) & (df.get("phase", "main") != "tune")].copy()
        if d.empty:
            continue
        if kind == "tep_net":
            d = d[(d.W.fillna(10) == 10) & (d.enc.fillna("linear") == "linear") & (d.depth == 0) & ~d.graph.fillna("").str.startswith("rewire")]
        if kind == "power_net":
            d = d[(d.regime == "bolted") & (d.noise == "base")]
        if kind == "dga_net":
            d = d[d.frac == 1.0]
        d["condition"] = d.model + ":" + d.graph.fillna(d.get("features", pd.Series("", index=d.index)).fillna("-"))
        for st, g in d.groupby(keys, dropna=False):
            m = g.groupby("condition").macro_f1.mean().sort_values(ascending=False)
            rows.append({"kind": kind, **dict(zip(keys, st if isinstance(st, tuple) else (st,))), "best": m.index[0], "best_f1": m.iloc[0],
                         "best_graph_model": next((c for c in m.index if c.split(":")[1] not in ("-", "raw", "ratios", "learned")), None)})
    b = pd.DataFrame(rows)
    if not b.empty:
        b.to_csv(out_dirs()["csv"] / "best_models.csv", index=False)
    return b


def bench_summary(df: pd.DataFrame) -> dict:
    d = df[(df.kind == "tep_bench") & df.get("macro_f1", pd.Series(dtype=float)).notna()] if "macro_f1" in df else pd.DataFrame()
    if d.empty:
        return {}
    tab = d.groupby(["model", "graph"]).macro_f1.agg(["mean", "std", "count"]).reset_index().sort_values("mean", ascending=False)
    tab.to_csv(out_dirs()["csv"] / "tep_braatz_benchmark.csv", index=False)
    out = {"bench_best_f1": float(tab["mean"].iloc[0])}
    proc = tab[tab.graph == "process"]
    if len(proc):
        out["bench_best_process_f1"] = float(proc["mean"].max())
    return out


def _macro_name(k: str) -> str:
    parts = re.split(r"[^A-Za-z0-9]", k)
    s = "".join(p.capitalize() for p in parts if p)
    s = re.sub(r"\d", lambda m: "ABCDEFGHIJ"[int(m.group())], s)
    return "Num" + s


def write_macros(numbers: dict) -> Path:
    lines = ["% generated by dgbench.analysis, do not edit"]
    for k, v in sorted(numbers.items()):
        if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v):
            lines.append(f"\\newcommand{{\\{_macro_name(k)}}}{{{v:.3f}}}" if isinstance(v, (float, np.floating)) else f"\\newcommand{{\\{_macro_name(k)}}}{{{v}}}")
    p = paths().results / "paper_macros.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def check_numbers(tex: Path, tol: float = 0.0015) -> dict:
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (paths().results / "paper_macros.tex").read_text(encoding="utf-8")))
    src = Path(tex).read_text(encoding="utf-8", errors="replace")
    used = set(re.findall(r"\\(Num\w+)", src))
    undefined = sorted(u for u in used if u not in macros)
    nums = json.loads((paths().results / "numbers.json").read_text(encoding="utf-8"))
    known = [float(v) for v in nums.values() if isinstance(v, (int, float))]
    for f in (paths().results / "csv").glob("*.csv"):
        try:
            known += pd.read_csv(f).select_dtypes("number").to_numpy().ravel().tolist()
        except Exception:
            continue
    known = np.array([k for k in known if np.isfinite(k)])
    body = re.sub(r"%.*", "", src)
    lits = [float(x) for x in re.findall(r"(?<![\w.])[-+]?\d*\.\d{2,4}(?![\w.])", body)]
    unmatched = sorted({x for x in lits if not np.any(np.abs(known - x) <= tol) and not np.any(np.abs(np.abs(known) - abs(x)) <= tol)})
    return {"macros_used": len(used), "undefined_macros": undefined, "literal_numbers": len(lits), "unmatched_literals": unmatched}


def report(numbers: dict, plan: dict | None = None) -> Path:
    lines = ["# Results report", "", f"Output folder: `{paths().results}`", ""]
    if plan:
        lines += ["## Job coverage", "", "| Experiment | Title | Jobs | Done |", "|---|---|---|---|"]
        lines += [f"| {k} | {v.get('title', '')} | {v.get('main_jobs', '')} | {v.get('main_done', '')} |" for k, v in plan.items()]
        lines.append("")
    lines += ["## Key numbers", "", "| Name | Value |", "|---|---|"]
    for k, v in sorted(numbers.items()):
        lines.append(f"| `{k}` | {v if not isinstance(v, float) else round(v, 4)} |")
    lines += ["", "## Files", ""]
    for sub in ("csv", "tables", "figures"):
        fs = sorted(p.name for p in (paths().results / sub).glob("*"))
        lines.append(f"- **{sub}**: " + ", ".join(fs))
    p = paths().results / "report.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run_all(plan: dict | None = None, log=print) -> dict:
    df = load()
    log(f"analysis: {len(df)} cached results")
    numbers: dict = {}
    steps = [("theory", theory_summary), ("partial", partial_summary), ("synthetic", lambda: synth_summary(df)), ("replication", lambda: replication_summary(df)),
             ("tep", lambda: domain_summary(df, "tep_net", "tep")), ("tep_figures", lambda: tep_figures(df)), ("power", lambda: domain_summary(df, "power_net", "power")),
             ("derfault", lambda: domain_summary(df, "der_net", "derfault")), ("dga", lambda: domain_summary(df, "dga_net", "dga")),
             ("curves", lambda: learning_curves(df)), ("bench", lambda: bench_summary(df)), ("verification", lambda: verification(df))]
    for name, fn in steps:
        try:
            res = fn() or {}
            numbers.update({(k if k.startswith(name[:3]) else f"{name}_{k}"): v for k, v in res.items()})
        except Exception as e:
            log(f"   analysis step {name} failed: {e!r}"[:300])
    try:
        a = audit_summary(df)
        domain_map(df, a)
        if not a.empty:
            numbers.update({f"audit_{k}_signal_median": float(g.signal_index.median()) for k, g in a.groupby("kind")})
    except Exception as e:
        log(f"   audit step failed: {e!r}"[:300])
    try:
        best_models(df)
    except Exception as e:
        log(f"   best-model step failed: {e!r}"[:300])
    clean = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in numbers.items()}
    (paths().results / "numbers.json").write_text(json.dumps(clean, indent=1, default=float), encoding="utf-8")
    write_macros({k: v for k, v in clean.items() if not isinstance(v, (list, dict))})
    report(clean, plan)
    return clean
