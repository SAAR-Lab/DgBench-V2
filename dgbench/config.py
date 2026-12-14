from __future__ import annotations

import copy
import json
import os
from typing import Any

GNN_ARCHS = ["attn", "gatv2", "gcn", "sage", "gin", "gated", "gtbias"]
CONTROLS = ["complete", "rand_deg", "rand_cnt", "corr", "none"]

SMOKE: dict[str, Any] = {
    "train": {"epochs": 6, "patience": 2, "min_steps": 8, "batch": 256, "n_cfg": 2, "tab_context": 2000, "tabicl_estimators": 2},
    "theory": {
        "families": ["chain", "er"], "ks": [8], "classes": [4], "ns": [300, 3000], "lams": [1.0, 0.0], "seeds": 1, "ntest": 4000,
        "partial_ks": [12], "partial_lams": [0.5], "partial_ns": [1000, 5000], "partial_seeds": 1, "partial_levels": [0.5, 1.0],
    },
    "synthetic": {
        "families": ["chain"], "ks": [8], "ns": [300, 3000], "seeds": 2, "archs": ["attn", "gated"], "graphs": ["true", "complete", "rand_deg", "none"],
        "kinds": ["xor"], "kind_k": 8, "lams": [0.0], "partial_k": 8, "partial_levels": [0.5, 1.0], "partial_archs": ["attn"], "ntest": 2000,
        "extra_archs": [],
    },
    "replication": {"generators": ["mvn", "scm"], "ns": [1000, 3000], "seeds": 2, "p": 10},
    "tep": {
        "nrun": 6, "nval": 1, "ntest_frac": 0.2, "ms": [2, 4], "reps": 1, "folds": [0, 1], "archs": ["attn", "gcn"],
        "graphs": ["process", "complete", "rand_deg", "none"], "seq": ["mlp"], "tab": ["rf", "logreg", "tabicl"], "ab_archs": ["attn"],
        "ab_ms": [4], "rho": [0.5, 1.0], "rho_real": 1, "depths": [1, 3], "windows": [5], "bench_seeds": [0], "bench_archs": ["attn"],
        "onset_range": [10, 30], "post_onset": 120, "stride": 16, "recover_archs": ["learned", "ftt"],
    },
    "power": {
        "grids": ["case33"], "npc": 12, "nval": 2, "ms": [8], "obs": [1.0, 0.5], "views": ["mask", "drop"], "regimes": ["bolted"],
        "noise": ["base"], "reps": 1, "folds": [0, 1], "archs": ["attn", "gcn"], "graphs": ["grid", "complete", "rand_deg", "none"],
        "tab": ["rf", "logreg"], "lc_ms": [4, 8],
    },
    "derfault": {"enabled": True, "tasks": ["type"], "ms": [20], "archs": ["attn"], "reps": 1, "folds": [0]},
    "dga": {
        "dbs": ["iectc10"], "reps": 1, "archs": ["attn", "gated"], "graphs": ["chem", "complete", "rand_deg", "none"], "protocols": ["orig", "grouped"],
        "tab": ["rf", "logreg"], "fracs": [0.5, 1.0], "audit_draws": 2,
    },
    "audit": {"draws": 2},
    "verify": {"fraction": 0.5, "seed_offset": 7919},
}

STANDARD: dict[str, Any] = {
    "train": {"epochs": 300, "patience": 25, "min_steps": 300, "batch": 256, "n_cfg": 6, "tab_context": 10000, "tabicl_estimators": 8},
    "theory": {
        "families": ["chain", "tree", "er", "block"], "ks": [8, 16, 32], "classes": [2, 4, 8], "ns": [100, 300, 1000, 3000, 10000, 30000, 100000],
        "lams": [1.0, 0.0], "seeds": 6, "ntest": 20000,
        "partial_ks": [12, 24], "partial_lams": [0.25, 0.5, 1.0], "partial_ns": [500, 1500, 5000, 15000, 50000], "partial_seeds": 6,
        "partial_levels": [0.25, 0.5, 0.75, 1.0],
    },
    "synthetic": {
        "families": ["chain", "er", "block"], "ks": [8, 16, 32], "ns": [150, 500, 1500, 5000, 15000], "seeds": 6, "archs": ["attn", "gcn", "gated", "gtbias"],
        "graphs": ["true", "complete", "rand_deg", "none"], "kinds": ["max", "tanh", "xor", "triple"], "kind_k": 16, "lams": [0.0, 0.5],
        "partial_k": 16, "partial_levels": [0.25, 0.5, 0.75, 1.0], "partial_archs": ["attn", "gated"], "ntest": 8000, "extra_archs": [],
    },
    "replication": {"generators": ["mvn", "scm"], "ns": [1000, 2000, 4000, 8000, 16000], "seeds": 6, "p": 10},
    "tep": {
        "nrun": 200, "nval": 8, "ntest_frac": 0.2, "ms": [2, 4, 7, 14, 28, 56, 140], "reps": 2, "folds": [0, 1, 2, 3, 4],
        "archs": ["attn", "gatv2", "gcn", "gated", "gtbias"], "graphs": ["process", "complete", "rand_deg", "rand_cnt", "corr", "none"],
        "seq": ["mlp", "tcn", "lstm"], "tab": ["rf", "hgb", "logreg", "tabicl"], "ab_archs": ["attn", "gated"], "ab_ms": [7, 28],
        "rho": [0.25, 0.5, 0.75, 1.0], "rho_real": 3, "depths": [1, 2, 3, 4], "windows": [1, 5, 10, 20], "bench_seeds": [0, 1, 2, 3, 4],
        "bench_archs": ["attn", "gcn", "gated"], "onset_range": [10, 60], "post_onset": 260, "stride": 16, "recover_archs": ["learned", "ftt", "gtbias"],
    },
    "power": {
        "grids": ["case33", "case118"], "npc": 600, "nval": 20, "ms": [10, 30, 100, 300], "obs": [1.0, 0.5, 0.3], "views": ["mask", "drop"],
        "regimes": ["bolted", "hif"], "noise": ["low", "base", "high"], "reps": 2, "folds": [0, 1, 2, 3, 4],
        "archs": ["attn", "gcn", "gated", "gtbias"], "graphs": ["grid", "complete", "rand_deg", "rand_cnt", "corr", "none", "grid2hop"],
        "tab": ["rf", "hgb", "logreg", "tabicl"], "lc_ms": [10, 30, 100, 300],
    },
    "derfault": {"enabled": True, "tasks": ["type", "zone"], "ms": [25, 100, 400], "archs": ["attn", "gcn", "gated"], "reps": 2, "folds": [0, 1, 2, 3, 4]},
    "dga": {
        "dbs": ["repo", "iectc10", "ds589", "dga2000"], "reps": 5, "archs": ["attn", "gcn", "gated", "gtbias", "gin"],
        "graphs": ["chem", "complete", "rand_deg", "rand_cnt", "none"], "protocols": ["orig", "grouped"], "tab": ["rf", "hgb", "logreg", "tabicl"],
        "fracs": [0.25, 0.5, 0.75, 1.0], "audit_draws": 10,
    },
    "audit": {"draws": 10},
    "verify": {"fraction": 0.1, "seed_offset": 7919},
}


def _full() -> dict[str, Any]:
    p = copy.deepcopy(STANDARD)
    p["train"].update(n_cfg=8)
    p["theory"].update(seeds=10, partial_seeds=10)
    p["synthetic"].update(families=["chain", "tree", "er", "block"], ns=[150, 500, 1500, 5000, 15000, 50000], seeds=10, extra_archs=["gatv2", "sage", "gin"])
    p["replication"].update(seeds=10)
    p["tep"].update(archs=GNN_ARCHS, ab_archs=["attn", "gcn", "gated"], reps=2)
    p["power"].update(archs=["attn", "gatv2", "gcn", "gated", "gtbias", "gin"], npc=800)
    p["derfault"].update(archs=["attn", "gcn", "gated", "gtbias"])
    p["dga"].update(archs=GNN_ARCHS)
    return p


PROFILES = {"smoke": SMOKE, "standard": STANDARD, "full": _full()}


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(name: str | None = None, overrides: dict | None = None) -> dict[str, Any]:
    name = name or os.environ.get("DGB_PROFILE", "standard")
    prof = deep_update(PROFILES[name], overrides or json.loads(os.environ.get("DGB_OVERRIDES", "{}")))
    prof["name"] = name
    return prof


def export_env(prof: dict) -> None:
    os.environ["DGB_PROFILE"] = prof["name"]
    os.environ["DGB_PROFILE_JSON"] = json.dumps(prof)


def active() -> dict[str, Any]:
    raw = os.environ.get("DGB_PROFILE_JSON")
    return json.loads(raw) if raw else load()
