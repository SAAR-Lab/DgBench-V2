from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import config
from .. import graphs as gr
from ..logit import fit_logit, logloss, predict_logit, products
from ..train import DEFAULT_CFG, cfg_list, train_eval

TEMP = 0.5
PHI = {
    "prod": lambda a, b: a * b,
    "max": lambda a, b: np.maximum(a, b) - 0.5642,
    "tanh": lambda a, b: np.tanh(2 * a) * np.tanh(2 * b),
    "xor": lambda a, b: np.sign(a) * np.sign(b),
}


def softmax(z: np.ndarray) -> np.ndarray:
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


class LogitTask:
    def __init__(self, family: str, k: int, ncls: int, lam: float, seed: int):
        rng = np.random.default_rng([k, ncls, seed, int(1000 * lam), sum(map(ord, family))])
        self.k, self.ncls, self.lam = k, ncls, lam
        self.edges = gr.family(family, k, rng)
        self.aw = rng.normal(0, 1, (len(self.edges), ncls))
        self.bw = rng.normal(0, 1, (k, ncls)) * (0.3 if lam > 0 else 1.0)
        pop = np.random.default_rng(7).normal(0, 1, (100000, k))
        self.scale = self.raw(pop).std(0, keepdims=True)
        self.rng_graph = np.random.default_rng([k, ncls, seed, 99])

    def raw(self, x: np.ndarray) -> np.ndarray:
        return self.lam * products(x, self.edges)[:, self.k :] @ self.aw + x @ self.bw

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.raw(x) / self.scale / TEMP

    def sample(self, n: int, seed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.random.default_rng(seed)
        x = r.normal(0, 1, (n, self.k))
        lg = self.logits(x)
        return x, np.argmax(lg + r.gumbel(size=lg.shape), 1), lg

    def strength(self) -> np.ndarray:
        x = np.random.default_rng(11).normal(0, 1, (20000, self.k))
        p = softmax(self.logits(x))
        sig = np.einsum("nc,cd->cd", p, np.eye(self.ncls)) / len(p) - p.T @ p / len(p)
        abar = self.lam * self.aw / self.scale / TEMP
        return np.einsum("ec,cd,ed->e", abar, sig, abar)


def _excess_rows(task: LogitTask, graphs: dict, ns, seed_base, ntest: int, extra=None) -> list[dict]:
    xte, yte, lte = task.sample(ntest, [seed_base, 1])
    bayes = logloss(softmax(lte), yte)
    true = set(task.edges)
    rows = []
    for n in ns:
        xtr, ytr, _ = task.sample(n, [seed_base, 2, n])
        gn = dict(graphs)
        if extra:
            gn.update(extra(n, xtr, ytr))
        for g, e in gn.items():
            d = (task.ncls - 1) * (1 + task.k + len(e))
            well = true <= set(e)
            row = {"graph": g, "n": n, "edges": len(e), "d": d, "well_specified": well, "bayes": bayes, "pred": d / (2 * n) if well else np.nan,
                   "recall": len(true & set(e)) / max(len(true), 1), "precision": len(true & set(e)) / max(len(e), 1)}
            if d > 0.5 * n * (task.ncls - 1):
                rows.append(dict(row, excess=np.nan))
                continue
            m = fit_logit(products(xtr, e), ytr, task.ncls)
            p = predict_logit(m, products(xte, e))
            rows.append(dict(row, excess=logloss(p, yte) - bayes, acc=float((p.argmax(1) == yte).mean())))
    return rows


def job_theory(j: dict) -> dict:
    p = config.active()["theory"]
    t = LogitTask(j["family"], j["k"], j["ncls"], j["lam"], j["seed"])
    g = {"true": t.edges, "none": [], "complete": gr.all_pairs(t.k), "rand_deg": gr.rand_degree(t.edges, t.rng_graph)}
    return {"rows": _excess_rows(t, g, p["ns"], [j["k"], j["ncls"], j["seed"], 5], p["ntest"]), "true_edges": len(t.edges)}


def job_partial(j: dict) -> dict:
    p = config.active()["theory"]
    t = LogitTask("er", j["k"], 4, j["lam"], j["seed"])
    rng = np.random.default_rng([j["k"], j["seed"], 7])
    levels = p["partial_levels"]
    g = {"true": t.edges, "none": [], "complete": gr.all_pairs(t.k)}
    for pr in levels:
        for rc in levels:
            if (pr, rc) != (1.0, 1.0):
                g[f"p{pr}_r{rc}"] = gr.precision_recall_graph(t.edges, t.k, pr, rc, rng)
    s = t.strength()
    xi, yi, _ = t.sample(100000, [j["k"], j["seed"], 8])
    xte, yte, lte = t.sample(p["ntest"], [j["k"], j["seed"], 1])
    bayes = logloss(softmax(lte), yte)
    dinf = {}
    for name, e in g.items():
        if set(t.edges) <= set(e):
            dinf[name] = 0.0
        else:
            dinf[name] = logloss(predict_logit(fit_logit(products(xi, e), yi, 4), products(xte, e)), yte) - bayes
    cand = g.get(f"p0.5_r1.0", gr.all_pairs(t.k))

    def rules(n, xtr, ytr):
        m = fit_logit(products(xtr, cand), ytr, 4)
        w = m["w"].cpu().numpy()[t.k :]
        pr_ = predict_logit(m, products(xtr, cand))
        sig = np.diag(pr_.mean(0)) - pr_.T @ pr_ / len(pr_)
        sh = np.einsum("ec,cd,ed->e", w, sig, w)
        return {"oracle_rule": [e for e, v in zip(t.edges, s) if v > 3 / n], "estimated_rule": [e for e, v in zip(cand, sh) if v > 6 / n]}

    rows = _excess_rows(t, g, p["partial_ns"], [j["k"], j["seed"], 9], p["ntest"], rules)
    missed_strength = {name: float(0.5 * sum(v for e, v in zip(t.edges, s) if e not in set(es))) for name, es in g.items()}
    for r in rows:
        r["delta_inf"] = dinf.get(r["graph"], np.nan)
        r["delta2"] = missed_strength.get(r["graph"], np.nan)
    return {"rows": rows, "true_edges": len(t.edges)}


class GNNTask:
    def __init__(self, family: str, k: int, seed: int, kind: str, lam: float, ncls: int = 4):
        rng = np.random.default_rng([k, seed, sum(map(ord, family)), sum(map(ord, kind)), int(1000 * lam)])
        self.k, self.kind, self.lam, self.ncls = k, kind, lam, ncls
        self.edges = gr.family(family, k, rng)
        self.hyper = None
        if kind == "triple":
            nb = {i: [b for e in self.edges for b in e if i in e and b != i] for i in range(k)}
            paths = sorted({tuple(sorted((a, i, b))) for i in range(k) for a in nb[i] for b in nb[i] if a < b})
            self.hyper = [paths[t] for t in rng.permutation(len(paths))[: len(self.edges)]] or [(0, 1, 2)]
            self.true = gr.canon(p for a, b, c in self.hyper for p in ((a, b), (b, c), (a, c)))
        else:
            self.true = self.edges
        self.aw = rng.normal(0, 1, (len(self.hyper or self.edges), ncls))
        self.bw = rng.normal(0, 1, (k, ncls)) * 0.3
        self.scale = self.raw(np.random.default_rng(7).normal(0, 1, (100000, k))).std(0, keepdims=True)
        g = np.random.default_rng([k, seed, 5000])
        non = [e for e in gr.all_pairs(k) if e not in set(self.true)]
        self.graphs = {"true": self.true, "complete": gr.all_pairs(k), "none": [], "rand_deg": gr.rand_degree(self.true, g),
                       "rand_cnt": gr.rand_count(len(self.true), k, g)}
        self._g = g
        self._non = non

    def raw(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "triple":
            pm = np.stack([x[:, a] * x[:, b] * x[:, c] for a, b, c in self.hyper], 1)
        else:
            pm = np.stack([PHI[self.kind](x[:, i], x[:, j]) for i, j in self.edges], 1)
        return self.lam * pm @ self.aw + x @ self.bw

    def graph(self, name: str) -> list:
        if name in ("-", "learned"):
            return []
        if name in self.graphs:
            return self.graphs[name]
        if name.startswith("p") and "_r" in name:
            pr, rc = name[1:].split("_r")
            return gr.precision_recall_graph(self.true, self.k, float(pr), float(rc), np.random.default_rng([self.k, 77, int(100 * float(pr)), int(100 * float(rc))]))
        raise ValueError(name)

    def sample(self, n: int, seed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.random.default_rng(seed)
        x = r.normal(0, 1, (n, self.k))
        lg = self.raw(x) / self.scale / TEMP
        return x.astype(np.float32)[:, :, None], np.argmax(lg + r.gumbel(size=lg.shape), 1), lg


@lru_cache(maxsize=4)
def _gnn_task(family, k, seed, kind, lam):
    return GNNTask(family, k, seed, kind, lam)


@lru_cache(maxsize=4)
def _gnn_data(family, k, seed, kind, lam, n, ntest, vseed):
    t = _gnn_task(family, k, seed, kind, lam)
    xte, yte, lte = t.sample(ntest, [k, seed, 1, vseed])
    xa, ya, _ = t.sample(int(n * 1.25), [k, seed, 2, n, vseed])
    return xa[:n], ya[:n], xa[n:], ya[n:], xte, yte, logloss(softmax(lte), yte)


def job_synth(j: dict) -> dict:
    p = config.active()["synthetic"]
    t = _gnn_task(j["family"], j["k"], j["seed"], j["ktype"], j["lam"])
    xtr, ytr, xva, yva, xte, yte, bayes = _gnn_data(j["family"], j["k"], j["seed"], j["ktype"], j["lam"], j["n"], p["ntest"], j.get("vseed", 0))
    recover = t.true if j["arch"] in ("learned", "ftt") or j["graph"] in ("complete", "none") else None
    cfg = cfg_list()[j["cfg"]] if "cfg" in j else DEFAULT_CFG
    out = train_eval(j["arch"], t.graph(j["graph"]), t.k, xtr, ytr, xva, yva, xte, yte, t.ncls, cfg, 1000 * j["seed"] + j["n"] + j.get("vseed", 0),
                     recover=recover, evaluate=j.get("phase") != "tune")
    out.pop("per_class_f1", None)
    out.update(bayes_logloss=bayes, true_edges=len(t.true))
    return out


class ReplicationTask:
    def __init__(self, gen: str, p: int, seed: int, ncls: int = 4):
        rng = np.random.default_rng([p, seed, sum(map(ord, gen))])
        self.gen, self.k, self.ncls = gen, p, ncls
        self.edges = gr.erdos_renyi(p, rng, 2.0)
        a = gr.adjacency(self.edges, p)
        if gen == "mvn":
            prec = np.eye(p) + 0.35 * a * rng.choice([-1, 1], (p, p))
            prec = (prec + prec.T) / 2
            prec += np.eye(p) * max(0.0, 0.1 - np.linalg.eigvalsh(prec).min())
            cov = np.linalg.inv(prec)
            dsd = np.sqrt(np.diag(cov))
            self.chol = np.linalg.cholesky(cov / np.outer(dsd, dsd))
        else:
            order = rng.permutation(p)
            rank = np.argsort(order)
            self.parents = {j: [i for i in range(p) if a[i, j] and rank[i] < rank[j]] for j in range(p)}
            self.order = order
            self.w = {j: rng.normal(0, 1, len(self.parents[j])) for j in range(p)}
        self.aw = rng.normal(0, 1, (len(self.edges), ncls))
        self.bw = rng.normal(0, 1, (p, ncls)) * 0.3
        x0 = self.features(np.random.default_rng(3), 100000)
        self.mu, self.sd = x0.mean(0), x0.std(0) + 1e-9
        self.scale = self.raw((x0 - self.mu) / self.sd).std(0, keepdims=True)

    def features(self, r: np.random.Generator, n: int) -> np.ndarray:
        if self.gen == "mvn":
            return r.normal(0, 1, (n, self.k)) @ self.chol.T
        x = np.zeros((n, self.k))
        for j in self.order:
            par = self.parents[j]
            x[:, j] = (np.tanh(x[:, par] @ self.w[j]) if par else 0.0) + r.normal(0, 0.6, n)
        return x

    def raw(self, z: np.ndarray) -> np.ndarray:
        return products(z, self.edges)[:, self.k :] @ self.aw + z @ self.bw

    def sample(self, n: int, seed) -> tuple[np.ndarray, np.ndarray]:
        r = np.random.default_rng(seed)
        z = (self.features(r, n) - self.mu) / self.sd
        lg = self.raw(z) / self.scale / TEMP
        return z.astype(np.float32)[:, :, None], np.argmax(lg + r.gumbel(size=lg.shape), 1)


@lru_cache(maxsize=2)
def _rep_task(gen, p, seed):
    return ReplicationTask(gen, p, seed)


def job_replication(j: dict) -> dict:
    t = _rep_task(j["gen"], j["p"], j["seed"])
    xa, ya = t.sample(int(j["n"] * 1.25), [j["seed"], j["n"], 2, j.get("vseed", 0)])
    xte, yte = t.sample(10000, [j["seed"], 1, j.get("vseed", 0)])
    n = j["n"]
    e = {"true": t.edges, "complete": gr.all_pairs(t.k), "none": [], "rand_deg": gr.rand_degree(t.edges, np.random.default_rng(j["seed"])), "-": [],
         "learned": []}[j["graph"]]
    recover = t.edges if j["arch"] in ("learned", "ftt") or j["graph"] in ("complete", "none") else None
    out = train_eval(j["arch"], e, t.k, xa[:n], ya[:n], xa[n:], ya[n:], xte, yte, t.ncls, DEFAULT_CFG, 31 * j["seed"] + n + j.get("vseed", 0), recover=recover)
    out.pop("per_class_f1", None)
    corr = gr.edge_recovery(np.abs(np.corrcoef(xa[:n, :, 0].T)), t.edges)
    out.update({f"corr_{k}": v for k, v in corr.items()})
    return out
