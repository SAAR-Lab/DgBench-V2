from __future__ import annotations

from collections import deque
from typing import Iterable, Sequence

import numpy as np

Edge = tuple[int, int]


def canon(edges: Iterable[Sequence[int]]) -> list[Edge]:
    return sorted({(int(min(a, b)), int(max(a, b))) for a, b in edges if a != b})


def all_pairs(k: int) -> list[Edge]:
    return [(i, j) for i in range(k) for j in range(i + 1, k)]


def adjacency(edges: Iterable[Edge], k: int) -> np.ndarray:
    a = np.zeros((k, k), np.float32)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    return a


def from_adjacency(a: np.ndarray) -> list[Edge]:
    i, j = np.nonzero(np.triu(a, 1))
    return list(zip(i.tolist(), j.tolist()))


def chain(k: int, rng: np.random.Generator) -> list[Edge]:
    p = rng.permutation(k)
    return canon((p[i], p[i + 1]) for i in range(k - 1))


def tree(k: int, rng: np.random.Generator) -> list[Edge]:
    p = rng.permutation(k)
    return canon((p[i], p[rng.integers(i)]) for i in range(1, k))


def erdos_renyi(k: int, rng: np.random.Generator, mean_degree: float = 2.2) -> list[Edge]:
    edges = set(chain(k, rng))
    target = max(k - 1, int(round(mean_degree * k / 2)))
    while len(edges) < target:
        i, j = rng.choice(k, 2, replace=False)
        edges.add((int(min(i, j)), int(max(i, j))))
    return sorted(edges)


def blocks(k: int, rng: np.random.Generator, n_blocks: int | None = None, p_in: float = 0.6) -> list[Edge]:
    n_blocks = n_blocks or max(2, k // 6)
    lab = rng.permutation(np.arange(k) % n_blocks)
    edges = set()
    for b in range(n_blocks):
        members = np.flatnonzero(lab == b)
        edges |= set(canon((members[i], members[i + 1]) for i in range(len(members) - 1)))
        for i, j in all_pairs(len(members)):
            if rng.uniform() < p_in * 2 / max(len(members), 2):
                edges.add((int(min(members[i], members[j])), int(max(members[i], members[j]))))
    heads = [int(np.flatnonzero(lab == b)[0]) for b in range(n_blocks)]
    edges |= set(canon((heads[b], heads[b + 1]) for b in range(n_blocks - 1)))
    return sorted(edges)


FAMILIES = {"chain": chain, "tree": tree, "er": erdos_renyi, "block": blocks}


def family(name: str, k: int, rng: np.random.Generator) -> list[Edge]:
    return FAMILIES[name](k, rng)


def rand_degree(edges: Sequence[Edge], rng: np.random.Generator, swaps: int = 20) -> list[Edge]:
    e = set(map(tuple, edges))
    if len(e) < 2:
        return sorted(e)
    lst = sorted(e)
    for _ in range(swaps * len(e)):
        t = rng.choice(len(lst), 2, replace=False)
        (a, b), (c, d) = lst[t[0]], lst[t[1]]
        if rng.uniform() < 0.5:
            c, d = d, c
        e1, e2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        if a != d and c != b and e1 not in e and e2 not in e and e1 != e2:
            e -= {lst[t[0]], lst[t[1]]}
            e |= {e1, e2}
            lst = sorted(e)
    return sorted(e)


def rand_count(m: int, k: int, rng: np.random.Generator) -> list[Edge]:
    pairs = all_pairs(k)
    return sorted(pairs[t] for t in rng.choice(len(pairs), min(m, len(pairs)), replace=False))


def corr_graph(x2d: np.ndarray, m: int) -> list[Edge]:
    k = x2d.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.abs(np.nan_to_num(np.corrcoef(x2d.T), nan=0.0))
    np.fill_diagonal(c, -1)
    iu = np.triu_indices(k, 1)
    top = np.argsort(-c[iu], kind="stable")[:m]
    return sorted(zip(iu[0][top].tolist(), iu[1][top].tolist()))


def rewire(edges: Sequence[Edge], rho: float, k: int, rng: np.random.Generator) -> list[Edge]:
    e = list(map(tuple, edges))
    r = int(round(rho * len(e)))
    keep = [e[t] for t in sorted(rng.permutation(len(e))[r:])]
    s = set(e)
    non = [p for p in all_pairs(k) if p not in s]
    add = [non[t] for t in rng.choice(len(non), min(r, len(non)), replace=False)]
    return sorted(keep + add)


def precision_recall_graph(true: Sequence[Edge], k: int, precision: float, recall: float, rng: np.random.Generator) -> list[Edge]:
    true = list(true)
    n_keep = int(round(recall * len(true)))
    keep = [true[t] for t in sorted(rng.permutation(len(true))[:n_keep])]
    n_spur = int(round(n_keep * (1 - precision) / max(precision, 1e-9))) if n_keep else int(round(len(true) * (1 - precision)))
    s = set(true)
    non = [p for p in all_pairs(k) if p not in s]
    spur = [non[t] for t in rng.permutation(len(non))[: min(n_spur, len(non))]]
    return sorted(keep + spur)


def two_hop(edges: Sequence[Edge], k: int) -> list[Edge]:
    a = adjacency(edges, k)
    a2 = ((a @ a + a) > 0).astype(np.float32)
    np.fill_diagonal(a2, 0)
    return from_adjacency(a2)


def kron_reduce(edges: Sequence[Edge], k: int, observed: np.ndarray) -> list[Edge]:
    nbr = [[] for _ in range(k)]
    for i, j in edges:
        nbr[i].append(j)
        nbr[j].append(i)
    obs_idx = np.flatnonzero(observed)
    pos = {int(v): t for t, v in enumerate(obs_idx)}
    out = set()
    for s in obs_idx:
        seen = {int(s)}
        q = deque([int(s)])
        while q:
            u = q.popleft()
            for v in nbr[u]:
                if v in seen:
                    continue
                seen.add(v)
                if observed[v]:
                    a, b = pos[int(s)], pos[v]
                    out.add((min(a, b), max(a, b)))
                else:
                    q.append(v)
    return sorted(out)


def edge_recovery(scores: np.ndarray, true: Sequence[Edge]) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    k = scores.shape[0]
    s = (scores + scores.T) / 2
    iu = np.triu_indices(k, 1)
    lab = adjacency(true, k)[iu]
    val = s[iu]
    if lab.min() == lab.max():
        return {"edge_auc": float("nan"), "edge_ap": float("nan"), "edge_p_at_m": float("nan")}
    m = int(lab.sum())
    top = np.argsort(-val, kind="stable")[:m]
    return {
        "edge_auc": float(roc_auc_score(lab, val)),
        "edge_ap": float(average_precision_score(lab, val)),
        "edge_p_at_m": float(lab[top].mean()),
        "edge_base_rate": float(lab.mean()),
    }


def connected_components(n: int, pairs: np.ndarray) -> np.ndarray:
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])
