from __future__ import annotations

import collections
import json
import multiprocessing as mp
import os
import platform
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Callable, Iterable

import numpy as np

from . import config
from .cache import Cache, key_of
from .env import hardware, paths

GROUP_KEYS = {
    "theory": ("family", "k"), "partial": ("k",), "synth": ("family", "k", "seed", "ktype", "lam", "n"), "replication": ("gen", "seed", "n"),
    "tep_net": ("rep", "fold", "m", "W"), "tep_tab": ("rep", "fold", "m", "W"), "tep_audit": ("rep", "fold", "m"), "tep_bench": (),
    "power_net": ("grid", "regime", "noise", "rep", "fold", "m", "obs", "view"), "power_tab": ("grid", "regime", "noise", "rep", "fold", "m", "obs", "view"),
    "power_audit": ("grid", "regime", "noise", "rep", "fold", "m", "obs", "view"), "der_net": ("task", "rep", "fold", "m"), "der_tab": ("task", "rep", "fold", "m"),
    "dga_net": ("ds",), "dga_tab": ("ds",), "dga_audit": ("ds",),
}


def kinds() -> dict[str, Callable[[dict], dict]]:
    from .domains import derfault, dga, power, synthetic, tep

    return {
        "theory": synthetic.job_theory, "partial": synthetic.job_partial, "synth": synthetic.job_synth, "replication": synthetic.job_replication,
        "tep_net": tep.job_net, "tep_tab": tep.job_tab, "tep_audit": tep.job_audit, "tep_bench": tep.job_bench,
        "power_net": power.job_net, "power_tab": power.job_tab, "power_audit": power.job_audit,
        "der_net": derfault.job_net, "der_tab": derfault.job_tab,
        "dga_net": dga.job_net, "dga_tab": dga.job_tab, "dga_audit": dga.job_audit,
    }


_KINDS: dict = {}
_CACHE: dict = {}


def cache() -> Cache:
    if "c" not in _CACHE:
        _CACHE["c"] = Cache(paths().cache)
    return _CACHE["c"]


def run_job(job: dict) -> dict:
    k = key_of(job)
    hit = cache().get(k)
    if hit is not None:
        return hit
    if not _KINDS:
        _KINDS.update(kinds())
    from .train import device

    t0 = time.time()
    try:
        res = _KINDS[job["kind"]](job)
    except Exception as e:
        return dict(job, _error=repr(e)[:400], _trace=traceback.format_exc()[-2000:])
    res = dict(job, **res, seconds=round(time.time() - t0, 2), device=device(), host=platform.node())
    cache().put(k, res)
    return res


def run_batch(batch: list[dict]) -> list[dict]:
    return [run_job(j) for j in batch]


def worker_init(queue, env: dict) -> None:
    os.environ.update(env)
    import torch

    torch.set_num_threads(int(env.get("DGB_THREADS_PER_WORKER", "1")))
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    from .train import set_device

    try:
        dev = queue.get(timeout=10)
    except Exception:
        dev = "cpu"
    set_device(dev)


class Pool:
    def __init__(self, workers: int | None = None):
        hw = hardware()
        self.workers = workers or hw.workers
        self.devices = hw.devices
        self.ex: ProcessPoolExecutor | None = None

    def env(self) -> dict:
        keys = [k for k in os.environ if k.startswith(("DGB_", "HF_", "PYTHONPATH", "OMP_", "MKL_"))]
        env = {k: os.environ[k] for k in keys}
        env.setdefault("DGB_AMP", hardware().amp_dtype or "none")
        env["OMP_NUM_THREADS"] = env.get("DGB_THREADS_PER_WORKER", "1")
        return env

    def executor(self) -> ProcessPoolExecutor | None:
        if self.workers <= 1:
            return None
        if self.ex is None:
            ctx = mp.get_context("spawn")
            q = ctx.Manager().Queue()
            for i in range(self.workers):
                q.put(self.devices[i % len(self.devices)])
            self.ex = ProcessPoolExecutor(self.workers, mp_context=ctx, initializer=worker_init, initargs=(q, self.env()))
        return self.ex

    def close(self) -> None:
        if self.ex is not None:
            self.ex.shutdown(cancel_futures=True)
            self.ex = None


_POOL: dict = {}


def pool() -> Pool:
    if "p" not in _POOL:
        _POOL["p"] = Pool()
    return _POOL["p"]


def shard_of(job: dict, n: int) -> int:
    return zlib.crc32(key_of(job).encode()) % n


def shard_spec() -> tuple[int, int]:
    raw = os.environ.get("DGB_SHARD", "0/1")
    i, n = raw.split("/")
    return int(i), int(n)


def deadline_ts() -> float:
    budget = os.environ.get("DGB_TIME_BUDGET_H")
    start = float(os.environ.setdefault("DGB_START_TS", str(time.time())))
    return start + float(budget) * 3600 if budget else float("inf")


def budget_left() -> bool:
    return time.time() < deadline_ts()


def _log_errors(errors: list[dict]) -> None:
    with open(paths().logs / "errors.jsonl", "a", encoding="utf-8") as f:
        for e in errors:
            f.write(json.dumps({k: v for k, v in e.items() if not isinstance(v, np.ndarray)}, default=str) + "\n")


def execute(jobs: Iterable[dict], label: str, sharded: bool = True, log=print) -> dict:
    jobs = list({key_of(j): j for j in jobs}.values())
    i, n = shard_spec()
    if sharded and n > 1:
        jobs = [j for j in jobs if shard_of(j, n) == i]
    c = cache()
    todo = [j for j in jobs if not c.has(key_of(j))]
    log(f"[{label}] {len(jobs)} jobs, {len(todo)} to compute")
    if not todo:
        return {"total": len(jobs), "done": 0, "errors": 0}
    if not budget_left():
        log("   time budget reached: stage not started")
        return {"total": len(jobs), "done": 0, "errors": 0}
    groups = collections.defaultdict(list)
    for j in todo:
        groups[(j["kind"],) + tuple(j.get(k) for k in GROUP_KEYS.get(j["kind"], ()))].append(j)
    size = int(os.environ.get("DGB_BATCH", "8"))
    batches = [g[s : s + size] for g in groups.values() for s in range(0, len(g), size)]
    t0, done, errors = time.time(), 0, []
    step = max(1, len(todo) // 20)
    last = [0]

    def report(res: list[dict]) -> None:
        nonlocal done
        done += len(res)
        errors.extend(r for r in res if "_error" in r)
        if done - last[0] >= step or done == len(todo):
            last[0] = done
            el = time.time() - t0
            log(f"   {label}: {done}/{len(todo)} | {el / 60:.1f} min | eta {el / max(done, 1) * (len(todo) - done) / 60:.0f} min | errors {len(errors)}")

    deadline = deadline_ts()
    ex = pool().executor()
    if ex is None:
        from .train import set_device

        set_device(pool().devices[0])
        os.environ.setdefault("DGB_AMP", hardware().amp_dtype or "none")
        for b in batches:
            if time.time() > deadline:
                log("   time budget reached: stopping this stage")
                break
            report(run_batch(b))
    else:
        futs = [ex.submit(run_batch, b) for b in batches]
        stopped, broken = False, False
        for f in as_completed(futs):
            if not stopped and time.time() > deadline:
                stopped = True
                log("   time budget reached: cancelling pending batches")
                for g in futs:
                    g.cancel()
            if f.cancelled():
                continue
            try:
                report(f.result())
            except BrokenProcessPool as e:
                broken = True
                errors.append({"_error": repr(e)[:400], "kind": "pool"})
            except Exception as e:
                errors.append({"_error": repr(e)[:400], "kind": "pool"})
        if broken:
            log("   a worker process died (out of memory?): the pool is restarted for the next stage; rerun to compute the missing jobs")
            pool().close()
    if errors:
        _log_errors(errors)
        log(f"   {len(errors)} errors (logged, not cached): {errors[0].get('_error')}")
        log(errors[0].get("_trace", "")[-600:])
    return {"total": len(jobs), "done": done, "errors": len(errors)}


def tuned(base: dict) -> int | None:
    n = config.active()["train"]["n_cfg"]
    vals = []
    for i in range(n):
        r = cache().get(key_of(dict(base, cfg=i)))
        if r is None or "val_loss" not in r:
            return None
        vals.append(r["val_loss"] if np.isfinite(r["val_loss"]) else np.inf)
    return int(np.argmin(vals))


PLAN_TUNING: list[int] = []


def tune_and_select(bases: list[dict], label: str, log=print) -> dict[str, int]:
    n = config.active()["train"]["n_cfg"]
    if os.environ.get("DGB_PLAN_ONLY") == "1":
        PLAN_TUNING.append(len(bases) * n)
        return {json.dumps(b, sort_keys=True): tuned(b) or 0 for b in bases}
    replicate = os.environ.get("DGB_TUNING", "replicate") == "replicate"
    execute([dict(b, cfg=i) for b in bases for i in range(n)], label + " / tuning", sharded=not replicate, log=log)
    out, missing = {}, 0
    for b in bases:
        c = tuned(b)
        if c is None:
            missing += 1
            c = 0
        out[json.dumps(b, sort_keys=True)] = c
    if missing:
        log(f"   warning: {missing} tuning conditions incomplete on this machine; default configuration used for them")
    return out


def select(best: dict[str, int], base: dict) -> int:
    return best[json.dumps(base, sort_keys=True)]
