from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

from . import config
from .env import describe, detect_platform, ensure_packages, paths, reset_paths

ALL = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"]
PRIVATE_ASSETS = {"dataApp_all_Df.xlsx"}


def logger() -> logging.Logger:
    log = logging.getLogger("dgbench")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(sh)
        fh = logging.FileHandler(paths().logs / f"run_{os.environ.get('DGB_SHARD', '0/1').replace('/', 'of')}.log")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def setup(profile: str = "standard", overrides: dict | None = None, shard: str | None = None, workers: int | None = None, install: bool = True) -> dict:
    from . import runner

    prof = config.load(profile, overrides)
    if os.environ.get("DGB_PROFILE_JSON") and os.environ.get("DGB_PROFILE_JSON") != json.dumps(prof):
        reset_paths()
        if "p" in runner._POOL:
            runner._POOL.pop("p").close()
        runner._CACHE.clear()
        log = logging.getLogger("dgbench")
        for h in list(log.handlers):
            log.removeHandler(h)
            h.close()
    config.export_env(prof)
    if shard:
        os.environ["DGB_SHARD"] = shard
    if workers:
        os.environ["DGB_WORKERS"] = str(workers)
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([pkg_parent] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    if pkg_parent not in sys.path:
        sys.path.insert(0, pkg_parent)
    if install:
        ensure_packages(optional=os.environ.get("DGB_TABPFN") == "1")
    if detect_platform() == "kaggle":
        os.environ.setdefault("DGB_TIME_BUDGET_H", "11")
    paths()
    info = describe()
    (paths().out / "environment.json").write_text(json.dumps(dict(info, profile=profile, shard=os.environ.get("DGB_SHARD", "0/1")), indent=1), encoding="utf-8")
    return info


def auto_import(log=print) -> int:
    from .runner import cache

    roots = [Path(p) for p in os.environ.get("DGB_IMPORT", "").split(os.pathsep) if p]
    own = sorted(paths().out.glob("dgbench_results_*.zip"))
    if own and not any(paths().cache.glob("*/*.json")):
        for z in own:
            log(f"restored {cache().merge(z)} results from {z.name}")
    if detect_platform() == "kaggle":
        roots.append(Path("/kaggle/input"))
    n = 0
    for root in roots:
        if not root.exists():
            continue
        for z in sorted(root.rglob("dgbench_results_*.zip")):
            k = cache().merge(z)
            n += k
            log(f"imported {k} results from {z}")
        for art in root.rglob("artifacts"):
            if art.is_dir() and art.resolve() != paths().artifacts.resolve():
                shutil.copytree(art, paths().artifacts, dirs_exist_ok=True)
                log(f"imported datasets from {art}")
    return n


def export(tag: str | None = None) -> Path:
    from .runner import cache

    tag = tag or f"{config.active()['name']}_shard{os.environ.get('DGB_SHARD', '0/1').replace('/', 'of')}_{time.strftime('%Y%m%d_%H%M')}"
    prefix = f"dgbench_results_{config.active()['name']}_shard{os.environ.get('DGB_SHARD', '0/1').replace('/', 'of')}_"
    old = sorted(paths().out.glob(prefix + "*.zip"))
    dest = paths().out / f"dgbench_results_{tag}.zip"
    tmp = paths().out / "_jobs.zip"
    n = cache().export(tmp)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        with zipfile.ZipFile(tmp) as src:
            z.writestr("jobs.jsonl", src.read("jobs.jsonl"))
        for p in paths().results.rglob("*"):
            if p.is_file():
                z.write(p, f"results/{p.relative_to(paths().results)}")
        for p in [paths().out / "environment.json", *paths().logs.glob("*")]:
            if p.is_file():
                z.write(p, f"logs/{p.name}")
    tmp.unlink()
    for p in old:
        if p != dest:
            p.unlink(missing_ok=True)
    logger().info(f"exported {n} results to {dest}")
    return dest


def pack_cache() -> None:
    from .runner import _CACHE

    export()
    shutil.rmtree(paths().cache, ignore_errors=True)
    _CACHE.clear()


def release(dest: Path | None = None) -> Path:
    root = Path(__file__).resolve().parent
    dest = dest or paths().out / "dgbench_anonymous_code.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in root.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.name not in PRIVATE_ASSETS:
                z.write(p, f"dgbench/{p.relative_to(root)}")
        z.writestr("README.md", "Code for the adjacency-intervention study. Run: python -m dgbench run --profile smoke\n"
                   "The in-house dissolved gas analysis table is not distributed; experiments on it are skipped when the file is absent.\n")
    return dest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dgbench")
    ap.add_argument("command", choices=["info", "plan", "prepare", "tune", "run", "verify", "analyze", "export", "merge", "release", "launchers", "check-numbers"])
    ap.add_argument("--profile", default=os.environ.get("DGB_PROFILE", "standard"))
    ap.add_argument("--experiments", nargs="*", default=ALL)
    ap.add_argument("--shard", default=os.environ.get("DGB_SHARD"))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--overrides", default=os.environ.get("DGB_OVERRIDES", "{}"))
    ap.add_argument("--path", nargs="*", default=[])
    a = ap.parse_args(argv)
    info = setup(a.profile, json.loads(a.overrides), a.shard, a.workers, install=a.command not in ("info", "launchers", "check-numbers"))
    log = logger().info
    from . import analysis, experiments, launchers
    from .runner import cache, pool

    try:
        if a.command == "info":
            print(json.dumps(info, indent=1))
        elif a.command == "plan":
            print(json.dumps(experiments.plan(a.experiments), indent=1))
        elif a.command == "prepare":
            needs = {n for e in a.experiments for n in experiments.EXPERIMENTS[e].prepare}
            print(json.dumps(experiments.prepare(needs, log), indent=1, default=str))
        elif a.command == "tune":
            auto_import(log)
            experiments.run(a.experiments, log, tune_only=True)
            export()
        elif a.command == "run":
            auto_import(log)
            experiments.run(a.experiments, log)
            export()
        elif a.command == "verify":
            auto_import(log)
            experiments.verify(a.experiments, log)
            export()
        elif a.command == "analyze":
            nums = analysis.run_all(experiments.plan(a.experiments), log)
            log(f"analysis done: {len(nums)} key numbers -> {paths().results}")
        elif a.command == "export":
            print(export())
        elif a.command == "merge":
            for p in a.path:
                log(f"merged {cache().merge(Path(p))} results from {p}")
        elif a.command == "release":
            print(release())
        elif a.command == "launchers":
            for p in launchers.write(paths().out / "launchers", a.profile, " ".join(a.experiments)):
                print(p)
        elif a.command == "check-numbers":
            for p in a.path:
                print(json.dumps(analysis.check_numbers(Path(p)), indent=1))
    finally:
        pool().close()
