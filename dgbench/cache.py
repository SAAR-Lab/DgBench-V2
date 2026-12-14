from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np


def key_of(job: dict) -> str:
    return "|".join(f"{k}={job[k]}" for k in sorted(job) if not k.startswith("_"))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


class Cache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        h = hashlib.sha1(key.encode()).hexdigest()
        return self.root / h[:2] / f"{h[2:18]}.json"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def get(self, key: str) -> dict | None:
        p = self.path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return None

    def put(self, key: str, value: dict) -> None:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(dict(value, _key=key), default=_default))
        os.replace(tmp, p)

    def __iter__(self) -> Iterator[dict]:
        for p in self.root.glob("*/*.json"):
            try:
                yield json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                continue

    def export(self, dest: Path) -> int:
        n = 0
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z, z.open("jobs.jsonl", "w") as f:
            for r in self:
                f.write((json.dumps(r, default=_default) + "\n").encode())
                n += 1
        return n

    def merge(self, src: Path) -> int:
        src = Path(src)
        files = [src] if src.is_file() else list(src.rglob("*.zip")) + list(src.rglob("jobs.jsonl"))
        n = 0
        for f in files:
            if f.suffix == ".zip":
                with zipfile.ZipFile(f) as z:
                    names = [x for x in z.namelist() if x.endswith("jobs.jsonl")]
                    lines = [ln for nm in names for ln in z.read(nm).decode().splitlines()]
            else:
                lines = f.read_text(encoding="utf-8").splitlines()
            for ln in lines:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                k = r.get("_key")
                if k and not self.has(k):
                    self.put(k, r)
                    n += 1
        return n
