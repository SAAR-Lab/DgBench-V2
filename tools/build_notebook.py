from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "dgbench"
NOTEBOOK = ROOT / "notebooks" / "ICML2027_DomainGraph_Weeks1-5.ipynb"
PREFIX = "PAYLOAD = '"


def _content(p: Path) -> bytes:
    data = p.read_bytes()
    return data if b"\0" in data else data.replace(b"\r\n", b"\n")


def payload(package: Path = PACKAGE) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(package.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                info = zipfile.ZipInfo(f"dgbench/{p.relative_to(package).as_posix()}", date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (0o755 if p.name == "tesim_static" else 0o644) << 16
                z.writestr(info, _content(p))
    return base64.b64encode(buf.getvalue()).decode()


def embedded(nb: dict) -> tuple[int, str]:
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and src.startswith(PREFIX):
            return i, src.strip()[len(PREFIX) : -1]
    raise SystemExit("no PAYLOAD cell in the notebook")


def build(notebook: Path = NOTEBOOK, check: bool = False) -> bool:
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    i, old = embedded(nb)
    new = payload()
    if _files(old) == _files(new):
        return False
    if check:
        raise SystemExit(f"{notebook.name}: embedded package is out of date, run: uv run python tools/build_notebook.py")
    nb["cells"][i]["source"] = [f"{PREFIX}{new}'"]
    nb["cells"][i]["outputs"], nb["cells"][i]["execution_count"] = [], None
    notebook.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return True


def _files(b64: str) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        return {n: z.read(n) for n in z.namelist()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Embed the dgbench package into the notebook PAYLOAD cell.")
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--check", action="store_true", help="fail if the embedded package differs from dgbench/")
    a = ap.parse_args()
    changed = build(a.notebook, a.check)
    print(f"{a.notebook.name}: {'payload updated' if changed else 'payload already up to date'}")


if __name__ == "__main__":
    main()
