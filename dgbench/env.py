from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def detect_platform() -> str:
    env = os.environ
    if env.get("DGB_PLATFORM"):
        return env["DGB_PLATFORM"]
    if "KAGGLE_KERNEL_RUN_TYPE" in env or Path("/kaggle/working").is_dir():
        return "kaggle"
    if "COLAB_RELEASE_TAG" in env or Path("/content/sample_data").is_dir():
        return "colab"
    if any(k.startswith("MODAL_") for k in env):
        return "modal"
    if env.get("CC_CLUSTER") or "SLURM_JOB_ID" in env and Path("/cvmfs/soft.computecanada.ca").is_dir():
        return "narval"
    return "local"


def _colab_drive() -> Path | None:
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        return Path("/content/drive/MyDrive")
    except Exception:
        return None


def default_dirs(name: str) -> tuple[Path, Path]:
    env = os.environ
    if name == "kaggle":
        return Path("/kaggle/tmp/dgbench"), Path("/kaggle/working/dgbench")
    if name == "colab":
        drive = _colab_drive() if env.get("DGB_COLAB_DRIVE", "1") == "1" else None
        out = drive / "dgbench" if drive else Path("/content/working/dgbench")
        return Path("/content/tmp/dgbench"), out
    if name == "modal":
        return Path("/tmp/dgbench"), Path(env.get("DGB_MODAL_VOLUME", "/vol")) / "dgbench"
    if name == "narval":
        scratch = Path(env.get("SCRATCH", Path.home() / "scratch"))
        tmp = Path(env["SLURM_TMPDIR"]) / "dgbench" if env.get("SLURM_TMPDIR") else scratch / "dgbench_tmp"
        return tmp, scratch / "dgbench"
    return Path.cwd() / "tmp" / "dgbench", Path.cwd() / "working" / "dgbench"


@dataclass(frozen=True)
class Paths:
    data: Path
    out: Path

    @property
    def cache(self) -> Path:
        return self.out / "cache"

    @property
    def artifacts(self) -> Path:
        return self.out / "artifacts"

    @property
    def results(self) -> Path:
        return self.out / "results"

    @property
    def logs(self) -> Path:
        return self.out / "logs"

    def ensure(self) -> "Paths":
        for p in (self.data, self.out, self.cache, self.artifacts, self.results, self.logs):
            p.mkdir(parents=True, exist_ok=True)
        return self


@lru_cache(maxsize=1)
def paths() -> Paths:
    name = detect_platform()
    data, out = default_dirs(name)
    profile = os.environ.get("DGB_PROFILE")
    if "DGB_OUT_DIR" in os.environ:
        out = Path(os.environ["DGB_OUT_DIR"])
    elif profile:
        out = out / profile
    data = Path(os.environ.get("DGB_DATA_DIR", data))
    if "DGB_OUT_DIR" not in os.environ:
        os.environ["DGB_OUT_DIR_AUTO"] = "1"
    if "DGB_DATA_DIR" not in os.environ:
        os.environ["DGB_DATA_DIR_AUTO"] = "1"
    os.environ["DGB_DATA_DIR"], os.environ["DGB_OUT_DIR"] = str(data), str(out)
    return Paths(data, out).ensure()


def reset_paths() -> None:
    for name in ("DGB_OUT_DIR", "DGB_DATA_DIR"):
        if os.environ.pop(f"{name}_AUTO", None) == "1":
            os.environ.pop(name, None)
    paths.cache_clear()


@dataclass
class Hardware:
    platform: str
    devices: list[str]
    gpu_names: list[str]
    cpu_count: int
    amp_dtype: str | None
    slots_per_device: int
    online: bool
    extra: dict = field(default_factory=dict)

    @property
    def workers(self) -> int:
        override = os.environ.get("DGB_WORKERS")
        if override:
            return max(1, int(override))
        if self.devices[0] == "cpu":
            return process_budget(self.cpu_count)
        return self.slots_per_device * len(self.devices)


GB_PER_PROCESS = 1.5


def total_memory_gb() -> float:
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MemoryStatus()
            st.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, ValueError, OSError):
        return 8.0


def process_budget(cpus: int | None = None) -> int:
    cpus = cpus or os.cpu_count() or 1
    return max(1, min(cpus, int(total_memory_gb() // GB_PER_PROCESS)))


def _online(timeout: float = 3.0) -> bool:
    if os.environ.get("DGB_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1":
        return False
    import socket

    try:
        socket.create_connection(("pypi.org", 443), timeout=timeout).close()
        return True
    except OSError:
        return False


@lru_cache(maxsize=1)
def hardware() -> Hardware:
    import torch

    devices, names = [], []
    for i in range(torch.cuda.device_count()):
        try:
            torch.ones(4, device=f"cuda:{i}").sum().item()
            devices.append(f"cuda:{i}")
            names.append(torch.cuda.get_device_name(i))
        except Exception:
            continue
    amp = None
    slots = int(os.environ.get("DGB_SLOTS_PER_GPU", "0"))
    if devices:
        major = torch.cuda.get_device_capability(0)[0]
        amp = "bfloat16" if major >= 8 else "float16"
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        slots = slots or (4 if mem >= 30 else 3)
    else:
        devices = ["cpu"]
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return Hardware(detect_platform(), devices, names, cpus, amp, max(1, slots), _online())


def run(cmd: list[str] | str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


REQUIREMENTS = {
    "pandapower": "pandapower>=2.14",
    "openpyxl": "openpyxl",
    "sklearn": "scikit-learn>=1.3",
    "scipy": "scipy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "tabicl": "tabicl>=2.2",
}
OPTIONAL = {"tabpfn": "tabpfn>=2.5"}


def ensure_packages(optional: bool = False, quiet: bool = True) -> list[str]:
    import importlib.util

    wanted = dict(REQUIREMENTS, **(OPTIONAL if optional else {}))
    missing = [pip for mod, pip in wanted.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return []
    if importlib.util.find_spec("pip") is None and shutil.which("uv"):
        args = ["uv", "pip", "install", "--python", sys.executable] + (["-q"] if quiet else []) + missing
    else:
        args = [sys.executable, "-m", "pip", "install"] + (["-q"] if quiet else []) + missing
    if detect_platform() == "narval":
        args += ["--no-index", "--find-links", os.environ.get("DGB_WHEELHOUSE", str(Path.home() / "wheels"))]
    res = run(args)
    if res.returncode:
        print(res.stderr[-1500:])
    return missing


def ensure_gfortran() -> str | None:
    if shutil.which("gfortran"):
        return shutil.which("gfortran")
    if os.name == "nt":
        return None
    for cmd in ("apt-get -qq install -y gfortran", "sudo apt-get -qq install -y gfortran", "module load gcc"):
        run(cmd + " > /dev/null 2>&1")
        if shutil.which("gfortran"):
            return shutil.which("gfortran")
    return None


def describe() -> dict:
    import torch

    hw = hardware()
    p = paths()
    return {
        "platform": hw.platform,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "devices": hw.devices,
        "gpus": hw.gpu_names,
        "amp": hw.amp_dtype,
        "workers": hw.workers,
        "cpus": hw.cpu_count,
        "online": hw.online,
        "data_dir": str(p.data),
        "out_dir": str(p.out),
    }
