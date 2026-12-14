from __future__ import annotations

from pathlib import Path

NARVAL_SETUP = """#!/bin/bash
set -euo pipefail
module load StdEnv/2023 python/3.11 gcc arrow
export DGB_HOME=${DGB_HOME:-$SCRATCH/dgbench_env}
mkdir -p "$DGB_HOME/wheels" "$SCRATCH/dgbench" "$SCRATCH/hf"
virtualenv --no-download "$DGB_HOME/venv"
source "$DGB_HOME/venv/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch numpy scipy pandas scikit-learn matplotlib openpyxl huggingface_hub einops psutil tqdm tokenizers
pip download -d "$DGB_HOME/wheels" pandapower tabicl
pip install --no-index --find-links "$DGB_HOME/wheels" pandapower tabicl
export HF_HOME=$SCRATCH/hf
python - <<'EOF'
from huggingface_hub import hf_hub_download
hf_hub_download("jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt")
EOF
cd "$SCRATCH" && git clone -q --depth 1 https://github.com/camaramm/tennessee-eastman-profBraatz.git dgbench_braatz || true
echo "setup done; copy the dgbench package to $SCRATCH/dgbench_code and run: python -m dgbench prepare --profile standard"
"""

NARVAL_ARRAY = """#!/bin/bash
#SBATCH --job-name=dgbench
#SBATCH --account={account}
#SBATCH --time={hours}:00:00
#SBATCH --gpus-per-node=a100:{gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}G
#SBATCH --array=0-{last}
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
module load StdEnv/2023 python/3.11 gcc arrow
source ${{DGB_HOME:-$SCRATCH/dgbench_env}}/venv/bin/activate
export PYTHONPATH=$SCRATCH/dgbench_code:${{PYTHONPATH:-}}
export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 DGB_OFFLINE=1 DGB_PLATFORM=narval
export DGB_OUT_DIR=$SCRATCH/dgbench/{profile} DGB_DATA_DIR=$SCRATCH/dgbench_data
export DGB_SHARD=$SLURM_ARRAY_TASK_ID/{shards} DGB_TUNING={tuning} DGB_SLOTS_PER_GPU=4
python -m dgbench run --profile {profile} --experiments {experiments}
"""

NARVAL_README = """Narval (Calcul Quebec) workflow

1. On a login node (internet available): bash setup_narval.sh
2. Copy the dgbench package to $SCRATCH/dgbench_code (the folder that contains dgbench/).
3. Still on the login node, generate the simulated datasets once (CPU, a few minutes):
       export DGB_DATA_DIR=$SCRATCH/dgbench_data DGB_OUT_DIR=$SCRATCH/dgbench/standard
       python -m dgbench prepare --profile standard --experiments E5 E7 E10
   Copy $SCRATCH/dgbench_braatz to $SCRATCH/dgbench_data/tep/braatz.
4. Tuning first, then the main runs, as two dependent arrays sharing $SCRATCH:
       jid=$(sbatch --parsable run_tune.sbatch)
       sbatch --dependency=afterok:$jid run_array.sbatch
5. Analysis on a login or interactive node: python -m dgbench analyze --profile standard
Compute nodes have no internet: HF_HUB_OFFLINE=1 uses the TabICL checkpoint cached in step 1.
"""

MODAL_APP = '''import os
import subprocess

import modal

PROFILE = os.environ.get("DGB_PROFILE", "{profile}")
SHARDS = int(os.environ.get("DGB_SHARDS", "{shards}"))
EXPERIMENTS = os.environ.get("DGB_EXPERIMENTS", "{experiments}").split()
GPU = os.environ.get("DGB_MODAL_GPU", "A10G")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("gfortran", "git")
    .pip_install("torch", "numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "openpyxl", "pandapower", "tabicl")
    .add_local_dir("dgbench", remote_path="/root/code/dgbench")
)
volume = modal.Volume.from_name("dgbench", create_if_missing=True)
app = modal.App("dgbench", image=image)
ENV = {{"PYTHONPATH": "/root/code", "DGB_PLATFORM": "modal", "DGB_OUT_DIR": f"/vol/dgbench/{{PROFILE}}", "DGB_DATA_DIR": "/tmp/dgbench",
       "HF_HOME": "/vol/hf"}}


@app.function(gpu=GPU, volumes={{"/vol": volume}}, timeout=24 * 3600, cpu=8, memory=32768)
def shard(i: int, stage: str) -> str:
    env = dict(os.environ, **ENV, DGB_SHARD=f"{{i}}/{{SHARDS}}", DGB_TUNING="shard")
    cmd = ["python", "-m", "dgbench", stage, "--profile", PROFILE, "--experiments", *EXPERIMENTS]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    volume.commit()
    return out.stdout[-3000:] + out.stderr[-2000:]


@app.function(volumes={{"/vol": volume}}, timeout=6 * 3600, cpu=16, memory=32768)
def prepare() -> str:
    env = dict(os.environ, **ENV)
    out = subprocess.run(["python", "-m", "dgbench", "prepare", "--profile", PROFILE, "--experiments", *EXPERIMENTS], env=env, capture_output=True, text=True)
    volume.commit()
    return out.stdout[-3000:] + out.stderr[-2000:]


@app.function(volumes={{"/vol": volume}}, timeout=2 * 3600, cpu=8, memory=32768)
def analyze() -> str:
    env = dict(os.environ, **ENV)
    out = subprocess.run(["python", "-m", "dgbench", "analyze", "--profile", PROFILE], env=env, capture_output=True, text=True)
    volume.commit()
    return out.stdout[-3000:] + out.stderr[-2000:]


@app.local_entrypoint()
def main(stage: str = "all"):
    if stage in ("all", "prepare"):
        print(prepare.remote())
    if stage in ("all", "tune", "run"):
        for log in shard.map(range(SHARDS), kwargs={{"stage": "tune"}}):
            print(log)
    if stage in ("all", "run"):
        for log in shard.map(range(SHARDS), kwargs={{"stage": "run"}}):
            print(log)
    if stage in ("all", "analyze"):
        print(analyze.remote())
'''


def write(dest: Path, profile: str = "standard", experiments: str = "E1 E2 E3 E4 E5 E6 E7 E8 E9 E10", shards: int = 8, account: str = "def-yourpi",
          hours: int = 24, gpus: int = 4) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    files = {
        "narval/setup_narval.sh": NARVAL_SETUP,
        "narval/run_tune.sbatch": NARVAL_ARRAY.format(account=account, hours=hours, gpus=gpus, cpus=12 * gpus, mem=60 * gpus, last=shards - 1, profile=profile,
                                                      shards=shards, tuning="shard", experiments=experiments).replace("dgbench run", "dgbench tune"),
        "narval/run_array.sbatch": NARVAL_ARRAY.format(account=account, hours=hours, gpus=gpus, cpus=12 * gpus, mem=60 * gpus, last=shards - 1, profile=profile,
                                                       shards=shards, tuning="shard", experiments=experiments),
        "narval/README.txt": NARVAL_README,
        "modal/modal_app.py": MODAL_APP.format(profile=profile, shards=shards, experiments=experiments),
    }
    out = []
    for rel, txt in files.items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8", newline="\n")
        if p.suffix in (".sh", ".sbatch"):
            p.chmod(0o755)
        out.append(p)
    return out
