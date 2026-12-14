<div align="center">

# DgBench

**When does a domain graph help a graph neural network?**

An adjacency-intervention benchmark with sample-complexity theory and three fault-diagnosis studies:
Tennessee Eastman process, electrical power grids and dissolved gas analysis.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SAAR-Lab/DgBench-V2/blob/main/notebooks/ICML2027_DomainGraph_Weeks1-5.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/SAAR-Lab/DgBench-V2/blob/main/notebooks/ICML2027_DomainGraph_Weeks1-5.ipynb)
[![Open in Modal](https://img.shields.io/badge/Open%20in-Modal-7FEE64)](https://modal.com/notebooks)

![Python](https://img.shields.io/badge/python-3.10%20to%203.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![uv](https://img.shields.io/badge/env-uv-DE5FE9)
![License](https://img.shields.io/badge/license-MIT-green)
![Platforms](https://img.shields.io/badge/runs%20on-Kaggle%20%7C%20Colab%20%7C%20Modal%20%7C%20Slurm-20BEFF)

</div>

---

## Table of contents

1. [Overview](#overview)
2. [Claims and experiments](#claims-and-experiments)
3. [Launch in one click](#launch-in-one-click)
4. [Installation](#installation)
5. [Quick start](#quick-start)
6. [Running at scale](#running-at-scale)
7. [Configuration](#configuration)
8. [Development](#development)
9. [Releasing](#releasing)
10. [Citation](#citation)
11. [Data sources and licenses](#data-sources-and-licenses)
12. [License](#license)

---

## Overview

Graph neural networks for fault diagnosis are often given a *domain graph*: a process flowsheet, a grid
topology, a chemical relation between gases. DgBench asks whether that graph is what drives accuracy.
It intervenes on the adjacency matrix while keeping everything else fixed (architecture, tuning budget,
data split) and compares the domain graph against controlled alternatives:

| Control | Definition |
|---|---|
| `complete` | every pair of nodes connected |
| `rand_deg` | random graph with the same degree sequence |
| `rand_cnt` | random graph with the same number of edges |
| `corr` | top correlated pairs, same number of edges |
| `none` | no edges |
| learned | graph learned end to end (MTGNN style), plus a FT-Transformer and an MLP |

The theory predicts that the gain of a correct graph over the complete graph scales as
(C &minus; 1) &middot; (removed pairs) / (2n), so it shrinks as the sample size n grows, and that an edge is
worth including when its interaction strength exceeds (C &minus; 1) / n. The benchmark measures both
predictions on synthetic data and on the three real domains.

## Claims and experiments

| Claim | Statement | Experiments |
|---|---|---|
| H1 | The domain-graph gain follows (C &minus; 1)(removed pairs)/(2n) and vanishes as n grows | E1, E8 |
| H2 | With small n, graph precision matters more than recall; the estimated inclusion rule acts as an AIC-type selection | E2 |
| H3 | A logistic interaction audit predicts, before any GNN training, whether a graph can help | E9 |
| H4 | DGA: no interaction signal, no gain. TEP: signal, gain limited to small samples. Power grid: measured under full and partial observability | E5, E7, E10 |
| H5 | At equal tuning budget, the best graph-free model matches or beats the best GNN except where H3 detects a signal | E4, E5, E7, E10 |
| H6 | Learned graphs and attention maps do not recover the domain graph | E3, E6 |

| ID | Experiment | Main content |
|---|---|---|
| E1 | Excess-risk rate and phase diagram | Exact multinomial logit fits (L-BFGS, float64) over chain, tree, Erdos-Renyi and block graphs; GNN phase diagram |
| E2 | Partial graphs | Precision by recall grid, oracle and estimated edge-inclusion rules |
| E3 | Replication of graph-based tabular deep learning | Multivariate normal and structural causal model generators, edge-recovery AUC |
| E4 | Architecture zoo | 7 GNN variants, learned graph, FT-Transformer and MLP under equal-budget tuning |
| E5 | Tennessee Eastman | 200 simulated runs per class with random fault onset, dose-response rewiring, subgraphs, windows, depth, Braatz benchmark |
| E6 | Edge recovery | Learned graphs and attention maps scored against the 147 process edges |
| E7 | Power grid | IEEE 33 and 118 buses, partial observability (masked and Kron-reduced views), high-impedance faults, noise, DER-Fault |
| E8 | Learning curves | Slope of the complete-minus-domain gap against 1/n on the real domains |
| E9 | Interaction audit | Logistic models with edge products: domain, correlation, complete, subgraphs and random graphs |
| E10 | Dissolved gas analysis | Four databases, original and near-duplicate-grouped folds, tabular baselines including TabICLv2 |
| V | Verification | Whole settings recomputed with new seeds; sign, significance and interval agreement |

Statistics: Nadeau-Bengio corrected t-test for cross-validation, Holm correction, TOST equivalence at
&plusmn;0.02, minimum detectable difference, smallest equivalence margin and DerSimonian-Laird
random-effects pooling across architectures.

## Launch in one click

| Platform | Link | What happens |
|---|---|---|
| Google Colab | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SAAR-Lab/DgBench-V2/blob/main/notebooks/ICML2027_DomainGraph_Weeks1-5.ipynb) | The notebook opens from GitHub with a GPU runtime requested. Choose **Runtime > Run all**. |
| Kaggle | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/SAAR-Lab/DgBench-V2/blob/main/notebooks/ICML2027_DomainGraph_Weeks1-5.ipynb) | The notebook is imported into a new Kaggle notebook. Check **Accelerator: GPU T4 x2** and **Internet: on**, then **Run all**. |
| Modal | [Modal Notebooks](https://modal.com/notebooks) | Create a notebook and upload `notebooks/ICML2027_DomainGraph_Weeks1-5.ipynb` (Modal has no import from a GitHub link), then **Run all**. For multi-GPU runs use the generated `modal_app.py` (see [Running at scale](#running-at-scale)). |

The notebook is self-contained: it embeds the `dgbench` package, installs missing dependencies, detects
the hardware and runs every experiment of the selected profile, then the analysis. Platforms never execute
a notebook automatically on opening; one **Run all** starts the complete pipeline. The default profile is
`standard`; set `PROFILE = "smoke"` in the Configuration cell for a short end-to-end check.
## Installation

DgBench is managed with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SAAR-Lab/DgBench-V2.git
cd DgBench-V2
uv sync --all-extras
```

This creates `.venv` with PyTorch, pandapower, TabICL, TabPFN (optional extra), Jupyter and pytest.
On Linux the default PyTorch wheel includes CUDA; on Windows and macOS it is the CPU build.

## Quick start

```bash
uv run dgbench info                      # platform, devices, folders
uv run dgbench plan --profile smoke      # jobs per experiment
uv run dgbench run --profile smoke       # all experiments, small grid
uv run dgbench analyze --profile smoke   # contrasts, figures, LaTeX tables
```

Or open `notebooks/ICML2027_DomainGraph_Weeks1-5.ipynb` with the `.venv` kernel and edit the single
**Configuration** cell. Locally the notebook imports the installed package; on Kaggle, Colab and Modal it
unpacks the copy of `dgbench/` embedded in the notebook, so the notebook alone is enough.

## Running at scale

| Platform | How |
|---|---|
| Kaggle (2 x T4) | Accelerator *GPU T4 x2*, Internet on, `PROFILE = "standard"`. Three processes per GPU in float16; the run stops cleanly after 11 hours and writes `dgbench_results_*.zip`. To resume, save the version and add its output as an input of the next run. |
| Colab | Outputs on Google Drive; resumes from the cache. |
| Modal | `dgbench launchers` writes `launchers/modal/modal_app.py`; `modal run modal_app.py` spreads shards over GPUs into the `dgbench` volume. |
| Slurm (Narval) | `dgbench launchers` writes `launchers/narval/`: setup on a login node, then two dependent job arrays (tuning, then main runs) on A100 in bfloat16. |

Several machines: set `SHARD = "i/n"` on machine *i* of *n*. Merge the archives with
`IMPORT = ["path/to/archives"]` (or `dgbench merge --path ...`) and run the analysis once.

Every job is cached as one JSON file keyed by its parameters, so any interruption is harmless: rerunning
computes only the missing jobs.

## Configuration

| Profile | Purpose | Approximate jobs |
|---|---|---|
| `smoke` | end-to-end check in minutes | a few thousand small jobs |
| `standard` | paper configuration | about 63 000 |
| `full` | extended seeds, architectures and sizes | about 98 000 |

Profiles are defined in `dgbench/config.py`; any value can be overridden:

```bash
uv run dgbench run --profile standard --overrides '{"tep": {"nrun": 50}}'
```

| Variable | Effect |
|---|---|
| `DGB_OUT_DIR`, `DGB_DATA_DIR` | output and data folders |
| `DGB_WORKERS`, `DGB_SLOTS_PER_GPU` | process count (default: GPU slots, or a memory-aware CPU count) |
| `DGB_SHARD`, `DGB_TUNING` | sharding (`i/n`) and tuning mode (`replicate` or `shard`) |
| `DGB_TIME_BUDGET_H` | stop cleanly after this many hours (11 on Kaggle) |
| `DGB_IMPORT` | archives or folders to merge at start-up |
| `DGB_DISABLE_TABICL`, `DGB_TABPFN` | tabular foundation models on or off |
| `DGB_DERFAULT_DIR`, `DGB_DERFAULT_TOPOLOGY` | local DER-Fault copy and topology file |

## Development

```bash
uv run pytest                              # test suite
uv run python tools/build_notebook.py      # re-embed dgbench/ into the notebook after a code change
```

The test suite fails if the package embedded in the notebook differs from `dgbench/`.

Platform notes:

* The TEP simulator is a static Linux binary, rebuilt from the bundled Fortran sources when `gfortran` is
  available. Without either (for example on Windows), the TEP experiments are skipped; simulate on Linux
  and import the archive or its `artifacts/` folder.
* The Braatz benchmark is fetched with `git`, or as a GitHub archive when `git` is absent.
* DER-Fault is downloaded from Zenodo; offline, it is skipped.

## Releasing

Versions follow [Semantic Versioning](https://semver.org/); the version lives in `pyproject.toml` and
`dgbench/__init__.py` (the test suite checks that both agree). Each published GitHub release builds the
package, publishes it to PyPI through Trusted Publishing and is archived by Zenodo with its own DOI.

```bash
uv run pytest
uv run python tools/build_notebook.py          # notebook payload in sync with dgbench/
uv version --bump minor                        # or patch, major; also set dgbench/__init__.py
# CHANGELOG.md: rename [Unreleased] to [X.Y.Z] - date; CITATION.cff: version and date-released
uv build --no-sources && uvx twine check --strict dist/*
git commit -am "Release vX.Y.Z" && git tag -a vX.Y.Z -m "vX.Y.Z" && git push --follow-tags
```

Then publish a GitHub release for the tag. One-time setup: a trusted publisher on PyPI (owner `SAAR-Lab`,
repository `DgBench-V2`, workflow `release.yml`, environment `pypi`), a `pypi` environment in the GitHub
repository settings, and the repository switched on in Zenodo (GitHub integration). Files published on PyPI
and Zenodo are permanent: a faulty release is fixed by a new version.

## Citation

Citation metadata are in [`CITATION.cff`](CITATION.cff); GitHub shows them under **Cite this repository**.
Zenodo assigns a DOI to every release: cite the version DOI in papers for exact reproducibility.
## Data sources and licenses

| Asset | Source | License |
|---|---|---|
| Tennessee Eastman simulator | Fortran sources in `dgbench/assets/tep` | see `dgbench/assets/tep/LICENSE` |
| Braatz TEP benchmark | `camaramm/tennessee-eastman-profBraatz` on GitHub | upstream terms |
| IEEE 33 and 118 bus systems | pandapower networks | pandapower terms |
| DER-Fault | Zenodo record 22904220 | upstream terms |
| DGA databases IEC TC10, DS589, DGA2000 | Rules2Priors | MIT, see `dgbench/assets/dga/LICENSE_Rules2Priors_MIT` |
| DGA in-house table | `dgbench/assets/dga/dataApp_all_Df.xlsx` | excluded from PyPI distributions and from the anonymous code bundle |

## License

The DgBench code is released under the [MIT License](LICENSE). Third-party assets listed above keep their own licenses.
