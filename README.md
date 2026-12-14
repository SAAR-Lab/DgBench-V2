# dgbench

Adjacency-intervention benchmark: when does a domain graph help a graph neural network?
Experiments E1 to E10 of the ICML 2027 plan (synthetic theory, TEP, power grid, DER-Fault, DGA).

## Layout

```
dgbench/                 package (code + assets: TEP simulator and process graph, DGA tables)
notebooks/               ICML2027_DomainGraph_Weeks1-5.ipynb (self-contained: embeds dgbench/ as PAYLOAD)
tools/build_notebook.py  re-embeds dgbench/ into the notebook after any code change
tests/                   pytest suite
```

## Setup (uv)

```
uv sync --all-extras           # .venv with torch, pandapower, tabicl, tabpfn, jupyter, pytest
uv run pytest                  # tests (including: notebook payload up to date)
uv run dgbench info            # platform, devices, folders
uv run dgbench run --profile smoke
uv run dgbench analyze --profile smoke
```

Notebook locally: select the `.venv` kernel. On the local platform the notebook uses the installed
package; on Kaggle, Colab and Modal it unpacks the embedded copy.

After editing anything under `dgbench/`:

```
uv run python tools/build_notebook.py
```

## CLI

`dgbench {info,plan,prepare,tune,run,verify,analyze,export,merge,release,launchers,check-numbers}`
with `--profile {smoke,standard,full}`, `--experiments E1 ... E10`, `--shard i/n`, `--workers N`,
`--overrides '{"tep": {"nrun": 20}}'`, `--path ...` (merge, check-numbers).

Environment variables: `DGB_OUT_DIR`, `DGB_DATA_DIR`, `DGB_WORKERS`, `DGB_SHARD`, `DGB_TUNING`,
`DGB_TIME_BUDGET_H`, `DGB_IMPORT`, `DGB_DISABLE_TABICL`, `DGB_TABPFN`, `DGB_DERFAULT_DIR`.

## Platform notes

- TEP simulation (E5, E6, TEP part of E9) needs Linux (bundled static binary) or `gfortran`.
  On Windows these parts are skipped; simulate on Kaggle/Colab/Narval and pass the results archive
  or its `artifacts/` folder through `IMPORT` / `DGB_IMPORT`.
- The Braatz benchmark is fetched with `git` or, without git, as a GitHub zip archive.
- DER-Fault is downloaded from Zenodo; offline it is skipped.
- The in-house DGA table (`dataApp_all_Df.xlsx`) is excluded from the anonymous bundle (`dgbench release`).
