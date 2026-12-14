# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Release pipeline: continuous integration, PyPI publication through Trusted Publishing and Zenodo archiving on each GitHub release.
- `CITATION.cff`, `CHANGELOG.md` and release guide in the README.

### Fixed

- DER-Fault download: partial files are no longer taken as complete; each file is checked against its Zenodo size.

### Changed

- The in-house DGA table is excluded from PyPI distributions, as from the anonymous code bundle.

## [2.0.0] - 2026-12-14

### Added

- uv project (`pyproject.toml`, `uv.lock`), `dgbench` command-line entry point, pytest suite.
- `tools/build_notebook.py` to embed the package into the notebook; the test suite checks that both are in sync.
- One-click launch of the notebook on Colab and Kaggle, MIT license.

### Fixed

- Jobs crashed on Windows (host name lookup).
- TEP simulator and Braatz benchmark failures now skip the affected experiments instead of stopping the session.
- Output folder kept from a previous profile in the same kernel.
- Stages started after the time budget was exhausted; a dead worker broke the pool for the rest of the session.
- E8 learning curves used an untuned configuration on conditions shared with E7 and E10, contaminating their contrasts.
- Verification sampled single jobs, leaving almost no paired contrasts; it now samples whole settings.
- Power grid: hop-distance metric compared the wrong lines; the simulation exhausted memory with one process per core.
- Analysis: TEP comparison with the best tabular model was never computed; robustness conditions mixed into learning curves and the domain map; partial-graph tables mixed graph sizes; the audit used one random-graph family.
- Launch scripts written with Windows line endings; text files now written as UTF-8.

[Unreleased]: https://github.com/SAAR-Lab/DgBench-V2/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/SAAR-Lab/DgBench-V2/releases/tag/v2.0.0
