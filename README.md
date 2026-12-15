# Bath-Robust Non-Markovian Quantum Control via Surrogate Channel Embeddings

**Public Reproducibility Code, Benchmark Data, and Publication Figure Artifact (`v1.0.0`)**

Reproducibility code, benchmark data, and vector figures for bath-robust non-Markovian quantum control via CPTP surrogate channel embeddings.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

All original PyTorch CPTP-ME / GRU training scripts (`experiments/`, `reproducibility/`) and archived depth-6 HEOM verification outputs remain intact for full provenance. For fast (< 12 s) CPU-only verification without installing PyTorch, run the `scikit-learn` + QR-Stiefel Kraus CPTP companion pipeline directly on the archived depth-6 HEOM trajectories (`reproducibility/frozen_x_gate/data.npz`):

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

This verifies `0.0%` CPTP/positivity/fidelity-`[0,1]` violations under live L-BFGS-B pulse optimization (versus unconstrained `MLPRegressor` and `Ridge` Bloch predictors), audits all archived `K=12` multi-target, wall-clock amortization (`4.94x`), and two-qubit CSV tables, and saves summary plots to `outputs_cpu/cptp_sklearn_repro.{pdf,png}`.

## Repository Structure

- `experiments/` — Executable simulation, statistical analysis, and verification scripts along with exact CSV/JSON result tables.
- `reproducibility/` — Archived baseline verification scripts and preserved benchmark data records (when applicable).
- `figures_studio/` — Standalone LaTeX/TikZ (`.tikz.tex`) and Python/Matplotlib (`script.py`, `q1_figure_kit.py`) figure generators with traceable `plot_data.csv`, `provenance.json`, PDF, SVG, and 600 DPI PNG outputs.
- `requirements.txt` — Python dependencies required to execute reproducibility and plotting scripts.
- `SHA256SUMS.txt` — Cryptographic integrity manifest for all archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, benchmark data, and figure-generation pipelines required to reproduce the published manuscript results.
