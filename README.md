# GeoCellFM

Geometry-aware conditional flow matching for unpaired single-cell perturbation prediction.

This repository is a code-only open-source release of the `GeoCellFM` work built on top of the official [`CellOT`](https://github.com/bunnech/cellot) codebase. It keeps the original `CellOT` implementation and adds a conditional flow-matching pipeline with:

- chart-aware conditional bases
- soft tangent-space dynamics
- multi-scale gated vector fields
- OT vs random coupling ablations
- grouped OOD evaluation and trajectory visualization utilities

<p align='center'><img src='assets/overview.png' alt='Overview.' width='100%'> </p>

## Scope

This repository intentionally publishes code only.

- Included: model code, configs, training scripts, evaluation scripts, plotting utilities
- Excluded: datasets, checkpoints, generated results, local run logs

## Installation

```bash
conda create --name geocellfm python=3.9.5
conda activate geocellfm
pip install --upgrade pip
pip install -r requirements.txt
python setup.py develop
```

## Main Components

- Original `CellOT` optimal transport baseline
- Minimal `CFM` pipeline described in [README_minimal_cfm.md](README_minimal_cfm.md)
- Norman and sci-Plex training scripts in `scripts/`
- Evaluation aggregation in `scripts/evaluate_results.py`
- Trajectory and biology-facing visualization scripts in `scripts/plot_trajectory_pca.py` and `scripts/plot_biology_case_study.py`

## Quick Start

Train one GeoCellFM experiment:

```bash
python scripts/train_experiment.py \
  --config configs/minimal/norman_v5.yaml \
  --outdir results/minimal/norman/v5 \
  --config.data.path /absolute/path/to/log1p-hvg-top1k.h5ad
```

Aggregate evaluation results:

```bash
python scripts/evaluate_results.py \
  --run_dir results/minimal/norman/v0 \
  --run_dir results/minimal/norman/v5 \
  --split ood \
  --results_dir results/tables \
  --table_prefix norman_ood_results
```

## Base Project Attribution

This repository contains code derived from the original `CellOT` project:

- Paper: [Learning Single-Cell Perturbation Responses using Neural Optimal Transport](https://www.nature.com/articles/s41592-023-01969-x)
- Original repository: https://github.com/bunnech/cellot

Please cite the original `CellOT` paper when using the OT baseline or derived components from that codebase.

## License

This repository is released under the BSD 3-Clause License. See [LICENSE](LICENSE).
