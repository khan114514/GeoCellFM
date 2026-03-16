# Minimal Flow-Matching Pipeline

This adds a minimal experimental pipeline for unpaired single-cell perturbation prediction on top of the existing `cellot` repository. It keeps the existing AnnData loading and split logic, and adds a new `cfm` model family with:

- `V0`: base conditional flow matching
- `V3`: `V0` + chart-aware conditional base
- `V4`: `V3` + soft tangent-space dynamics
- `V5`: `V4` + multi-scale gating
- OT ablation: `V5_random` vs `V5_ot`

## Expected data format

The pipeline expects a single `.h5ad` file per dataset. It reuses the existing `cellot/data/cell.py` loader and needs:

- expression matrix in `adata.X`
- perturbation/source metadata in `adata.obs`
- one source label value such as `control`

Default config assumptions:

- Norman: perturbation column is `perturbation`
- sci-Plex: drug column is `drug`, dose column is `dose`, cell line column is `cell_type`

If your file uses different column names, override them from the shell scripts via environment variables.

## Install

```bash
pip install -r requirements.txt
python setup.py develop
```

## Preprocess Norman

```bash
python scripts/preprocess_norman_minimal.py \
  --input /absolute/path/to/NormanWeissman2019_filtered.h5ad \
  --output datasets/scrna-norman/log1p-hvg-top1k.h5ad
```

## Train and evaluate Norman

```bash
NORMAN_DATA_PATH=/absolute/path/to/log1p-hvg-top1k.h5ad \
NORMAN_HOLDOUT=CEBPE_RUNX1T1 \
bash scripts/run_norman_minimal.sh
```

Outputs:

- run directories in `results/minimal/norman/`
- main table in `results/tables/norman_main_results.csv`
- OOD table in `results/tables/norman_ood_results.csv`
- ablations in `results/tables/norman_main_results_ablation.csv` and `results/tables/norman_ood_results_ablation.csv`
- PCA trajectory figure in `results/figures/norman_trajectory_pca.{png,pdf}`

## Train and evaluate sci-Plex

```bash
SCIPLEX_DATA_PATH=/absolute/path/to/sciplex.h5ad \
SCIPLEX_CELL_LINE=A549 \
SCIPLEX_HOLDOUT_DOSE=10000.0 \
bash scripts/run_sciplex_minimal.sh
```

Optional column overrides:

```bash
SCIPLEX_DRUG_KEY=drug
SCIPLEX_DOSE_KEY=dose_value
SCIPLEX_CELL_TYPE_KEY=cell_type
```

Outputs:

- run directories in `results/minimal/sciplex/`
- main table in `results/tables/sciplex_main_results.csv`
- OOD table in `results/tables/sciplex_ood_results.csv`

## Single-run commands

Train one experiment:

```bash
python scripts/train_experiment.py \
  --config configs/minimal/norman_v5.yaml \
  --outdir results/minimal/norman/v5 \
  --config.data.path /absolute/path/to/log1p-hvg-top1k.h5ad
```

Evaluate one or more runs:

```bash
python scripts/evaluate_results.py \
  --run_dir results/minimal/norman/v0 \
  --run_dir results/minimal/norman/v5 \
  --split ood \
  --results_dir results/tables \
  --table_prefix custom_norman_ood
```

Plot a shared-PCA trajectory figure:

```bash
python scripts/plot_trajectory_pca.py \
  --baseline_run results/minimal/norman/v0 \
  --full_run results/minimal/norman/v5 \
  --split ood \
  --group_name perturbation=CEBPE_RUNX1T1 \
  --output_prefix results/figures/norman_trajectory_pca
```

For the sci-Plex dose-extrapolation case study, the same script now produces a
3-panel qualitative figure with shared PCA coordinates, predicted endpoints, and
matched anchor trajectories:

```bash
python scripts/plot_trajectory_pca.py \
  --baseline_run results/minimal/sciplex/v0 \
  --full_run results/minimal/sciplex/v5 \
  --split ood \
  --group_name drug=2_methoxyestradiol__dose=10000 \
  --device cpu \
  --output_prefix results/figures/sciplex_case_study
```

## Notes

- The code fails immediately if the requested dataset path or split/group metadata are missing.
- Norman should be preprocessed with `normalize_total + log1p` before training. The preprocessing script above writes the expected `log1p-hvg-top1k.h5ad`.
- The existing CellOT, scGen, and CAE paths are left unchanged.
