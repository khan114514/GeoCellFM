#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="${NORMAN_DATA_PATH:-datasets/scrna-norman/log1p-hvg-top1k.h5ad}"
OUTROOT="${NORMAN_OUTROOT:-results/minimal/norman}"
HOLDOUT="${NORMAN_HOLDOUT:-CEBPE_RUNX1T1}"
TABLE_PREFIX_MAIN="${NORMAN_TABLE_PREFIX_MAIN:-norman_main_results}"
TABLE_PREFIX_OOD="${NORMAN_TABLE_PREFIX_OOD:-norman_ood_results}"
FIGURE_PREFIX="${NORMAN_FIGURE_PREFIX:-results/figures/norman_trajectory_pca}"
DEVICE_ARGS=()

if [[ -n "${DEVICE:-}" ]]; then
  DEVICE_ARGS=(--config.training.device "${DEVICE}")
fi

declare -A CONFIGS=(
  [v0]="configs/minimal/norman_v0.yaml"
  [v3]="configs/minimal/norman_v3.yaml"
  [v4]="configs/minimal/norman_v4.yaml"
  [v5]="configs/minimal/norman_v5.yaml"
  [v5_random]="configs/minimal/norman_v5_random.yaml"
  [v5_ot]="configs/minimal/norman_v5_ot.yaml"
)

RUN_ARGS=()
for variant in v0 v3 v4 v5 v5_random v5_ot; do
  run_dir="${OUTROOT}/${variant}"
  python scripts/train_experiment.py \
    --config "${CONFIGS[$variant]}" \
    --outdir "${run_dir}" \
    --config.data.path "${DATA_PATH}" \
    --config.datasplit.holdout.perturbation "['${HOLDOUT}']" \
    "${DEVICE_ARGS[@]}"
  RUN_ARGS+=(--run_dir "${run_dir}")
done

python scripts/evaluate_results.py \
  "${RUN_ARGS[@]}" \
  --split test \
  --results_dir results/tables \
  --table_prefix "${TABLE_PREFIX_MAIN}"

python scripts/evaluate_results.py \
  "${RUN_ARGS[@]}" \
  --split ood \
  --results_dir results/tables \
  --table_prefix "${TABLE_PREFIX_OOD}"

python scripts/plot_trajectory_pca.py \
  --baseline_run "${OUTROOT}/v0" \
  --full_run "${OUTROOT}/v5" \
  --split ood \
  --group_name "perturbation=${HOLDOUT}" \
  --output_prefix "${FIGURE_PREFIX}"
