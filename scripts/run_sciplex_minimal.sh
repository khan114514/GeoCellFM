#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="${SCIPLEX_DATA_PATH:-datasets/scrna-sciplex3/hvg.h5ad}"
OUTROOT="${SCIPLEX_OUTROOT:-results/minimal/sciplex}"
CELL_LINE="${SCIPLEX_CELL_LINE:-A549}"
CELL_TYPE_KEY="${SCIPLEX_CELL_TYPE_KEY:-cell_type}"
DRUG_KEY="${SCIPLEX_DRUG_KEY:-drug}"
DOSE_KEY="${SCIPLEX_DOSE_KEY:-dose}"
HOLDOUT_DOSE="${SCIPLEX_HOLDOUT_DOSE:-10000.0}"
PLOT_GROUP="${SCIPLEX_PLOT_GROUP:-}"
FIGURE_PREFIX="${SCIPLEX_FIGURE_PREFIX:-results/figures/sciplex_trajectory_pca}"
DEVICE_ARGS=()

if [[ -n "${DEVICE:-}" ]]; then
  DEVICE_ARGS=(--config.training.device "${DEVICE}")
fi

COMMON_ARGS=(
  --config.data.path "${DATA_PATH}"
  --config.data.condition "${DRUG_KEY}"
  --config.data.condition_keys "['${DRUG_KEY}', '${DOSE_KEY}']"
  --config.data.group_keys "['${DRUG_KEY}', '${DOSE_KEY}']"
  --config.data.condition_types."${DRUG_KEY}" categorical
  --config.data.condition_types."${DOSE_KEY}" numeric
  --config.datasplit.groupby "['${DRUG_KEY}', '${DOSE_KEY}']"
  --config.datasplit.holdout."${DOSE_KEY}" "[${HOLDOUT_DOSE}]"
  --config.datasplit.subset."${CELL_TYPE_KEY}" "['${CELL_LINE}']"
)

RUN_ARGS=()
for variant in v0 v5; do
  run_dir="${OUTROOT}/${variant}"
  python scripts/train_experiment.py \
    --config "configs/minimal/sciplex_${variant}.yaml" \
    --outdir "${run_dir}" \
    "${COMMON_ARGS[@]}" \
    "${DEVICE_ARGS[@]}"
  RUN_ARGS+=(--run_dir "${run_dir}")
done

python scripts/evaluate_results.py \
  "${RUN_ARGS[@]}" \
  --split test \
  --results_dir results/tables \
  --table_prefix sciplex_main_results

python scripts/evaluate_results.py \
  "${RUN_ARGS[@]}" \
  --split ood \
  --results_dir results/tables \
  --table_prefix sciplex_ood_results

if [[ -n "${PLOT_GROUP}" ]]; then
  python scripts/plot_trajectory_pca.py \
    --baseline_run "${OUTROOT}/v0" \
    --full_run "${OUTROOT}/v5" \
    --split ood \
    --group_name "${PLOT_GROUP}" \
    --output_prefix "${FIGURE_PREFIX}"
fi
