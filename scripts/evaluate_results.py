import argparse
from glob import glob
from pathlib import Path

import pandas as pd

from cellot.utils.cfm import evaluate_run, write_predictions, write_summary_json


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", action="append", default=[], help="Model output directory")
    parser.add_argument("--runs_glob", default=None, help="Glob pattern for model output directories")
    parser.add_argument("--split", default="test", choices=["test", "ood"])
    parser.add_argument("--source_split", default=None)
    parser.add_argument("--max_cells", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--results_dir", default="results/tables")
    parser.add_argument("--table_prefix", default="main_results")
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--checkpoint", default="model.pt")
    return parser.parse_args()


def collect_run_dirs(args):
    run_dirs = list(args.run_dir)
    if args.runs_glob:
        run_dirs.extend(sorted(glob(args.runs_glob)))
    run_dirs = [Path(item) for item in run_dirs]
    return run_dirs


def main():
    args = parse_args()
    run_dirs = collect_run_dirs(args)
    if len(run_dirs) == 0:
        raise ValueError("No run directories provided")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True, parents=True)

    all_summaries = []
    all_conditions = []

    for run_dir in run_dirs:
        _, per_condition, summary, predictions = evaluate_run(
            run_dir,
            split=args.split,
            source_split=args.source_split,
            max_cells=args.max_cells,
            device=args.device,
            save_predictions=args.save_predictions,
            checkpoint=args.checkpoint,
        )

        eval_dir = run_dir / "evaluation" / args.split
        eval_dir.mkdir(exist_ok=True, parents=True)
        per_condition.to_csv(eval_dir / "per_condition_metrics.csv", index=False)
        summary.to_csv(eval_dir / "summary_metrics.csv", index=False)
        write_summary_json(eval_dir / "summary_metrics.json", summary.to_dict(orient="records"))
        if args.save_predictions:
            write_predictions(eval_dir / "predictions", predictions)

        all_summaries.append(summary)
        all_conditions.append(per_condition)

    summary_df = pd.concat(all_summaries, ignore_index=True)
    per_condition_df = pd.concat(all_conditions, ignore_index=True)

    main_table = summary_df.sort_values(["split", "variant", "coupling", "run_name"])
    ablation = (
        per_condition_df.groupby(["variant", "coupling", "split"])
        .mean(numeric_only=True)
        .reset_index()
        .sort_values(["split", "variant", "coupling"])
    )

    main_table.to_csv(results_dir / f"{args.table_prefix}.csv", index=False)
    per_condition_df.to_csv(results_dir / f"{args.table_prefix}_per_condition.csv", index=False)
    ablation.to_csv(results_dir / f"{args.table_prefix}_ablation.csv", index=False)


if __name__ == "__main__":
    main()
