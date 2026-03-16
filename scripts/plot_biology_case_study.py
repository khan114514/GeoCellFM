from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

from cellot.utils.cfm import infer_source_split, load_run, predict_group, to_numpy


PALETTE = {
    "control": "#B8C9D6",
    "observed": "#2E9C95",
    "baseline": "#7A5AA6",
    "full": "#185F63",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_run", required=True)
    parser.add_argument("--full_run", required=True)
    parser.add_argument("--drug", required=True)
    parser.add_argument("--high_dose", type=float, default=10000.0)
    parser.add_argument("--trend_doses", type=float, nargs="+", default=[10.0, 100.0, 1000.0, 10000.0])
    parser.add_argument("--top_n", type=int, default=10)
    parser.add_argument("--max_plot_cells", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output_prefix",
        default="/root/cellot/results/figures/sciplex_azd1480_biology_case",
    )
    parser.add_argument("--checkpoint", default="model.pt")
    return parser.parse_args()


def format_dose(dose: float) -> str:
    return f"{dose:g}"


def group_name(drug: str, dose: float) -> str:
    return f"drug={drug}__dose={format_dose(dose)}"


def collect_groups(data_module, source_split, device, drug: str):
    out: dict[str, dict[float, dict]] = {"test": {}, "ood": {}}
    for split in out:
        for group in data_module.iter_eval_groups(
            target_split=split,
            source_split=source_split,
            max_cells=None,
            device=device,
        ):
            if str(group["target_obs"].iloc[0]["drug"]) != drug:
                continue
            dose = float(group["target_obs"].iloc[0]["dose"])
            out[split][dose] = group
    return out


def subsample_rows(array: np.ndarray, max_rows: int | None, seed: int) -> np.ndarray:
    if max_rows is None or len(array) <= max_rows:
        return array
    rng = np.random.default_rng(seed)
    index = np.sort(rng.choice(len(array), size=max_rows, replace=False))
    return array[index]


def safe_gene_names(var_names: np.ndarray, gene_short_names: np.ndarray, indices: np.ndarray) -> list[str]:
    names = []
    used = set()
    for idx in indices:
        short = str(gene_short_names[idx]) if gene_short_names[idx] is not None else ""
        short = short.strip()
        name = short if short and short.lower() != "nan" else str(var_names[idx])
        if name in used:
            name = str(var_names[idx])
        used.add(name)
        names.append(name)
    return names


def compute_top_de(control: np.ndarray, observed: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_ctrl = control.mean(axis=0)
    mean_obs = observed.mean(axis=0)
    logfc = mean_obs - mean_ctrl
    _, pvals = stats.ttest_ind(observed, control, axis=0, equal_var=False, nan_policy="omit")
    pvals = np.nan_to_num(pvals, nan=1.0, posinf=1.0, neginf=1.0)
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    valid = np.where(qvals < 0.05)[0]
    if len(valid) == 0:
        valid = np.arange(len(logfc))
    ranked = valid[np.argsort(np.abs(logfc[valid]))[::-1][:top_n]]
    ranked = ranked[np.argsort(logfc[ranked])[::-1]]
    return ranked, logfc, qvals


def marker_score(values: np.ndarray, gene_idx: np.ndarray, control_mean: np.ndarray, control_std: np.ndarray, signs: np.ndarray) -> np.ndarray:
    z = (values[:, gene_idx] - control_mean) / control_std
    return (z * signs[None, :]).mean(axis=1)


def build_panel_a(
    ax,
    pca: PCA,
    control: np.ndarray,
    observed: np.ndarray,
    pred_base: np.ndarray,
    pred_full: np.ndarray,
    max_cells: int,
    seed: int,
    centroid_distance_base: float,
    centroid_distance_full: float,
):
    series = {
        "Control": (subsample_rows(control, max_cells, seed), PALETTE["control"]),
        "Observed": (subsample_rows(observed, max_cells, seed + 1), PALETTE["observed"]),
        "Base-CFM": (subsample_rows(pred_base, max_cells, seed + 2), PALETTE["baseline"]),
        "Ours": (subsample_rows(pred_full, max_cells, seed + 3), PALETTE["full"]),
    }

    for label, (values, color) in series.items():
        coords = pca.transform(values)
        ax.scatter(coords[:, 0], coords[:, 1], s=10, alpha=0.30, color=color, edgecolors="none", label=label)
        centroid = coords.mean(axis=0)
        ax.scatter(
            centroid[0],
            centroid[1],
            s=90,
            color=color,
            edgecolors="white",
            linewidths=1.0,
            zorder=5,
        )

    ax.set_title("A  Shared PCA", loc="left", fontweight="bold", pad=12)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.text(
        0.03,
        0.03,
        (
            "Centroid distance to observed\n"
            f"Base-CFM: {centroid_distance_base:.2f}\n"
            f"Ours: {centroid_distance_full:.2f}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#D7DEE3", "alpha": 0.96},
    )


def build_panel_b(ax, heatmap: np.ndarray, gene_names: list[str]):
    im = ax.imshow(
        heatmap,
        aspect="auto",
        cmap="coolwarm",
        vmin=-2.5,
        vmax=2.5,
        interpolation="nearest",
    )
    ax.set_title("B  Top DE Genes", loc="left", fontweight="bold", pad=18)
    ax.set_xticks(range(heatmap.shape[1]))
    ax.set_xticklabels(["Control", "Observed", "Base-CFM", "Ours"], rotation=18, ha="right")
    ax.set_yticks(range(len(gene_names)))
    ax.set_yticklabels(gene_names)
    for tick in ax.get_xticklabels():
        tick.set_color("black")
        tick.set_fontweight("bold")
    for tick in ax.get_yticklabels():
        tick.set_fontstyle("italic")
        tick.set_fontsize(10.5)
    ax.set_xticks(np.arange(-0.5, heatmap.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, heatmap.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in range(heatmap.shape[0]):
        for col in range(heatmap.shape[1]):
            value = heatmap[row, col]
            text_color = "white" if abs(value) >= 1.1 else "#24313a"
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.4,
                color=text_color,
                fontweight="semibold",
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def build_panel_c(
    ax,
    doses: np.ndarray,
    observed_scores: np.ndarray,
    base_scores: np.ndarray,
    full_scores: np.ndarray,
    control_score: float,
    slope_error_base: float,
    slope_error_full: float,
):
    ax.axhline(control_score, color=PALETTE["control"], lw=1.4, ls="--", alpha=0.9, label="Control baseline")
    ax.plot(doses, observed_scores, marker="o", lw=2.0, color=PALETTE["observed"], label="Observed")
    ax.plot(doses, base_scores, marker="o", lw=2.0, color=PALETTE["baseline"], label="Base-CFM")
    ax.plot(doses, full_scores, marker="o", lw=2.0, color=PALETTE["full"], label="Ours")
    ax.set_xscale("log")
    ax.set_title("C  Dose-Response Marker Trend", loc="left", fontweight="bold", pad=12)
    ax.set_xlabel("Dose")
    ax.set_ylabel("Signed marker score")
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.grid(alpha=0.2, lw=0.6)
    ax.text(
        0.98,
        0.04,
        (
            "Slope error vs observed\n"
            f"Base-CFM: {slope_error_base:.2f}\n"
            f"Ours: {slope_error_full:.2f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#D7DEE3", "alpha": 0.96},
    )


def main():
    args = parse_args()
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    baseline_cfg, data_module, baseline_model, device = load_run(
        args.baseline_run,
        checkpoint=args.checkpoint,
        device=args.device,
    )
    _, _, full_model, _ = load_run(
        args.full_run,
        checkpoint=args.checkpoint,
        device=device,
    )

    source_split = infer_source_split(baseline_cfg, "ood")
    groups = collect_groups(data_module, source_split, device, args.drug)

    high_group = groups["ood"].get(float(args.high_dose))
    if high_group is None:
        raise ValueError(f"High-dose OOD group was not found for {group_name(args.drug, args.high_dose)}")

    control_high = to_numpy(high_group["source_x"])
    observed_high = to_numpy(high_group["target_x"])
    pred_base_high = to_numpy(predict_group(baseline_model, high_group))
    pred_full_high = to_numpy(predict_group(full_model, high_group))
    shared_pca = PCA(n_components=2, random_state=args.seed)
    shared_pca.fit(np.vstack([control_high, observed_high, pred_base_high, pred_full_high]))
    observed_centroid = shared_pca.transform(observed_high.mean(axis=0, keepdims=True))[0]
    base_centroid = shared_pca.transform(pred_base_high.mean(axis=0, keepdims=True))[0]
    full_centroid = shared_pca.transform(pred_full_high.mean(axis=0, keepdims=True))[0]
    centroid_distance_base = float(np.linalg.norm(base_centroid - observed_centroid))
    centroid_distance_full = float(np.linalg.norm(full_centroid - observed_centroid))

    gene_idx, logfc, qvals = compute_top_de(control_high, observed_high, top_n=args.top_n)
    var_names = np.asarray(data_module.var_names)
    gene_short_names = np.asarray(data_module.adata.var.get("gene_short_name", pd.Series(index=var_names, dtype=object)))
    gene_names = safe_gene_names(var_names, gene_short_names, gene_idx)

    control_mean = control_high[:, gene_idx].mean(axis=0)
    control_std = control_high[:, gene_idx].std(axis=0)
    control_std = np.where(control_std < 1.0e-6, 1.0, control_std)
    signs = np.sign(logfc[gene_idx])
    signs[signs == 0] = 1.0

    def centered_gene_mean(values: np.ndarray) -> np.ndarray:
        return (values[:, gene_idx].mean(axis=0) - control_mean) / control_std

    heatmap = np.column_stack(
        [
            centered_gene_mean(control_high),
            centered_gene_mean(observed_high),
            centered_gene_mean(pred_base_high),
            centered_gene_mean(pred_full_high),
        ]
    )

    doses = np.array(sorted(args.trend_doses), dtype=float)
    curve_rows = []
    observed_curve = []
    base_curve = []
    full_curve = []
    control_curve = []

    for dose in doses:
        split = "ood" if np.isclose(dose, args.high_dose) else "test"
        group = groups[split].get(float(dose))
        if group is None:
            raise ValueError(f"Dose group missing for {group_name(args.drug, dose)} in split '{split}'")

        control = to_numpy(group["source_x"])
        observed = to_numpy(group["target_x"])
        pred_base = to_numpy(predict_group(baseline_model, group))
        pred_full = to_numpy(predict_group(full_model, group))

        control_score = marker_score(control, gene_idx, control_mean, control_std, signs)
        observed_score = marker_score(observed, gene_idx, control_mean, control_std, signs)
        base_score = marker_score(pred_base, gene_idx, control_mean, control_std, signs)
        full_score = marker_score(pred_full, gene_idx, control_mean, control_std, signs)

        control_curve.append(float(control_score.mean()))
        observed_curve.append(float(observed_score.mean()))
        base_curve.append(float(base_score.mean()))
        full_curve.append(float(full_score.mean()))

        curve_rows.extend(
            [
                {"dose": dose, "series": "Control", "marker_score": float(control_score.mean())},
                {"dose": dose, "series": "Observed", "marker_score": float(observed_score.mean())},
                {"dose": dose, "series": "Base-CFM", "marker_score": float(base_score.mean())},
                {"dose": dose, "series": "Ours", "marker_score": float(full_score.mean())},
            ]
        )

    observed_curve = np.array(observed_curve)
    base_curve = np.array(base_curve)
    full_curve = np.array(full_curve)
    control_curve = np.array(control_curve)

    top_de_corr_base = float(np.corrcoef(observed_high.mean(axis=0)[gene_idx], pred_base_high.mean(axis=0)[gene_idx])[0, 1])
    top_de_corr_full = float(np.corrcoef(observed_high.mean(axis=0)[gene_idx], pred_full_high.mean(axis=0)[gene_idx])[0, 1])
    marker_mae_base = float(np.mean(np.abs(base_curve - observed_curve)))
    marker_mae_full = float(np.mean(np.abs(full_curve - observed_curve)))
    monotonicity_base = float(np.mean(np.sign(np.diff(base_curve)) == np.sign(np.diff(observed_curve))))
    monotonicity_full = float(np.mean(np.sign(np.diff(full_curve)) == np.sign(np.diff(observed_curve))))
    log_doses = np.log10(doses)
    observed_slope = float(np.polyfit(log_doses, observed_curve, deg=1)[0])
    base_slope = float(np.polyfit(log_doses, base_curve, deg=1)[0])
    full_slope = float(np.polyfit(log_doses, full_curve, deg=1)[0])
    slope_error_base = abs(base_slope - observed_slope)
    slope_error_full = abs(full_slope - observed_slope)
    dose_range_obs = float(observed_curve[-1] - observed_curve[0])
    dose_range_base = float(base_curve[-1] - base_curve[0])
    dose_range_full = float(full_curve[-1] - full_curve[0])

    summary = pd.DataFrame(
        [
            {
                "model": "Base-CFM",
                "centroid_distance_to_observed": centroid_distance_base,
                "top_de_gene_correlation": top_de_corr_base,
                "marker_score_mae": marker_mae_base,
                "dose_monotonicity_agreement": monotonicity_base,
                "dose_response_slope_error": slope_error_base,
                "dose_range_error": abs(dose_range_base - dose_range_obs),
            },
            {
                "model": "Ours",
                "centroid_distance_to_observed": centroid_distance_full,
                "top_de_gene_correlation": top_de_corr_full,
                "marker_score_mae": marker_mae_full,
                "dose_monotonicity_agreement": monotonicity_full,
                "dose_response_slope_error": slope_error_full,
                "dose_range_error": abs(dose_range_full - dose_range_obs),
            },
        ]
    )

    top_gene_table = pd.DataFrame(
        {
            "rank": np.arange(1, len(gene_idx) + 1),
            "gene_id": var_names[gene_idx],
            "gene_name": gene_names,
            "logfc": logfc[gene_idx],
            "fdr_bh": qvals[gene_idx],
            "observed_high_z": heatmap[:, 1],
            "base_high_z": heatmap[:, 2],
            "full_high_z": heatmap[:, 3],
        }
    )

    fig = plt.figure(figsize=(16.6, 6.8), constrained_layout=True)
    gs = GridSpec(1, 4, width_ratios=[0.96, 0.36, 1.00, 0.92], figure=fig)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[0, 3])

    build_panel_a(
        ax_a,
        shared_pca,
        control_high,
        observed_high,
        pred_base_high,
        pred_full_high,
        max_cells=args.max_plot_cells,
        seed=args.seed,
        centroid_distance_base=centroid_distance_base,
        centroid_distance_full=centroid_distance_full,
    )
    im = build_panel_b(ax_b, heatmap, gene_names)
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04)
    cbar.set_label("Control-centered gene z-score")
    ax_b.text(
        1.18,
        0.02,
        (
            "Top-DE corr vs observed\n"
            f"Base-CFM: {top_de_corr_base:.2f}\n"
            f"Ours: {top_de_corr_full:.2f}"
        ),
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#D7DEE3", "alpha": 0.96},
        clip_on=False,
    )
    build_panel_c(
        ax_c,
        doses,
        observed_curve,
        base_curve,
        full_curve,
        control_score=float(control_curve.mean()),
        slope_error_base=slope_error_base,
        slope_error_full=slope_error_full,
    )

    title = (
        f"A549 biology-facing case study: {args.drug} "
        f"(high dose {format_dose(args.high_dose)})"
    )
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.06)

    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    summary.to_csv(output_prefix.with_name(output_prefix.name + "_summary.csv"), index=False)
    pd.DataFrame(curve_rows).to_csv(output_prefix.with_name(output_prefix.name + "_dose_curve.csv"), index=False)
    top_gene_table.to_csv(output_prefix.with_name(output_prefix.name + "_top_de_genes.csv"), index=False)


if __name__ == "__main__":
    main()
