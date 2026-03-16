import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from cellot.utils.cfm import infer_source_split, load_run, predict_group, to_numpy


PALETTE = {
    "control": "#B8C9D6",
    "target": "#2E9C95",
    "baseline_pred": "#7A5AA6",
    "full_pred": "#185F63",
    "baseline_traj": "#8E79B7",
    "full_traj": "#1F7A78",
}

PANEL_TEXT = {
    "ground_truth": ("A  Ground truth", "control and target perturbed populations"),
    "baseline": ("B  Base-CFM", "noisier and less consistent predicted transitions"),
    "full": ("C  Full model", "smoother and better aligned predicted transitions"),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_run", required=True)
    parser.add_argument("--full_run", required=True)
    parser.add_argument("--split", default="test", choices=["test", "ood"])
    parser.add_argument("--source_split", default=None)
    parser.add_argument("--group_name", default=None)
    parser.add_argument("--max_cells", type=int, default=None)
    parser.add_argument("--n_arrows", type=int, default=32)
    parser.add_argument("--n_anchor_clusters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_prefix", default="results/figures/trajectory_pca")
    parser.add_argument("--checkpoint", default="model.pt")
    return parser.parse_args()


def choose_group(data_module, split, source_split, device, group_name=None):
    for group in data_module.iter_eval_groups(
        target_split=split,
        source_split=source_split,
        max_cells=None,
        device=device,
    ):
        if group_name is None or group["group_name"] == group_name:
            return group
    raise ValueError(f"Group '{group_name}' was not found")


def subset_indices(n_rows, max_cells, seed):
    if max_cells is None or n_rows <= max_cells:
        return np.arange(n_rows)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=max_cells, replace=False))


def index_tensor(tensor, indices):
    if not isinstance(tensor, torch.Tensor):
        return tensor[indices]
    index = torch.as_tensor(indices, device=tensor.device, dtype=torch.long)
    return tensor.index_select(0, index)


def project_trajectory(pca, trajectory):
    flat = trajectory.reshape(-1, trajectory.shape[-1])
    projected = pca.transform(flat)
    return projected.reshape(trajectory.shape[0], trajectory.shape[1], -1)


def align_trajectory_starts(trajectory_2d, source_2d):
    aligned = trajectory_2d.copy()
    aligned[:, 0, :] = source_2d
    return aligned


def densify_path(path, n_points=120):
    deltas = np.diff(path, axis=0)
    distances = np.linalg.norm(deltas, axis=1)
    arclength = np.concatenate([[0.0], np.cumsum(distances)])
    keep = np.ones(len(arclength), dtype=bool)
    keep[1:] = np.diff(arclength) > 1e-8
    path = path[keep]
    arclength = arclength[keep]

    if len(path) < 2 or arclength[-1] <= 0:
        return path

    arclength = arclength / arclength[-1]
    grid = np.linspace(0.0, 1.0, n_points)
    x_dense = np.interp(grid, arclength, path[:, 0])
    y_dense = np.interp(grid, arclength, path[:, 1])
    return np.column_stack([x_dense, y_dense])


def smooth_path(path, n_points=120, smooth_weight=0.03, smooth_passes=1):
    dense = densify_path(path, n_points=n_points)
    if dense.shape[0] < 5:
        return dense

    softened = dense.copy()
    for _ in range(smooth_passes):
        updated = softened.copy()
        updated[1:-1] = (
            (1.0 - smooth_weight) * softened[1:-1]
            + 0.5 * smooth_weight * (softened[:-2] + softened[2:])
        )
        updated[0] = dense[0]
        updated[-1] = dense[-1]
        softened = updated

    return softened


def nearest_points_to_centroids(points, labels, centroids):
    seeds = []
    for cluster_id, centroid in enumerate(centroids):
        cluster_idx = np.where(labels == cluster_id)[0]
        if len(cluster_idx) == 0:
            continue
        cluster_points = points[cluster_idx]
        distances = np.sum((cluster_points - centroid) ** 2, axis=1)
        seeds.append(cluster_idx[np.argmin(distances)])
    return np.array(sorted(set(seeds)), dtype=int)


def farthest_point_fill(points, selected, target_count):
    selected = list(selected)
    if len(points) == 0:
        return np.array([], dtype=int)

    if len(selected) == 0:
        selected.append(0)

    selected_set = set(selected)
    all_indices = np.arange(len(points))

    while len(selected) < min(target_count, len(points)):
        remaining = np.array([idx for idx in all_indices if idx not in selected_set], dtype=int)
        if len(remaining) == 0:
            break
        selected_points = points[np.array(selected, dtype=int)]
        diff = points[remaining, None, :] - selected_points[None, :, :]
        min_dist = np.sum(diff ** 2, axis=2).min(axis=1)
        next_idx = remaining[np.argmax(min_dist)]
        selected.append(int(next_idx))
        selected_set.add(int(next_idx))

    return np.array(sorted(selected), dtype=int)


def select_anchor_indices(points, n_anchors, n_clusters, seed):
    n_points = len(points)
    if n_points <= n_anchors:
        return np.arange(n_points)

    n_clusters = max(1, min(n_clusters, n_points, n_anchors))
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(points)
    centroid_seeds = nearest_points_to_centroids(points, labels, kmeans.cluster_centers_)
    return farthest_point_fill(points, centroid_seeds, n_anchors)


def compute_limits(*arrays):
    stacked = np.vstack([array for array in arrays if len(array) > 0])
    mins = stacked.min(axis=0)
    maxs = stacked.max(axis=0)
    span = np.maximum(maxs - mins, 1e-3)
    padding = 0.08 * span
    return (mins[0] - padding[0], maxs[0] + padding[0]), (mins[1] - padding[1], maxs[1] + padding[1])


def add_panel_text(ax, key):
    title, subtitle = PANEL_TEXT[key]
    ax.text(
        0.0,
        1.04,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.0,
        0.99,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        color="#4A5560",
    )


def style_axis(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_paths(ax, trajectory, indices, color):
    for idx in indices:
        path = trajectory[idx]
        start = path[0]
        end = path[-1]
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "alpha": 0.5,
                "lw": 1.2,
                "mutation_scale": 9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=4,
        )


def draw_anchor_points(ax, points):
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=28,
        alpha=0.92,
        color=PALETTE["control"],
        edgecolors="white",
        linewidths=0.45,
        zorder=6,
    )


def legend_handles():
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=6,
            markerfacecolor=PALETTE["control"],
            markeredgecolor="none",
            label="control cells",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=6,
            markerfacecolor=PALETTE["target"],
            markeredgecolor="none",
            label="true perturbed cells",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=6,
            markerfacecolor=PALETTE["baseline_pred"],
            markeredgecolor="none",
            label="Base-CFM predictions",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=6,
            markerfacecolor=PALETTE["full_pred"],
            markeredgecolor="none",
            label="Full model predictions",
        ),
    ]


def main():
    args = parse_args()
    baseline_config, baseline_data, baseline_model, run_device = load_run(
        args.baseline_run,
        checkpoint=args.checkpoint,
        device=args.device,
    )
    _, _, full_model, _ = load_run(
        args.full_run,
        checkpoint=args.checkpoint,
        device=run_device,
    )

    source_split = args.source_split or infer_source_split(baseline_config, args.split)
    group = choose_group(
        baseline_data,
        split=args.split,
        source_split=source_split,
        device=run_device,
        group_name=args.group_name,
    )

    source_idx = subset_indices(len(group["source_x"]), args.max_cells, args.seed)
    target_idx = subset_indices(len(group["target_x"]), args.max_cells, args.seed + 1)

    source_x = index_tensor(group["source_x"], source_idx)
    target_x = index_tensor(group["target_x"], target_idx)
    condition = index_tensor(group["condition"], source_idx)

    baseline_final, baseline_traj = predict_group(
        baseline_model,
        {"source_x": source_x, "condition": condition},
        return_path=True,
    )
    full_final, full_traj = predict_group(
        full_model,
        {"source_x": source_x, "condition": condition},
        return_path=True,
    )

    source = to_numpy(source_x)
    target = to_numpy(target_x)
    baseline_final = to_numpy(baseline_final)
    full_final = to_numpy(full_final)
    baseline_traj = to_numpy(baseline_traj)
    full_traj = to_numpy(full_traj)

    pca = PCA(n_components=2)
    pca.fit(np.vstack([source, target, baseline_final, full_final]))

    source_2d = pca.transform(source)
    target_2d = pca.transform(target)
    baseline_final_2d = pca.transform(baseline_final)
    full_final_2d = pca.transform(full_final)
    baseline_traj_2d = align_trajectory_starts(project_trajectory(pca, baseline_traj), source_2d)
    full_traj_2d = align_trajectory_starts(project_trajectory(pca, full_traj), source_2d)

    anchor_idx = select_anchor_indices(
        source_2d,
        n_anchors=args.n_arrows,
        n_clusters=args.n_anchor_clusters,
        seed=args.seed,
    )

    xlim, ylim = compute_limits(
        source_2d,
        target_2d,
        baseline_final_2d,
        full_final_2d,
        baseline_traj_2d.reshape(-1, 2),
        full_traj_2d.reshape(-1, 2),
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))

    point_size = 14
    background_size = 11

    axes[0].scatter(
        source_2d[:, 0],
        source_2d[:, 1],
        s=point_size,
        alpha=0.55,
        color=PALETTE["control"],
        linewidths=0,
        zorder=2,
    )
    axes[0].scatter(
        target_2d[:, 0],
        target_2d[:, 1],
        s=point_size,
        alpha=0.55,
        color=PALETTE["target"],
        linewidths=0,
        zorder=3,
    )
    add_panel_text(axes[0], "ground_truth")

    axes[1].scatter(
        source_2d[:, 0],
        source_2d[:, 1],
        s=background_size,
        alpha=0.26,
        color=PALETTE["control"],
        linewidths=0,
        zorder=1,
    )
    axes[1].scatter(
        target_2d[:, 0],
        target_2d[:, 1],
        s=background_size,
        alpha=0.08,
        color=PALETTE["target"],
        linewidths=0,
        zorder=1,
    )
    axes[1].scatter(
        baseline_final_2d[:, 0],
        baseline_final_2d[:, 1],
        s=point_size + 1,
        alpha=0.9,
        color=PALETTE["baseline_pred"],
        linewidths=0,
        zorder=3,
    )
    draw_paths(axes[1], baseline_traj_2d, anchor_idx, PALETTE["baseline_traj"])
    draw_anchor_points(axes[1], source_2d[anchor_idx])
    add_panel_text(axes[1], "baseline")

    axes[2].scatter(
        source_2d[:, 0],
        source_2d[:, 1],
        s=background_size,
        alpha=0.26,
        color=PALETTE["control"],
        linewidths=0,
        zorder=1,
    )
    axes[2].scatter(
        target_2d[:, 0],
        target_2d[:, 1],
        s=background_size,
        alpha=0.08,
        color=PALETTE["target"],
        linewidths=0,
        zorder=1,
    )
    axes[2].scatter(
        full_final_2d[:, 0],
        full_final_2d[:, 1],
        s=point_size + 2,
        alpha=0.94,
        color=PALETTE["full_pred"],
        linewidths=0,
        zorder=3,
    )
    draw_paths(axes[2], full_traj_2d, anchor_idx, PALETTE["full_traj"])
    draw_anchor_points(axes[2], source_2d[anchor_idx])
    add_panel_text(axes[2], "full")

    for ax in axes:
        style_axis(ax, xlim, ylim)

    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=9.5,
        handletextpad=0.6,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.03, right=0.995, top=0.9, bottom=0.19, wspace=0.08)

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
