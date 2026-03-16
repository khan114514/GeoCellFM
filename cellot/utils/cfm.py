import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cellot.data.cfm import CFMDataModule
from cellot.data.cell import load_cell_data
from cellot.models.cfm import load_cfm_model
from cellot.utils import load_config


def resolve_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_run(expdir, checkpoint="model.pt", device=None):
    expdir = Path(expdir)
    config = load_config(expdir / "config.yaml")
    adata, model_kwargs = load_cell_data(
        config,
        return_as="anndata",
        include_model_kwargs=True,
    )
    data_module = CFMDataModule(adata, config)
    model, _ = load_cfm_model(
        config,
        restore=expdir / "cache" / checkpoint,
        **model_kwargs,
    )
    run_device = resolve_device(device)
    model.to(run_device)
    model.eval()
    return config, data_module, model, run_device


def to_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def profile_metrics(target, pred):
    target_mean = pd.Series(np.asarray(target).mean(axis=0))
    pred_mean = pd.Series(np.asarray(pred).mean(axis=0))
    target_var = pd.Series(np.asarray(target).var(axis=0))
    pred_var = pd.Series(np.asarray(pred).var(axis=0))

    pearson = target_mean.corr(pred_mean, method="pearson")
    spearman = target_mean.corr(pred_mean, method="spearman")
    var_pearson = target_var.corr(pred_var, method="pearson")
    if pd.isna(pearson):
        pearson = 0.0
    if pd.isna(spearman):
        spearman = 0.0
    if pd.isna(var_pearson):
        var_pearson = 0.0

    return {
        "mse": float(np.mean((target_mean.values - pred_mean.values) ** 2)),
        "pearson": float(pearson),
        "spearman": float(spearman),
        "variance_mse": float(np.mean((target_var.values - pred_var.values) ** 2)),
        "variance_pearson": float(var_pearson),
    }


def trajectory_metrics(trajectory):
    if trajectory.shape[1] < 3:
        return {"trajectory_smoothness": 0.0, "dynamic_variance": 0.0}

    velocity = np.diff(trajectory, axis=1)
    accel = velocity[:, 1:, :] - velocity[:, :-1, :]
    smoothness = float(np.mean(accel ** 2))
    dyn_var = float(np.mean(np.var(velocity, axis=1)))
    return {
        "trajectory_smoothness": smoothness,
        "dynamic_variance": dyn_var,
    }


def de_metrics(data_module, config, target, pred, group):
    condition_key = config.data.get("de_condition_key", None)
    if condition_key is None and len(data_module.condition_keys) > 0:
        condition_key = data_module.condition_keys[0]
    if condition_key is None:
        return {}

    candidates = [
        f"marker_genes-{config.data.get('condition', condition_key)}-rank",
        "marker_genes-condition-rank",
    ]
    key = next((item for item in candidates if item in data_module.adata.varm), None)
    if key is None:
        return {}

    target_name = str(group["target_obs"].iloc[0][condition_key])
    ranks = data_module.adata.varm[key]
    if target_name not in ranks:
        return {}

    features = ranks[target_name].sort_values().index[:50]
    index = data_module.var_names.get_indexer(features)
    index = index[index >= 0]
    if len(index) == 0:
        return {}

    target_mean = np.asarray(target).mean(axis=0)[index]
    pred_mean = np.asarray(pred).mean(axis=0)[index]
    pearson = pd.Series(target_mean).corr(pd.Series(pred_mean), method="pearson")
    if pd.isna(pearson):
        pearson = 0.0

    return {
        "de_mse_top50": float(np.mean((target_mean - pred_mean) ** 2)),
        "de_pearson_top50": float(pearson),
    }


def infer_source_split(config, split):
    if split == "ood":
        return config.evaluation.get("ood_source_split", "test") if "evaluation" in config else "test"
    return split


def predict_group(model, group, steps=None, return_path=False):
    with torch.no_grad():
        return model.rollout(
            group["source_x"],
            condition=group["condition"],
            steps=steps,
            return_path=return_path,
        )


def evaluate_run(
    expdir,
    split="test",
    source_split=None,
    max_cells=None,
    device=None,
    save_predictions=False,
    checkpoint="model.pt",
):
    config, data_module, model, run_device = load_run(
        expdir,
        checkpoint=checkpoint,
        device=device,
    )
    if source_split is None:
        source_split = infer_source_split(config, split)

    results = []
    predictions = {}

    for group in data_module.iter_eval_groups(
        target_split=split,
        source_split=source_split,
        max_cells=max_cells,
        device=run_device,
    ):
        final, trajectory = predict_group(model, group, return_path=True)
        target = to_numpy(group["target_x"])
        pred = to_numpy(final)
        trajectory_np = to_numpy(trajectory)

        metrics = profile_metrics(target, pred)
        metrics.update(trajectory_metrics(trajectory_np))
        metrics.update(de_metrics(data_module, config, target, pred, group))
        metrics.update(
            {
                "group_name": group["group_name"],
                "split": split,
                "source_split": source_split,
                "run_name": config.get("experiment", {}).get("name", Path(expdir).name),
                "variant": config.model.get("variant", Path(expdir).name),
                "coupling": config.get("coupling", {}).get("name", "random"),
                "path": str(expdir),
            }
        )
        results.append(metrics)

        if save_predictions:
            predictions[group["group_name"]] = {
                "source": to_numpy(group["source_x"]),
                "target": target,
                "pred": pred,
                "trajectory": trajectory_np,
                "condition": to_numpy(group["condition"]),
            }

    frame = pd.DataFrame(results)
    summary = (
        frame.drop(columns=["group_name", "path"])
        .groupby(["run_name", "variant", "coupling", "split", "source_split"])
        .mean(numeric_only=True)
        .reset_index()
    )
    return config, frame, summary, predictions


def write_predictions(outdir, predictions):
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True, parents=True)
    for group_name, payload in predictions.items():
        safe_name = (
            group_name.replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
        )
        np.savez_compressed(outdir / f"{safe_name}.npz", **payload)


def write_summary_json(path, records):
    path = Path(path)
    path.write_text(json.dumps(records, indent=2))
