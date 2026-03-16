from pathlib import Path
import math

import numpy as np
import torch

from cellot.coupling import build_coupling
from cellot.data.cfm import CFMDataModule
from cellot.data.cell import load_cell_data
from cellot.models.cfm import load_cfm_model
from cellot.train.summary import Logger
from cellot.train.utils import load_item_from_save
from cellot.utils.profiling import TrainingProfiler, write_profile_summary


def resolve_device(config):
    requested = config.training.get("device", None)
    if requested is not None:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def profile_metrics(target, pred):
    target_mean = target.mean(0)
    pred_mean = pred.mean(0)
    mse = torch.mean((target_mean - pred_mean) ** 2)

    stacked = torch.stack([target_mean, pred_mean], dim=0)
    corr = torch.corrcoef(stacked)[0, 1]
    if torch.isnan(corr):
        corr = torch.tensor(0.0, device=target.device)

    return {"mse": float(mse.item()), "pearson": float(corr.item())}


def load_lr_scheduler(optim, config):
    if "scheduler" not in config:
        return None

    name = config.scheduler.get("name", "StepLR")
    kwargs = dict(config.scheduler)
    kwargs.pop("name", None)
    scheduler_cls = getattr(torch.optim.lr_scheduler, name)
    return scheduler_cls(optim, **kwargs)


def evaluate_model(model, data_module, split, source_split, device, max_groups=None):
    metrics = []
    model.eval()

    with torch.no_grad():
        for index, group in enumerate(
            data_module.iter_eval_groups(
                target_split=split,
                source_split=source_split,
                max_cells=None,
                device=device,
            )
        ):
            pred = model.rollout(group["source_x"], group["condition"])
            metrics.append(profile_metrics(group["target_x"], pred))
            if max_groups is not None and index + 1 >= max_groups:
                break

    if len(metrics) == 0:
        raise ValueError(f"No evaluation groups available for split '{split}'")

    mse = float(np.mean([item["mse"] for item in metrics]))
    pearson = float(np.mean([item["pearson"] for item in metrics]))
    return {"mse": mse, "pearson": pearson}


def train_cfm(outdir, config):
    cachedir = outdir / "cache"
    logger = Logger(cachedir / "scalars")
    device = resolve_device(config)

    data, model_kwargs = load_cell_data(
        config,
        return_as="anndata",
        include_model_kwargs=True,
    )
    data_module = CFMDataModule(data, config)

    model, optim = load_cfm_model(config, restore=cachedir / "last.pt", **model_kwargs)
    model.to(device)
    coupling = build_coupling(config.get("coupling", {"name": "random"}))
    scheduler = load_lr_scheduler(optim, config)

    batch_size = int(config.training.get("batch_size", config.dataloader.batch_size))
    steps_per_epoch = int(config.training.get("steps_per_epoch", 0))
    if steps_per_epoch <= 0:
        n_train_target_cells = len(data_module._pool("train", "target").matrix)
        steps_per_epoch = max(1, math.ceil(n_train_target_cells / batch_size))
    else:
        n_train_target_cells = len(data_module._pool("train", "target").matrix)
    n_iters = int(config.training.n_iters)
    step = int(load_item_from_save(cachedir / "last.pt", "step", 0))
    best_eval = float(load_item_from_save(cachedir / "model.pt", "best_eval_mse", np.inf))
    source_split_eval = config.training.get("eval_source_split", "eval")
    target_split_eval = config.training.get("eval_split", "eval")
    max_eval_groups = config.training.get("max_eval_groups", None)
    grad_clip = config.training.get("grad_clip", None)
    gate_balance_weight = float(config.training.get("gate_balance_weight", 0.0))
    fast_gate_target = float(config.training.get("fast_gate_target", 0.5))
    gate_entropy_weight = float(config.training.get("gate_entropy_weight", 0.0))

    if scheduler is not None:
        state = load_item_from_save(cachedir / "last.pt", "scheduler_state", None)
        if state is not None:
            scheduler.load_state_dict(state)

    if target_split_eval not in set(data.obs["split"].astype(str).unique()):
        target_split_eval = "test"
    if source_split_eval not in set(data.obs["split"].astype(str).unique()):
        source_split_eval = "test"

    def state_dict(**kwargs):
        state = {
            "model_state": model.state_dict(),
            "optim_state": optim.state_dict(),
        }
        if scheduler is not None:
            state["scheduler_state"] = scheduler.state_dict()
        state.update(kwargs)
        return state

    ticker = range(step, n_iters)
    model.train()
    profiler = TrainingProfiler(model, device=device)
    profiler.start_training()
    batches_in_epoch = 0
    if step < n_iters:
        profiler.start_epoch()
    for step in ticker:
        batch = data_module.sample_train_batch(batch_size=batch_size, device=device)
        source = batch["source"]
        condition = batch["condition"]
        coupling_output = coupling.pair(source, batch["target"])
        target = coupling_output.matched_target

        base, _ = model.base_state(source, condition)
        time = torch.rand((source.shape[0], 1), device=device)
        interp = (1.0 - time) * base + time * target
        target_velocity = target - base

        optim.zero_grad()
        pred_velocity, stats = model(interp, time, source, condition)
        loss = torch.mean((pred_velocity - target_velocity) ** 2)
        gate_penalty = torch.tensor(0.0, device=device)
        gate_entropy_bonus = torch.tensor(0.0, device=device)

        if model.use_chart_base:
            loss = loss + 0.01 * torch.mean((base - source) ** 2)

        if model.use_multiscale and "fast_gate" in stats:
            gate_penalty = (stats["fast_gate"] - fast_gate_target) ** 2
            loss = loss + gate_balance_weight * gate_penalty

        if model.use_multiscale and "gate_entropy" in stats:
            gate_entropy_bonus = stats["gate_entropy"]
            loss = loss - gate_entropy_weight * gate_entropy_bonus

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()
        profiler.record_batch()
        batches_in_epoch += 1
        if scheduler is not None:
            scheduler.step()

        if step % config.training.logs_freq == 0:
            payload = {"loss": float(loss.item()), "step": step}
            payload["base_shift_norm"] = float((base - source).norm(dim=-1).mean().item())
            payload.update({k: float(v.item()) for k, v in stats.items()})
            payload["gate_penalty"] = float(gate_penalty.item())
            payload["lr"] = float(optim.param_groups[0]["lr"])
            logger.log("train", **payload)

        if step % config.training.eval_freq == 0:
            eval_metrics = evaluate_model(
                model=model,
                data_module=data_module,
                split=target_split_eval,
                source_split=source_split_eval,
                device=device,
                max_groups=max_eval_groups,
            )
            logger.log("eval", step=step, **eval_metrics)
            model.train()

            if eval_metrics["mse"] < best_eval:
                best_eval = eval_metrics["mse"]
                torch.save(
                    state_dict(step=step, best_eval_mse=best_eval),
                    cachedir / "model.pt",
                )

        if step % config.training.cache_freq == 0:
            torch.save(state_dict(step=step), cachedir / "last.pt")
            logger.flush()

        if batches_in_epoch >= steps_per_epoch:
            profiler.end_epoch(num_batches=batches_in_epoch, expected_batches=steps_per_epoch)
            batches_in_epoch = 0
            if step + 1 < n_iters:
                profiler.start_epoch()

    if batches_in_epoch > 0:
        profiler.end_epoch(num_batches=batches_in_epoch, expected_batches=steps_per_epoch)

    profile_summary = profiler.finish_training(steps_per_epoch=steps_per_epoch)
    torch.save(state_dict(step=n_iters), cachedir / "last.pt")
    logger.flush()
    write_profile_summary(
        outdir / "profile_metrics.json",
        profile_summary,
        epoch_definition="effective epoch based on ceil(train_target_cells / batch_size)",
        n_train_target_cells=n_train_target_cells,
        n_iters=n_iters,
        batch_size=batch_size,
        device=str(device),
    )
    print(TrainingProfiler.format_summary(profile_summary))
