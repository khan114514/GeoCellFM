from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import time
from pathlib import Path

import torch


@dataclass(frozen=True)
class TrainingProfileSummary:
    params_m: float
    train_time_per_epoch_sec: float
    total_train_time_hr: float
    peak_gpu_memory_gb: float
    epochs_tracked: int
    total_train_time_sec: float
    steps_per_epoch: int | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


class TrainingProfiler:
    def __init__(self, model: torch.nn.Module, device: torch.device | str | None = None):
        self.model = model
        self.device = self._resolve_device(device)
        self.cuda_device = self.device if self.device.type == "cuda" and torch.cuda.is_available() else None
        self.params_m = sum(param.numel() for param in model.parameters() if param.requires_grad) / 1e6

        self._train_start = None
        self._epoch_start = None
        self._epoch_times_sec = []
        self._peak_memory_bytes = 0

    def _resolve_device(self, device):
        if device is not None:
            return torch.device(device)
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _synchronize(self):
        if self.cuda_device is not None:
            torch.cuda.synchronize(self.cuda_device)

    def _update_peak_memory(self):
        if self.cuda_device is None:
            return
        self._peak_memory_bytes = max(
            self._peak_memory_bytes,
            int(torch.cuda.max_memory_allocated(self.cuda_device)),
        )

    @property
    def peak_gpu_memory_gb(self):
        self._update_peak_memory()
        return self._peak_memory_bytes / 1e9

    def start_training(self):
        self._epoch_times_sec.clear()
        self._peak_memory_bytes = 0
        self._synchronize()
        if self.cuda_device is not None:
            torch.cuda.reset_peak_memory_stats(self.cuda_device)
        self._train_start = time.perf_counter()
        self._epoch_start = None

    def start_epoch(self):
        if self._train_start is None:
            raise RuntimeError("call start_training() before start_epoch()")
        self._synchronize()
        self._epoch_start = time.perf_counter()

    def record_batch(self):
        self._update_peak_memory()

    def end_epoch(self, *, num_batches: int | None = None, expected_batches: int | None = None):
        if self._epoch_start is None:
            raise RuntimeError("call start_epoch() before end_epoch()")
        self._synchronize()
        elapsed = time.perf_counter() - self._epoch_start
        if (
            num_batches is not None
            and expected_batches is not None
            and expected_batches > 0
            and 0 < num_batches < expected_batches
        ):
            elapsed = elapsed * (expected_batches / num_batches)
        self._epoch_times_sec.append(elapsed)
        self._epoch_start = None
        self._update_peak_memory()
        return elapsed

    def finish_training(self, *, steps_per_epoch: int | None = None):
        if self._train_start is None:
            raise RuntimeError("call start_training() before finish_training()")
        if self._epoch_start is not None:
            self.end_epoch()
        self._synchronize()
        total_train_time_sec = time.perf_counter() - self._train_start
        self._update_peak_memory()
        avg_epoch_time_sec = (
            sum(self._epoch_times_sec) / len(self._epoch_times_sec) if self._epoch_times_sec else 0.0
        )
        return TrainingProfileSummary(
            params_m=self.params_m,
            train_time_per_epoch_sec=avg_epoch_time_sec,
            total_train_time_hr=total_train_time_sec / 3600.0,
            peak_gpu_memory_gb=self._peak_memory_bytes / 1e9,
            epochs_tracked=len(self._epoch_times_sec),
            total_train_time_sec=total_train_time_sec,
            steps_per_epoch=steps_per_epoch,
        )

    @staticmethod
    def format_summary(summary: TrainingProfileSummary):
        return (
            f"Params (M): {summary.params_m:.3f} | "
            f"Train time / epoch: {summary.train_time_per_epoch_sec:.3f}s | "
            f"Total train time: {summary.total_train_time_hr:.4f}h | "
            f"GPU memory: {summary.peak_gpu_memory_gb:.3f} GB"
        )


def write_profile_summary(path, summary: TrainingProfileSummary, **extra):
    payload = summary.as_dict()
    payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))

