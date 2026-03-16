from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .cell import build_condition_spec, encode_conditions


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _normalize_key(key):
    if isinstance(key, tuple):
        return key
    return (key,)


def _stringify_value(value):
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def format_group_name(keys, values):
    pairs = zip(keys, _normalize_key(values))
    return "__".join(f"{key}={_stringify_value(value)}" for key, value in pairs)


@dataclass
class Pool:
    matrix: np.ndarray
    obs: pd.DataFrame
    groups: dict


class CFMDataModule:
    def __init__(self, adata, config):
        self.adata = adata
        self.config = config
        self.condition_keys = _as_list(config.data.get("condition_keys", []))
        self.group_keys = _as_list(config.data.get("group_keys", self.condition_keys))
        self.source_match_keys = _as_list(config.data.get("source_match_keys", []))
        self.condition_spec = build_condition_spec(config, adata)
        self.var_names = pd.Index(getattr(adata, "var_names", []))
        self._pools = {}

    def _to_dense(self, matrix):
        if sparse.issparse(matrix):
            matrix = matrix.toarray()
        return np.asarray(matrix, dtype=np.float32)

    def _group_indices(self, obs, keys):
        if len(keys) == 0:
            return {("all",): np.arange(len(obs))}

        groups = {}
        grouped = obs.groupby(keys, observed=True).groups
        positions = pd.Series(np.arange(len(obs)), index=obs.index)
        for key, index in grouped.items():
            groups[_normalize_key(key)] = positions.loc[list(index)].to_numpy()
        return groups

    def _pool(self, split, transport):
        cache_key = (split, transport)
        if cache_key in self._pools:
            return self._pools[cache_key]

        mask = (self.adata.obs["split"] == split) & (self.adata.obs["transport"] == transport)
        subset = self.adata[mask].copy()
        obs = subset.obs.copy()
        matrix = self._to_dense(subset.X)
        group_keys = self.group_keys if transport == "target" else self.source_match_keys
        pool = Pool(matrix=matrix, obs=obs, groups=self._group_indices(obs, group_keys))
        self._pools[cache_key] = pool
        return pool

    def _source_indices_for_group(self, split, target_obs):
        source_pool = self._pool(split, "source")
        if len(self.source_match_keys) == 0:
            return np.arange(len(source_pool.obs))

        row = target_obs.iloc[0]
        key = tuple(row[item] for item in self.source_match_keys)
        indices = source_pool.groups.get(key)
        if indices is None or len(indices) == 0:
            return np.arange(len(source_pool.obs))
        return indices

    def _sample_from_indices(self, indices, n_samples):
        replace = len(indices) < n_samples
        return np.random.choice(indices, size=n_samples, replace=replace)

    def _condition_tensor(self, values, n_rows, device):
        frame = pd.DataFrame([{k: values[k] for k in self.condition_keys}] * n_rows)
        return encode_conditions(frame, self.condition_spec, device=device)

    def sample_train_batch(self, batch_size, device):
        target_pool = self._pool("train", "target")
        if len(target_pool.groups) == 0:
            raise ValueError("No target training groups found for CFM training")

        group_key = list(target_pool.groups.keys())[np.random.randint(len(target_pool.groups))]
        target_indices = self._sample_from_indices(target_pool.groups[group_key], batch_size)
        target_x = torch.tensor(target_pool.matrix[target_indices], device=device)
        target_obs = target_pool.obs.iloc[target_indices]

        source_indices = self._source_indices_for_group("train", target_obs)
        source_indices = self._sample_from_indices(source_indices, batch_size)
        source_pool = self._pool("train", "source")
        source_x = torch.tensor(source_pool.matrix[source_indices], device=device)
        condition = self._condition_tensor(target_obs.iloc[0].to_dict(), batch_size, device)

        return {
            "source": source_x,
            "target": target_x,
            "condition": condition,
            "group_name": format_group_name(self.group_keys, group_key),
        }

    def iter_eval_groups(self, target_split, source_split, max_cells=None, device="cpu"):
        target_pool = self._pool(target_split, "target")
        if len(target_pool.groups) == 0:
            raise ValueError(f"No target groups found for split '{target_split}'")

        source_pool = self._pool(source_split, "source")
        if len(source_pool.obs) == 0:
            raise ValueError(f"No source cells found for split '{source_split}'")

        for group_key, target_group_indices in sorted(target_pool.groups.items()):
            target_obs = target_pool.obs.iloc[target_group_indices]
            source_indices = self._source_indices_for_group(source_split, target_obs)

            if max_cells is not None:
                target_group_indices = self._sample_from_indices(
                    target_group_indices, min(len(target_group_indices), max_cells)
                )
                source_indices = self._sample_from_indices(
                    source_indices, min(len(source_indices), max_cells)
                )

            source_obs = source_pool.obs.iloc[source_indices]
            condition = self._condition_tensor(
                target_obs.iloc[0].to_dict(),
                len(source_indices),
                device=device,
            )

            yield {
                "group_key": group_key,
                "group_name": format_group_name(self.group_keys, group_key),
                "source_x": torch.tensor(source_pool.matrix[source_indices], device=device),
                "target_x": torch.tensor(target_pool.matrix[target_group_indices], device=device),
                "condition": condition,
                "source_obs": source_obs,
                "target_obs": target_pool.obs.iloc[target_group_indices],
            }
