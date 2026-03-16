from pathlib import Path

import torch
from torch import nn

from .chart_base import ChartConditionalBase, build_mlp
from .multiscale_field import MultiScaleField
from .soft_tangent_field import SoftTangentDynamics


def load_optimizer(config, params):
    kwargs = dict(config.get("optim", {}))
    assert kwargs.pop("optimizer", "Adam") == "Adam"
    return torch.optim.Adam(params, **kwargs)


def time_features(time):
    if time.ndim == 1:
        time = time.unsqueeze(-1)
    phase = 2 * torch.pi * time
    return torch.cat([time, torch.sin(phase), torch.cos(phase)], dim=-1)


class CFMModel(nn.Module):
    def __init__(
        self,
        input_dim,
        condition_dim=0,
        hidden_units=(256, 256),
        num_steps=16,
        use_chart_base=False,
        use_soft_tangent=False,
        use_multiscale=False,
        num_charts=8,
        chart_dim=16,
        chart_hidden_units=(256, 256),
        normal_scale=0.25,
        restoration_scale=0.1,
        slow_hidden_units=(256, 256),
        fast_hidden_units=(128, 128),
        gate_hidden_units=(128,),
        gate_temperature=1.0,
        gate_floor=0.0,
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.num_steps = num_steps
        self.use_chart_base = use_chart_base
        self.use_soft_tangent = use_soft_tangent
        self.use_multiscale = use_multiscale

        backbone_dim = (2 * input_dim) + condition_dim + 3
        field_output_dim = 2 * input_dim if use_soft_tangent else input_dim

        if use_multiscale:
            self.field = MultiScaleField(
                backbone_dim,
                field_output_dim,
                slow_hidden_units=slow_hidden_units,
                fast_hidden_units=fast_hidden_units,
                gate_hidden_units=gate_hidden_units,
                gate_temperature=gate_temperature,
                gate_floor=gate_floor,
            )
        else:
            self.field = build_mlp(backbone_dim, field_output_dim, hidden_units)

        self.chart_base = None
        self.soft_tangent = None

        if use_chart_base:
            self.chart_base = ChartConditionalBase(
                input_dim=input_dim,
                condition_dim=condition_dim,
                num_charts=num_charts,
                chart_dim=chart_dim,
                hidden_units=chart_hidden_units,
            )

        if use_soft_tangent:
            if self.chart_base is None:
                raise ValueError("soft tangent dynamics require chart-aware base")
            self.soft_tangent = SoftTangentDynamics(
                normal_scale=normal_scale,
                restoration_scale=restoration_scale,
            )

    def base_state(self, source, condition):
        if self.chart_base is None:
            return source, None
        return self.chart_base(source, condition)

    def _field_inputs(self, state, time, source, condition):
        feats = [state, source, time_features(time)]
        if condition is not None and condition.shape[-1] > 0:
            feats.append(condition)
        return torch.cat(feats, dim=-1)

    def forward(self, state, time, source, condition=None):
        inputs = self._field_inputs(state, time, source, condition)
        stats = {}

        if self.use_multiscale:
            raw_velocity, gate_stats = self.field(inputs)
            stats.update(gate_stats)
        else:
            raw_velocity = self.field(inputs)

        if not self.use_soft_tangent:
            return raw_velocity, stats

        tangent_raw, normal_raw = raw_velocity.chunk(2, dim=-1)
        _, geometry = self.base_state(source, condition)
        velocity, tangent_stats = self.soft_tangent(
            state,
            tangent_raw,
            normal_raw,
            geometry,
        )
        stats.update(tangent_stats)
        return velocity, stats

    def rollout(self, source, condition=None, steps=None, return_path=False):
        steps = self.num_steps if steps is None else steps
        state, _ = self.base_state(source, condition)
        trajectory = [state]
        dt = 1.0 / float(steps)

        for step in range(steps):
            time = torch.full(
                (state.shape[0], 1),
                fill_value=step / float(steps),
                device=state.device,
                dtype=state.dtype,
            )
            velocity, _ = self(state, time, source, condition)
            state = state + dt * velocity
            trajectory.append(state)

        if return_path:
            return state, torch.stack(trajectory, dim=1)
        return state


def load_cfm_model(config, restore=None, **kwargs):
    model_kwargs = kwargs.copy()
    model_kwargs.update(dict(config.get("model", {})))
    model_kwargs.pop("name", None)
    model = CFMModel(**model_kwargs)
    optim = load_optimizer(config, model.parameters())

    if restore is not None and Path(restore).exists():
        ckpt = torch.load(restore, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        optim.load_state_dict(ckpt["optim_state"])
        for state in optim.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.cpu()

    return model, optim
