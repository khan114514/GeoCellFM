from .ot_coupling import SinkhornCoupling
from .random_coupling import RandomCoupling


def build_coupling(config):
    name = config.get("name", "random")
    kwargs = dict(config)
    kwargs.pop("name", None)

    if name == "random":
        return RandomCoupling(**kwargs)

    if name in {"ot", "sinkhorn"}:
        return SinkhornCoupling(**kwargs)

    raise ValueError(f"Unknown coupling '{name}'")
