"""make_adapter("pyb"|"mj"|"cf", config="conv"|"phys", engine=None, **kw). Import lười để mỗi simulator
chỉ cần cài khi thật sự dùng."""


def make_adapter(sim: str, config: str = "conv", engine: str | None = None, **kw):
    if sim == "pyb":
        from .pyb import PybAdapter
        return PybAdapter(config, engine or "PYB", **kw)
    if sim == "mj":
        from .mj import MjAdapter
        return MjAdapter(config, engine or "MJC", **kw)
    if sim == "cf":
        from .cf import CfAdapter
        return CfAdapter(config, engine or "first_principles", **kw)
    raise ValueError(sim)


SIMS = ("pyb", "mj", "cf")
