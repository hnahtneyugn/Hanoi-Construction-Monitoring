import copy
import yaml
from pathlib import Path

def deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path):
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    parent = cfg.pop("inherit", None)
    if parent is not None:
        parent_cfg = load_config(path.parent / parent)
        cfg = deep_merge(parent_cfg, cfg)
    return cfg


def resolve_paths(cfg):
    root = Path(cfg["paths"]["root"])
    resolved = {}
    for k, v in cfg["paths"].items():
        if k == "root":
            resolved[k] = root
        else:
            resolved[k] = root / v
    cfg["paths"] = resolved
    return cfg
