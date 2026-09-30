from .dual_stream import DualStreamUNet
from .siamese import SiameseDualTask

CHANNELS = {"s1": 6, "s2": 5}


def build_model(cfg):
    in_channels = {m: CHANNELS[m] for m in cfg["model"]["modalities"]}
    architecture = cfg["model"].get("architecture", "siamese")
    if architecture == "siamese":
        return SiameseDualTask(cfg, in_channels)
    if architecture == "dual_stream":
        return DualStreamUNet(cfg, in_channels)
    raise ValueError(f"unknown_architecture={architecture}")