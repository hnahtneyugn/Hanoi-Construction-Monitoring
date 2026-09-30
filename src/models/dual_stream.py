import torch
import torch.nn as nn

from src.models.decoders import UNetDecoder
from src.models.encoders import build_encoder

class DualStreamUNet(nn.Module):
    def __init__(self, cfg, in_channels):
        super().__init__()
        mcfg = cfg["model"]
        self.cfg = cfg
        self.modalities = list(mcfg["modalities"])
        self.width = mcfg["decoder_width"]
        self.streams = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.stream_heads = nn.ModuleDict()
        for modality in self.modalities:
            encoder = build_encoder(2 * in_channels[modality], cfg)
            self.streams[modality] = encoder
            self.decoders[modality] = UNetDecoder(
                encoder.out_channels[:-1], encoder.out_channels[-1], self.width, self.width
            )
            self.stream_heads[modality] = nn.Conv2d(self.width, 1, 1)
        self.fusion_head = nn.Conv2d(self.width * len(self.modalities), 1, 1)

    def forward(self, batch):
        out_size = batch[f"{self.modalities[0]}_t1"].shape[-2:]
        features = []
        out = {}
        for modality in self.modalities:
            stacked = torch.cat([batch[f"{modality}_t1"], batch[f"{modality}_t2"]], dim=1)
            skips, bottleneck = self.streams[modality](stacked)
            feature = self.decoders[modality](skips, bottleneck, out_size)
            features.append(feature)
            out[f"change_{modality}"] = self.stream_heads[modality](feature)
        out["change"] = self.fusion_head(torch.cat(features, dim=1))
        return out
