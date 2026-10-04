import torch
import torch.nn as nn

from src.models.decoders import UNetDecoder
from src.models.encoders import ConvBlock, build_encoder

class DualStreamUNet(nn.Module):
    def __init__(self, cfg, in_channels):
        super().__init__()
        mcfg = cfg["model"]
        self.cfg = cfg
        self.modalities = list(mcfg["modalities"])
        self.width = mcfg["decoder_width"]
        self.streams = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        for modality in self.modalities:
            encoder = build_encoder(2 * in_channels[modality], cfg)
            self.streams[modality] = encoder
            self.decoders[modality] = UNetDecoder(
                encoder.out_channels[:-1], encoder.out_channels[-1], None
            )
        self.fusion_block = ConvBlock(self.width * len(self.modalities), self.width)
        self.fusion_head = nn.Conv2d(self.width, 1, 1)

    def forward(self, batch):
        out_size = batch[f"{self.modalities[0]}_t1"].shape[-2:]
        features = []
        out = {}
        for modality in self.modalities:
            stacked = torch.cat([batch[f"{modality}_t1"], batch[f"{modality}_t2"]], dim=1)
            skips, bottleneck = self.streams[modality](stacked)
            features.append(self.decoders[modality](skips, bottleneck, out_size))
        fused = self.fusion_block(torch.cat(features, dim=1))
        out["change"] = self.fusion_head(fused)
        return out
