import torch
import torch.nn as nn

from src.models.decoders import UNetDecoder
from src.models.encoders import build_encoder

class SiameseDualTask(nn.Module):
    def __init__(self, cfg, in_channels):
        super().__init__()
        mcfg = cfg["model"]
        self.cfg = cfg
        self.modalities = list(mcfg["modalities"])
        self.semantic_heads = [
            h for h in mcfg["semantic_heads"] if h in self.modalities or h == "fused"
        ]
        self.use_change = bool(mcfg["change_decoder"])
        self.merge = mcfg["change_skip_merge"]
        self.n_classes = cfg["data"]["n_classes"]
        width = mcfg["decoder_width"]

        self.encoders = nn.ModuleDict()
        for modality in self.modalities:
            self.encoders[modality] = build_encoder(in_channels[modality], cfg)

        self.modality_heads = [h for h in self.semantic_heads if h != "fused"]
        self.semantic_decoders = nn.ModuleDict()
        self.semantic_outputs = nn.ModuleDict()
        for modality in self.modality_heads:
            self.semantic_decoders[modality] = UNetDecoder(
                self._skips(modality), self._bottleneck(modality), None
            )
            self.semantic_outputs[modality] = nn.Conv2d(width, self.n_classes, 1)
        if "fused" in self.semantic_heads:
            self.semantic_outputs["fused"] = nn.Conv2d(
                width * len(self.modality_heads), self.n_classes, 1
            )

        if self.use_change:
            factor = 2 if self.merge == "concat" else 1
            self.change_decoders = nn.ModuleDict()
            for modality in self.modalities:
                skips = [factor * c for c in self._skips(modality)]
                bottleneck = factor * self._bottleneck(modality)
                self.change_decoders[modality] = UNetDecoder(skips, bottleneck, None)
            self.change_head = nn.Conv2d(width * len(self.modalities), 1, 1)

    def _channels(self, modality):
        return self.encoders[modality].out_channels

    def _skips(self, modality):
        return self._channels(modality)[:-1]

    def _bottleneck(self, modality):
        return self._channels(modality)[-1]

    def _encode(self, batch, tag):
        return {m: self.encoders[m](batch[f"{m}_{tag}"]) for m in self.modalities}

    def _merge_time(self, a, b):
        if self.merge == "subtract":
            return b - a
        if self.merge == "absdiff":
            return torch.abs(b - a)
        if self.merge == "concat":
            return torch.cat([a, b], dim=1)
        raise ValueError(f"unknown_merge={self.merge}")

    def forward(self, batch):
        out_size = batch[f"{self.modalities[0]}_t1"].shape[-2:]
        feats_t1 = self._encode(batch, "t1")
        feats_t2 = self._encode(batch, "t2")
        out = {}

        for tag, feats in (("t1", feats_t1), ("t2", feats_t2)):
            semantic_features = {}
            for modality in self.modality_heads:
                skips, bottleneck = feats[modality]
                feature = self.semantic_decoders[modality](skips, bottleneck, out_size)
                semantic_features[modality] = feature
                out[f"sem_{modality}_{tag}"] = self.semantic_outputs[modality](feature)
            if "fused" in self.semantic_heads:
                merged = torch.cat(
                    [semantic_features[m] for m in self.modality_heads], dim=1
                )
                out[f"sem_fused_{tag}"] = self.semantic_outputs["fused"](merged)

        if self.use_change:
            features = []
            for modality in self.modalities:
                skips_t1, bottleneck_t1 = feats_t1[modality]
                skips_t2, bottleneck_t2 = feats_t2[modality]
                skips = [self._merge_time(a, b) for a, b in zip(skips_t1, skips_t2)]
                bottleneck = self._merge_time(bottleneck_t1, bottleneck_t2)
                features.append(self.change_decoders[modality](skips, bottleneck, out_size))
            out["change"] = self.change_head(torch.cat(features, dim=1))
        return out
