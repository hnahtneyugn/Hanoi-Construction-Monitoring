import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import ConvBlock


class UNetDecoder(nn.Module):
    def __init__(self, skip_channels, bottleneck_channels, out_ch, width=32):
        super().__init__()
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        prev = bottleneck_channels
        for skip_ch in reversed(skip_channels):
            self.ups.append(nn.ConvTranspose2d(prev, skip_ch, 2, stride=2))
            self.blocks.append(ConvBlock(skip_ch * 2, skip_ch))
            prev = skip_ch
        self.head = nn.Conv2d(prev, out_ch, 1)

    def forward(self, skips, bottleneck, out_size=None):
        x = bottleneck
        for up, block, skip in zip(self.ups, self.blocks, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        logits = self.head(x)
        if out_size is not None and logits.shape[-2:] != out_size:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits
