import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import ConvBlock


class UNetDecoder(nn.Module):
    def __init__(self, skip_channels, bottleneck_channels, out_ch, width=32):
        super().__init__()
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        reversed_skips = list(reversed(skip_channels))
        block_outputs = reversed_skips[1:] + [reversed_skips[-1]]
        prev = bottleneck_channels
        for skip_ch, block_out in zip(reversed_skips, block_outputs):
            self.ups.append(nn.ConvTranspose2d(prev, prev, 2, stride=2))
            self.blocks.append(ConvBlock(prev + skip_ch, block_out))
            prev = block_out
        self.out_channels = prev
        self.head = nn.Conv2d(prev, out_ch, 1) if out_ch is not None else None

    def forward(self, skips, bottleneck, out_size=None):
        x = bottleneck
        for up, block, skip in zip(self.ups, self.blocks, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        if self.head is not None:
            x = self.head(x)
        if out_size is not None and x.shape[-2:] != out_size:
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return x
