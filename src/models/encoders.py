import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetEncoder(nn.Module):
    def __init__(self, in_ch, widths):
        super().__init__()
        self.widths = list(widths)
        self.stages = nn.ModuleList()
        prev = in_ch
        for w in self.widths:
            self.stages.append(ConvBlock(prev, w))
            prev = w
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(prev, prev * 2)
        self.out_channels = self.widths + [prev * 2]

    def forward(self, x):
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        return skips, x


def build_encoder(in_ch, cfg):
    return UNetEncoder(in_ch, cfg["model"]["widths"])