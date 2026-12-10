import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class DCNv2(nn.Module):
    """
    Deformable Convolutional Network v2 with modulation.
    Learns per-pixel spatial offsets + modulation masks so the
    receptive field adapts to object shape -- critical for:
      * Small targets in murky water (sea cucumbers, scallops)
      * Shape-varying objects (starfish, sea urchins)
    Interface mirrors ultralytics Conv: (c1, c2, k, s, p, g, d, act)
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        p = autopad(k, p, d)
        # 2*k*k offsets (dx, dy) per group
        self.offset_conv = nn.Conv2d(c1, 2 * g * k * k, k, s, p, dilation=d, bias=True)
        # k*k modulation masks in [0,1] per group
        self.mask_conv = nn.Conv2d(c1, g * k * k, k, s, p, dilation=d, bias=True)
        self.dcn = DeformConv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, momentum=0.003, eps=1e-5)
        self.act = (
            nn.SiLU() if act is True
            else (act if isinstance(act, nn.Module) else nn.Identity())
        )
        # Zero-init offsets: DCN behaves like standard Conv at start
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        nn.init.zeros_(self.mask_conv.weight)
        nn.init.zeros_(self.mask_conv.bias)

    def forward(self, x):
        offset = self.offset_conv(x)               # (B, 2*g*k*k, H', W')
        mask = torch.sigmoid(self.mask_conv(x))    # (B, g*k*k,   H', W')
        x = self.dcn(x, offset, mask)
        return self.act(self.bn(x))
