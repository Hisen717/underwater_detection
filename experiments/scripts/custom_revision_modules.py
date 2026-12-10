import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(c):
    return min(8, c)


class _PFECore(nn.Module):
    def __init__(self, c, r=4, use_a=True, use_b=True, use_fuse=True):
        super().__init__()
        self.use_a = use_a
        self.use_b = use_b
        self.use_fuse = use_fuse
        mid = max(c // r, 16)
        g = _groups(c)

        if use_a:
            self.branch_a = nn.Sequential(
                nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),
                nn.Conv2d(c, c, 1, 1, 0, bias=False),
                nn.GroupNorm(g, c),
                nn.SiLU(inplace=True),
            )
        if use_b:
            self.branch_b = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c, mid, 1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, c, 1, bias=False),
                nn.Sigmoid(),
            )
        if use_fuse:
            in_ch = c * int(use_a) + c * int(use_b)
            self.fuse = nn.Sequential(
                nn.Conv2d(in_ch, c, 1, bias=False),
                nn.GroupNorm(g, c),
                nn.SiLU(inplace=True),
            )

    def forward(self, x):
        feats = []
        if self.use_a:
            feats.append(self.branch_a(x))
        if self.use_b:
            feats.append(x * self.branch_b(x))
        if self.use_fuse:
            return self.fuse(torch.cat(feats, dim=1))
        return feats[0]


class PFEBranchAOnly(nn.Module):
    def __init__(self, c1, c2=None, r=4):
        super().__init__()
        self.core = _PFECore(c1, r=r, use_a=True, use_b=False, use_fuse=False)
        self.alpha = nn.Parameter(torch.zeros(1))
        self._enhanced = None

    def forward(self, x):
        enhanced = self.core(x)
        if self.training:
            self._enhanced = enhanced
        return x + self.alpha * enhanced


class PFEBranchBOnly(nn.Module):
    def __init__(self, c1, c2=None, r=4):
        super().__init__()
        self.core = _PFECore(c1, r=r, use_a=False, use_b=True, use_fuse=False)
        self.alpha = nn.Parameter(torch.zeros(1))
        self._enhanced = None

    def forward(self, x):
        enhanced = self.core(x)
        if self.training:
            self._enhanced = enhanced
        return x + self.alpha * enhanced


class PFENoAlpha(nn.Module):
    def __init__(self, c1, c2=None, r=4):
        super().__init__()
        self.core = _PFECore(c1, r=r, use_a=True, use_b=True, use_fuse=True)
        self._enhanced = None

    def forward(self, x):
        enhanced = self.core(x)
        if self.training:
            self._enhanced = enhanced
        return x + enhanced


class PFEFixedAlpha(nn.Module):
    def __init__(self, c1, c2=None, fixed_alpha=1.0, r=4):
        super().__init__()
        self.core = _PFECore(c1, r=r, use_a=True, use_b=True, use_fuse=True)
        self.register_buffer("fixed_alpha", torch.tensor(float(fixed_alpha)))
        self._enhanced = None

    def forward(self, x):
        enhanced = self.core(x)
        if self.training:
            self._enhanced = enhanced
        return x + self.fixed_alpha * enhanced


class PFEPositiveAlpha(nn.Module):
    def __init__(self, c1, c2=None, r=4):
        super().__init__()
        self.core = _PFECore(c1, r=r, use_a=True, use_b=True, use_fuse=True)
        self.alpha_raw = nn.Parameter(torch.tensor([-6.0]))
        self._enhanced = None

    @property
    def alpha(self):
        return F.softplus(self.alpha_raw)

    def forward(self, x):
        enhanced = self.core(x)
        if self.training:
            self._enhanced = enhanced
        return x + self.alpha * enhanced


class GenericResidualBlock(nn.Module):
    def __init__(self, c1, c2=None, expansion=1.75):
        super().__init__()
        mid = max(16, int(round(c1 * float(expansion))))
        self.block = nn.Sequential(
            nn.Conv2d(c1, mid, 1, bias=False),
            nn.GroupNorm(_groups(mid), mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, 3, 1, 1, groups=mid, bias=False),
            nn.GroupNorm(_groups(mid), mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c1, 1, bias=False),
            nn.GroupNorm(_groups(c1), c1),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return x + self.block(x)


class ScalarResidualBlock(GenericResidualBlock):
    def __init__(self, c1, c2=None, expansion=1.75):
        super().__init__(c1, c2=c2, expansion=expansion)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.alpha * self.block(x)
