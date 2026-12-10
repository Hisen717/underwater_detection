"""
PFE-Module: Physics-informed Feature Enhancement
Dual-branch design inspired by dark-channel prior / spatial-frequency decomposition.

Branch A – Spatial edge path:
    Depthwise 3×3  →  Pointwise 1×1  →  BN  →  SiLU
    (lightweight, preserves local edge structure)

Branch B – Global attention path (simulates underwater dehazing):
    GAP  →  Conv1×1 (reduce)  →  SiLU  →  Conv1×1 (restore)  →  Sigmoid
    Produces channel-wise weights ∈ (0,1) that suppress background haze channels.

Fusion:
    Concat(A, B) → Conv1×1 → BN → SiLU

Safe residual blending (prevents negative optimisation):
    Output = Input + α × Fused
    α  is a learnable nn.Parameter initialised to 0, so the module starts as
    identity and the network gradually decides how much enhancement to apply.

Interface: PFEModule(c1, c2=None, r=4)
    c1  – input / output channels (from parse_model)
    c2  – ignored (same-channel module); kept for ultralytics base_modules compat
    r   – channel reduction ratio for attention branch
"""
import torch
import torch.nn as nn


class PFEModule(nn.Module):

    def __init__(self, c1, c2=None, r=4):
        super().__init__()
        c = c1                          # in == out channels
        mid = max(c // r, 16)

        # ── Branch A: lightweight spatial edge extraction ──────────────────
        self.branch_a = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),   # depthwise 3×3
            nn.Conv2d(c, c, 1, 1, 0, bias=False),              # pointwise 1×1
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

        # ── Branch B: global channel attention (dehazing proxy) ───────────
        self.branch_b = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                             # (B,C,1,1)
            nn.Conv2d(c, mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c, 1, bias=False),
            nn.Sigmoid(),                                        # ∈ (0,1)
        )

        # ── Fusion: merge both branches ────────────────────────────────────
        self.fuse = nn.Sequential(
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

        # ── Learnable blending weight – init 0 → identity at start ────────
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        feat_a = self.branch_a(x)                       # spatial edges
        attn   = self.branch_b(x)                       # channel weights (B,C,1,1)
        feat_b = x * attn                               # attended features
        enhanced = self.fuse(torch.cat([feat_a, feat_b], dim=1))
        return x + self.alpha * enhanced                # safe residual blend
