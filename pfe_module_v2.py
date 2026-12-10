"""
PFE-Module v2 (Neck placement edition)
Changes vs v1:
  - BatchNorm2d → GroupNorm(8, c)  : batch-size independent, stable at batch=16
  - Designed for Neck placement     : features here are already multi-scale fused,
                                      so the dual-branch "edge + attention" acts on
                                      richer semantics with better gradient flow.

Interface: PFEModule(c1, c2=None, r=4)
    c1 – input/output channels (from parse_model)
    c2 – ignored (same-channel module); kept for ultralytics base_modules compat
    r  – channel reduction ratio for attention branch
"""
import torch
import torch.nn as nn


class PFEModule(nn.Module):

    def __init__(self, c1, c2=None, r=4):
        super().__init__()
        c   = c1
        mid = max(c // r, 16)
        g   = min(8, c)           # GroupNorm groups – never more than channels

        # ── Branch A: lightweight spatial edge extraction ──────────────────
        self.branch_a = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),   # depthwise 3×3
            nn.Conv2d(c, c, 1, 1, 0, bias=False),              # pointwise 1×1
            nn.GroupNorm(g, c),
            nn.SiLU(inplace=True),
        )

        # ── Branch B: global channel attention (dehazing proxy) ───────────
        self.branch_b = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c, 1, bias=False),
            nn.Sigmoid(),
        )

        # ── Fusion ─────────────────────────────────────────────────────────
        self.fuse = nn.Sequential(
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.GroupNorm(g, c),
            nn.SiLU(inplace=True),
        )

        # ── Learnable blending weight – init 0 → identity at start ────────
        self.alpha = nn.Parameter(torch.zeros(1))
        # Storage for Feature Contrast Loss (set in forward, read by trainer callback)
        self._enhanced = None

    def forward(self, x):
        feat_a   = self.branch_a(x)
        attn     = self.branch_b(x)
        feat_b   = x * attn
        enhanced = self.fuse(torch.cat([feat_a, feat_b], dim=1))
        if self.training:                  # only during training, not val/inference
            self._enhanced = enhanced      # expose for FeatureContrastLoss callback
        return x + self.alpha * enhanced
