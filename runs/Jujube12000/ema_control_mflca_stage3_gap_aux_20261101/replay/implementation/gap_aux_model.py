"""Independent Stage3 GAP auxiliary control; imports the mainline read-only."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.models.mobilevit_xxs_dfn import MFFMobileVitBlock, MobileViTXXSDFN


class Stage3GAPAuxiliaryHead(nn.Module):
    """Conv1x1 C->48, GAP, Linear48->64, LayerNorm, SiLU, Linear64->K."""

    def __init__(self, in_channels: int, num_classes: int,
                 reduced_channels: int = 48, projection_dim: int = 64) -> None:
        super().__init__()
        if min(in_channels, num_classes, reduced_channels, projection_dim) < 1:
            raise ValueError("All GAP auxiliary dimensions must be positive")
        self.reduce = nn.Conv2d(in_channels, reduced_channels, 1, bias=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.project = nn.Sequential(
            nn.Linear(reduced_channels, projection_dim, bias=True),
            nn.LayerNorm(projection_dim),
            nn.SiLU(inplace=True),
        )
        self.classifier = nn.Linear(projection_dim, num_classes, bias=True)
        # Match the initializer families used by the formal RCAux head.
        nn.init.kaiming_normal_(self.reduce.weight, mode="fan_out")
        nn.init.zeros_(self.reduce.bias)
        nn.init.trunc_normal_(self.project[0].weight, std=0.02)
        nn.init.zeros_(self.project[0].bias)
        nn.init.ones_(self.project[1].weight)
        nn.init.zeros_(self.project[1].bias)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 4:
            raise ValueError("Stage3 GAP auxiliary head expects a BCHW tensor")
        pooled = self.pool(self.reduce(features)).flatten(1)
        return {"auxiliary_logits": self.classifier(self.project(pooled))}


class MobileViTXXSEmaMflcaStage3GAPAux(MobileViTXXSDFN):
    """MFLCA main path plus a removable plain local Stage3 auxiliary head.

    ``return_rcaux`` is only a compatibility route for the existing engine.
    This class contains no codewords, assignment scores, or residual encoder.
    EMA is applied by the original trainer, not by this model.
    """

    def __init__(self, num_classes: int, pretrained: bool = False,
                 dropout: float = 0.0, reduced_channels: int = 48,
                 projection_dim: int = 64, **kwargs: Any) -> None:
        if str(kwargs.get("mff_variant", "default")).lower() not in {"default", "mff"}:
            raise ValueError("Stage3 GAP control requires the default MFF block")
        if not kwargs.get("use_mff", True) or not kwargs.get("use_stage3_mff", True):
            raise ValueError("Stage3 GAP control requires Stage3 MFF")
        super().__init__(num_classes=num_classes, pretrained=pretrained,
                         dropout=dropout, **kwargs)
        blocks = [b for b in self.backbone.stages[3]
                  if isinstance(b, MFFMobileVitBlock)]
        if len(blocks) != 1:
            raise RuntimeError(f"Expected one Stage3 MFF block, found {len(blocks)}")
        # A non-registering reference preserves the backbone's state_dict names.
        object.__setattr__(self, "gap_aux_block", blocks[0])
        channels = int(blocks[0].block.conv_1x1.out_channels)
        self.gap_aux_head: Stage3GAPAuxiliaryHead | None = Stage3GAPAuxiliaryHead(
            channels, int(num_classes), int(reduced_channels), int(projection_dim)
        )
        self.inference_auxiliary_stripped = False

    def prepare_for_inference(self) -> MobileViTXXSEmaMflcaStage3GAPAux:
        self.gap_aux_head = None
        self.gap_aux_block.capture_relations = False
        self.gap_aux_block.last_local_feat = None
        self.gap_aux_block.last_global_feat = None
        self.inference_auxiliary_stripped = True
        return self

    def _forward_gap_aux(self, inputs: torch.Tensor):
        if self.gap_aux_head is None:
            raise RuntimeError("Stage3 GAP auxiliary head was stripped for inference")
        self.gap_aux_block.capture_relations = True
        try:
            features = self.forward_features(inputs)
            local = self.gap_aux_block.last_local_feat
            if local is None:
                raise RuntimeError("Stage3 local feature capture failed")
            logits = self.classifier(self.dropout(features))
            state = self.gap_aux_head(local)  # Deliberately no detach.
        finally:
            self.gap_aux_block.capture_relations = False
            self.gap_aux_block.last_local_feat = None
            self.gap_aux_block.last_global_feat = None
        return logits, state

    def forward(self, inputs: torch.Tensor, return_features: bool = False,
                return_aux: bool = False, return_rcaux: bool = False,
                return_gap_aux: bool = False):
        if return_aux:
            raise ValueError("Use return_gap_aux; Stage4 global auxiliary head is absent")
        if return_features and (return_rcaux or return_gap_aux):
            raise ValueError("return_features and auxiliary state are exclusive")
        if return_rcaux or return_gap_aux:
            return self._forward_gap_aux(inputs)
        return super().forward(inputs, return_features=return_features)
