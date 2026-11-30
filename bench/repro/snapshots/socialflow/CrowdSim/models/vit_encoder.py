# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DINOv2 ViT-S RGB encoder — frozen backbone + trainable projection.

Aligned with FLUX's approach: pre-trained ViT-S (22M params) provides strong
visual features without training from scratch.  The backbone is frozen so it
adds only ~1 GB activation memory at minibatch=256 (no gradients, no optimizer
states).  Only the projection layer (Linear 384→feature_dim + LayerNorm) is
trainable, keeping the policy lightweight.

Usage
-----
    encoder = ViTRGBEncoder(feature_dim=384, freeze=True)
    tokens = encoder(rgb)  # (B, 256, feature_dim)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ViTRGBEncoder(nn.Module):
    """DINOv2 ViT-S frozen backbone + trainable projection.

    Parameters
    ----------
    feature_dim : int
        Output dimension of each projected patch token.
    freeze : bool
        If True, freeze the ViT backbone (no gradients).  Only the projection
        layer is trainable.  This matches FLUX's design.
    model_name : str
        DINOv2 model name for ``torch.hub.load``.  Default ``dinov2_vits14``
        (ViT-S, 22M params, patch_size=14, embed_dim=384).
    """

    def __init__(
        self,
        feature_dim: int = 384,
        freeze: bool = True,
        model_name: str = "dinov2_vits14",
    ) -> None:
        super().__init__()

        # Load pre-trained DINOv2 ViT-S from torch.hub
        self.vit = torch.hub.load(
            "facebookresearch/dinov2", model_name, trust_repo=True,
        )
        self.vit_embed_dim = self.vit.embed_dim  # 384 for ViT-S

        # Freeze backbone
        self.freeze = freeze
        if freeze:
            for param in self.vit.parameters():
                param.requires_grad_(False)
            self.vit.eval()

        # ImageNet normalization (ViT pretrained on ImageNet)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        # Trainable projection: 384 → feature_dim
        self.projection = nn.Linear(self.vit_embed_dim, feature_dim)
        self.projection_norm = nn.LayerNorm(feature_dim)

    def _normalize(self, rgb: torch.Tensor) -> torch.Tensor:
        """ImageNet normalize: (rgb - mean) / std.  Input rgb ∈ [0, 1]."""
        return (rgb - self.mean) / self.std

    def extract_spatial_features(self, rgb: torch.Tensor) -> torch.Tensor:
        """Return projected spatial patch tokens ``(B, 256, feature_dim)``.

        Input normalization is deliberately enforced here so training and
        online inference cannot silently use uint8 [0,255] vs float [0,1].
        """
        raw_tokens = self._extract_patch_features(rgb)
        return self.projection_norm(self.projection(raw_tokens))

    def _extract_patch_features(self, rgb: torch.Tensor) -> torch.Tensor:
        """Normalize RGB and return raw DINO patch embeddings."""
        if rgb.dtype == torch.uint8:
            rgb = rgb.float().div(255.0)
        elif not rgb.is_floating_point():
            raise TypeError(f"RGB must be uint8 or floating point, got {rgb.dtype}")
        else:
            rgb = rgb.float()
            if rgb.numel() and (rgb.min().item() < -1e-4 or rgb.max().item() > 1.0001):
                raise ValueError("Floating-point RGB input must be in [0,1]")
        rgb = self._normalize(rgb)
        # Force eval mode on ViT even when parent module is in train mode
        # (flow.train() / model.train() would otherwise re-activate any
        # dropout/stochastic-depth in the backbone).
        if self.freeze:
            self.vit.eval()
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            feats = self.vit.get_intermediate_layers(
                rgb, n=1, reshape=False, return_class_token=False,
            )
        return feats[0]

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Return projected spatial ViT tokens.

        Parameters
        ----------
        rgb : (B, 3, 224, 224) float32 in [0, 1]

        Returns
        -------
        features : (B, 256, feature_dim)
        """
        return self.extract_spatial_features(rgb)
