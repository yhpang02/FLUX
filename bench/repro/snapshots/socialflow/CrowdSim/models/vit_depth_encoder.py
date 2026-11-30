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

"""DINOv2 ViT-S depth encoder — trainable backbone + projection.

Aligned with FLUX: Depth ViT-S is **trainable** (not frozen), because depth
has no large-scale pre-training dataset like ImageNet for RGB.  The backbone
adapts to the depth modality during training.

Key differences from ViTRGBEncoder:
  - freeze=False (trainable backbone, FLUX-aligned)
  - Input preprocessing: depth (B, D, D) → resize 224 → replicate 3 channels
  - DINOv2 expects 3-channel input (patch_embed Conv2d(in_chans=3))

Usage
-----
    encoder = ViTDepthEncoder(feature_dim=384, freeze=False, depth_size=224)
    tokens = encoder(depth)  # (B, 256, feature_dim)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTDepthEncoder(nn.Module):
    """DINOv2 ViT-S depth encoder — trainable backbone + projection.

    Parameters
    ----------
    feature_dim : int
        Output dimension of each projected patch token.
    freeze : bool
        If True, freeze the ViT backbone.  Default False (trainable, FLUX-aligned).
    depth_size : int
        Input depth image size (e.g. 64).  Will be resized to 224×224 internally.
    model_name : str
        DINOv2 model name for torch.hub.load.
    """

    def __init__(
        self,
        feature_dim: int = 384,
        freeze: bool = False,
        depth_size: int = 224,
        model_name: str = "dinov2_vits14",
    ) -> None:
        super().__init__()

        self.depth_size = depth_size
        self.vit_input_size = 224  # DINOv2 patch_size=14, 224/14=16 patches

        # Load pre-trained DINOv2 ViT-S (shares hub cache with RGB encoder)
        self.vit = torch.hub.load(
            "facebookresearch/dinov2", model_name, trust_repo=True,
        )
        self.vit_embed_dim = self.vit.embed_dim  # 384

        # Freeze or trainable
        self.freeze = freeze
        if freeze:
            for param in self.vit.parameters():
                param.requires_grad_(False)
            self.vit.eval()

        # ImageNet normalization (DINOv2 pretrained on ImageNet)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        # Trainable projection: 384 → feature_dim
        self.projection = nn.Linear(self.vit_embed_dim, feature_dim)
        self.projection_norm = nn.LayerNorm(feature_dim)

    def _preprocess(self, depth: torch.Tensor) -> torch.Tensor:
        """Preprocess depth: resize → replicate 3ch → normalize.

        Input:  (B, D, D) or (B, 1, D, D) float32 [0, 1]
        Output: (B, 3, 224, 224) float32 (ImageNet normalized)
        """
        # Ensure (B, 1, D, D)
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)  # (B, 1, D, D)

        # Resize to 224×224
        if depth.shape[-1] != self.vit_input_size:
            depth = F.interpolate(
                depth, size=(self.vit_input_size, self.vit_input_size),
                mode="bilinear", align_corners=False,
            )  # (B, 1, 224, 224)

        # Replicate to 3 channels (DINOv2 expects 3-channel input)
        depth = depth.expand(-1, 3, -1, -1).contiguous()  # (B, 3, 224, 224)

        # ImageNet normalize
        return (depth - self.mean) / self.std

    def extract_spatial_features(self, depth: torch.Tensor) -> torch.Tensor:
        """Return projected spatial patch tokens ``(B, 256, feature_dim)``."""
        raw_tokens = self._extract_patch_features(depth)
        return self.projection_norm(self.projection(raw_tokens))

    def _extract_patch_features(self, depth: torch.Tensor) -> torch.Tensor:
        """Validate normalized depth and return raw DINO patch embeddings."""
        if not depth.is_floating_point():
            raise TypeError(
                "Depth must be normalized floating point data in [0,1], "
                f"got {depth.dtype}"
            )
        depth = depth.float()
        if depth.numel() and (depth.min().item() < -1e-4 or depth.max().item() > 1.0001):
            raise ValueError("Depth input must be normalized to [0,1]")
        depth = self._preprocess(depth)

        if self.freeze:
            self.vit.eval()
            with torch.no_grad():
                feats = self.vit.get_intermediate_layers(
                    depth, n=1, reshape=False, return_class_token=False,
                )
        else:
            feats = self.vit.get_intermediate_layers(
                depth, n=1, reshape=False, return_class_token=False,
            )
        return feats[0]

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """Return projected spatial ViT tokens.

        Parameters
        ----------
        depth : (B, D, D) or (B, 1, D, D) float32 in [0, 1]

        Returns
        -------
        features : (B, 256, feature_dim)
        """
        return self.extract_spatial_features(depth)
