"""FLUX/NavDP-compatible temporal RGBD backbone.

The module intentionally preserves FLUX's pretrained backbone geometry:

* eight RGB frames, one current depth frame;
* 2304 ViT-S/14 patch tokens (8*256 RGB + 256 depth);
* 128 learned aggregation queries at width 384;
* two-layer, eight-head Transformer decoder aggregation.

The complete backbone is frozen, matching FLUX's effective inference and
post-training behaviour: RGB ViT, depth ViT, and token aggregator all run in
evaluation mode under ``no_grad``.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

import torch
import torch.nn as nn

from CrowdSim.utils.vision import resize_with_letterbox


class LearnablePositionalEncoding(nn.Module):
    """Embedding-table positional encoding with FLUX-compatible state keys."""

    def __init__(self, embed_dim: int, max_len: int) -> None:
        super().__init__()
        self.max_len = int(max_len)
        self.position_embedding = nn.Embedding(self.max_len, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        if length > self.max_len:
            raise ValueError(
                f"Sequence length {length} exceeds positional capacity {self.max_len}"
            )
        positions = torch.arange(length, device=x.device).unsqueeze(0)
        return self.position_embedding(positions).expand(x.shape[0], -1, -1)


class NavDPRGBDBackbone(nn.Module):
    """Exact-shape FLUX RGBD memory encoder with corrected trainability."""

    memory_size = 8
    patch_grid = 16
    patches_per_frame = patch_grid * patch_grid
    output_tokens = memory_size * 16
    token_dim = 384

    def __init__(
        self,
        image_size: int = 224,
        *,
        depth_max_range: float = 5.0,
        vit_factory: Callable[[], nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.depth_max_range = float(depth_max_range)
        if self.depth_max_range <= 0.0:
            raise ValueError("depth_max_range must be positive")
        if vit_factory is None:
            vit_factory = self._flux_vit_factory
        self.rgb_model = vit_factory()
        self.depth_model = vit_factory()
        self.former_query = LearnablePositionalEncoding(
            self.token_dim, self.output_tokens
        )
        self.former_pe = LearnablePositionalEncoding(
            self.token_dim, (self.memory_size + 1) * self.patches_per_frame
        )
        self.former_net = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                self.token_dim,
                8,
                dim_feedforward=2048,
                dropout=0.1,
                batch_first=True,
            ),
            2,
        )
        self.project_layer = nn.Linear(self.token_dim, self.token_dim)
        self.register_buffer(
            "preprocess_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()
        self.register_buffer(
            "preprocess_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1),
            persistent=False,
        )

    @staticmethod
    def _flux_vit_factory() -> nn.Module:
        """Construct the exact DINO implementation vendored by official FLUX."""
        project_root = Path(__file__).resolve().parents[2]
        flux_baseline = project_root / "FLUX" / "baselines" / "flux"
        if not (flux_baseline / "depth_anything").is_dir():
            raise FileNotFoundError(
                "Official FLUX source is required at FLUX/baselines/flux. "
                "Clone Zeying-Gong/FLUX into the project root first."
            )
        baseline_text = str(flux_baseline)
        if baseline_text not in sys.path:
            sys.path.insert(0, baseline_text)
        # Import the ViT directly.  Going through DepthAnythingV2's depth head
        # would pull in torchvision/OpenCV modules that FLUX never uses in this
        # policy backbone.
        from depth_anything.depth_anything_v2.dinov2 import DINOv2

        return DINOv2(model_name="vits").float()

    def train(self, mode: bool = True):
        # Parent policies call ``train()`` every epoch.  Keep the frozen FLUX
        # backbone deterministic (no dropout/stochastic depth) regardless.
        super().train(False)
        return self

    @staticmethod
    def _normalize_rgb(rgb: torch.Tensor) -> torch.Tensor:
        if rgb.dtype == torch.uint8:
            return rgb.float().div(255.0)
        if not rgb.is_floating_point():
            raise TypeError(f"RGB history must be uint8 or float, got {rgb.dtype}")
        rgb = rgb.float()
        if rgb.numel() and (rgb.min().item() < -1e-4 or rgb.max().item() > 1.0001):
            raise ValueError("Floating-point RGB history must be in [0,1]")
        return rgb.clamp(0.0, 1.0)

    @staticmethod
    def _validate_depth(depth: torch.Tensor) -> torch.Tensor:
        if not depth.is_floating_point():
            raise TypeError(f"Depth must be normalized float [0,1], got {depth.dtype}")
        depth = depth.float()
        # The dataset contract is validated once when it is loaded.  Avoid
        # min().item()/max().item() here: each call synchronizes CPU and GPU in
        # the hottest part of training.
        return depth.clamp(0.0, 1.0)

    def _prepare_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.dim() != 5:
            raise ValueError(
                "NavDP requires RGB history [B,8,3,H,W] or [B,8,H,W,3], "
                f"got {tuple(rgb.shape)}"
            )
        if rgb.shape[-1] == 3:
            rgb = rgb.permute(0, 1, 4, 2, 3).contiguous()
        if rgb.shape[1] != self.memory_size or rgb.shape[2] != 3:
            raise ValueError(
                f"NavDP requires exactly 8 RGB frames, got {tuple(rgb.shape)}"
            )
        rgb = self._normalize_rgb(rgb)
        batch, steps = rgb.shape[:2]
        rgb = rgb.reshape(batch * steps, 3, rgb.shape[-2], rgb.shape[-1])
        if rgb.shape[-2:] != (self.image_size, self.image_size):
            rgb = resize_with_letterbox(rgb, self.image_size)
        rgb = rgb.reshape(batch, steps, 3, self.image_size, self.image_size)
        # Official FLUX server converts decoded RGB images to OpenCV BGR
        # before feeding the policy.  Keep that checkpoint-facing convention
        # local to this backbone; legacy CFM spatial-token RGB stays RGB.
        rgb = rgb[:, :, [2, 1, 0]]
        return (rgb - self.preprocess_mean) / self.preprocess_std

    def _prepare_depth(self, depth: torch.Tensor) -> torch.Tensor:
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        elif depth.dim() == 4 and depth.shape[-1] == 1:
            depth = depth.permute(0, 3, 1, 2).contiguous()
        if depth.dim() != 4 or depth.shape[1] != 1:
            raise ValueError(
                f"NavDP requires current depth [B,H,W] or [B,1,H,W], got {tuple(depth.shape)}"
            )
        depth = self._validate_depth(depth)
        # CrowdSim stores normalized depth, whereas FLUX was trained on metric
        # depth with invalid/too-near/too-far pixels set to zero.  A normalized
        # value at the sensor ceiling includes sky/no-hit pixels, so treat it
        # as invalid before converting the remaining samples to metres.
        invalid = (depth >= 1.0 - 1.0e-6) | (
            depth * self.depth_max_range < 0.1
        )
        depth = depth * self.depth_max_range
        depth = depth.masked_fill(invalid, 0.0)
        if depth.shape[-2:] != (self.image_size, self.image_size):
            depth = resize_with_letterbox(depth, self.image_size)
        # FLUX repeats normalized depth to three channels and does not apply
        # RGB ImageNet statistics to the depth modality.
        return depth.expand(-1, 3, -1, -1).contiguous()

    @staticmethod
    def _patch_tokens(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
        tokens = model.get_intermediate_layers(
            images, n=1, reshape=False, return_class_token=False
        )[0]
        if tokens.shape[1:] != (256, 384):
            raise ValueError(
                f"Expected ViT-S/14 tokens [*,256,384], got {tuple(tokens.shape)}"
            )
        return tokens

    @torch.no_grad()
    def forward(self, rgb_history: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        rgb = self._prepare_rgb(rgb_history)
        batch = rgb.shape[0]
        rgb_tokens = self._patch_tokens(
            self.rgb_model, rgb.flatten(0, 1)
        ).reshape(batch, self.memory_size * self.patches_per_frame, self.token_dim)

        depth_tokens = self._patch_tokens(
            self.depth_model, self._prepare_depth(depth)
        )
        memory = torch.cat((rgb_tokens, depth_tokens), dim=1)
        memory = memory + self.former_pe(memory)
        query_seed = memory.new_zeros(batch, self.output_tokens, self.token_dim)
        query = self.former_query(query_seed)
        return self.project_layer(self.former_net(query, memory))

    def load_flux_checkpoint(self, path: str | Path) -> dict[str, object]:
        """Strictly load the complete FLUX ``rgbd_encoder`` subtree."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload
        for container in ("state_dict", "model", "policy"):
            if isinstance(state, dict) and isinstance(state.get(container), dict):
                state = state[container]
                break
        if not isinstance(state, dict):
            raise ValueError(f"FLUX checkpoint {path} contains no state dict")

        expected = self.state_dict()
        selected: dict[str, torch.Tensor] = {}
        shape_errors: list[str] = []
        for source_key, value in state.items():
            if not isinstance(value, torch.Tensor):
                continue
            marker = "rgbd_encoder."
            position = source_key.find(marker)
            if position < 0:
                continue
            target_key = source_key[position + len(marker):]
            if target_key not in expected:
                continue
            if tuple(value.shape) != tuple(expected[target_key].shape):
                shape_errors.append(
                    f"{source_key}: checkpoint={tuple(value.shape)}, "
                    f"model={tuple(expected[target_key].shape)}"
                )
            else:
                selected[target_key] = value
        if shape_errors:
            raise ValueError("FLUX RGBD shape mismatch: " + "; ".join(shape_errors[:8]))

        required_prefixes = (
            "rgb_model.", "depth_model.", "former_query.", "former_pe.",
            "former_net.", "project_layer.",
        )
        missing_required = [
            key for key in expected
            if key.startswith(required_prefixes) and key not in selected
        ]
        if missing_required:
            raise ValueError(
                f"FLUX checkpoint {path} is missing required RGBD weights: "
                f"{missing_required[:12]}"
            )
        self.load_state_dict(selected, strict=False)
        return {
            "loaded": len(selected),
            "expected": len(expected),
            "coverage": len(selected) / max(len(expected), 1),
            "rgb_from_checkpoint": True,
        }
