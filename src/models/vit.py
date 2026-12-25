"""Vision Transformers (Dosovitskiy et al., 2021), from scratch or pretrained.

The transformer comes from ``timm``; this wrapper adds stage access, attention rollout and the
input adapter. A ViT has no built-in rotation symmetry: learned position embeddings tie each token
to a fixed place in the image.
"""

from __future__ import annotations

from typing import Any, Sequence

import timm
import torch
from timm.models.vision_transformer import VisionTransformer
from torch import Tensor

from src.models.base import RotationClassifier, record
from src.models.norms import token_norm


class ViTClassifier(RotationClassifier):
    """timm ViT behind the common classifier interface."""

    family = "vit"
    # The class token is read out after the last block, so the patch tokens that block RETURNS get no
    # gradient. Grad-CAM therefore uses the tokens that ENTER the last block.
    cam_stage = "cam_tokens"

    def __init__(self, cfg: Any, norm_cfg: Any, num_classes: int, input_size: int,
                 mean: Sequence[float], std: Sequence[float]) -> None:
        if cfg.pretrained:
            vit = timm.create_model(cfg.timm_name, pretrained=cfg.download_weights, num_classes=num_classes,
                                    img_size=input_size, drop_path_rate=cfg.drop_path, proj_drop_rate=cfg.dropout)
            if cfg.input_norm == "pretrained":
                # Checkpoints differ: many ViTs use 0.5/0.5 rather than the usual ImageNet statistics.
                mean, std = vit.pretrained_cfg["mean"], vit.pretrained_cfg["std"]
        else:
            vit = VisionTransformer(
                img_size=input_size, patch_size=cfg.patch_size, num_classes=num_classes, embed_dim=cfg.dim,
                depth=cfg.depth, num_heads=cfg.heads, mlp_ratio=cfg.mlp_ratio, pos_embed=cfg.pos_embed,
                drop_path_rate=cfg.drop_path, proj_drop_rate=cfg.dropout, norm_layer=token_norm(norm_cfg))
        super().__init__(input_size, mean, std)
        self.vit = vit
        self.grid = input_size // vit.patch_embed.patch_size[0]
        depth = len(vit.blocks)
        # Thirds of the network, so stage names mean "early / middle / late" for every family.
        self.stage_after_block = {max(1, round(depth * i / 3)) - 1: f"stage{i}" for i in (1, 2, 3)}

    def _run(self, x: Tensor, stages: dict[str, Tensor] | None) -> Tensor:
        vit = self.vit
        tokens = vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(x))))
        record(stages, "stem", tokens)
        for i, block in enumerate(vit.blocks):
            if i == len(vit.blocks) - 1:
                record(stages, "cam_tokens", tokens)
            tokens = block(tokens)
            if i in self.stage_after_block:
                record(stages, self.stage_after_block[i], tokens)
        tokens = vit.norm(tokens)
        record(stages, "pooled", vit.forward_head(tokens, pre_logits=True))
        return vit.forward_head(tokens)

    def spatial_map(self, stage: str, activation: Tensor) -> Tensor:
        """Drop the class token and arrange patch tokens as a ``(B, D, h, w)`` map."""
        patches = activation[:, self.vit.num_prefix_tokens:]
        return patches.transpose(1, 2).reshape(len(activation), -1, self.grid, self.grid)

    def invariant_vectors(self, stages: dict[str, Tensor]) -> dict[str, Tensor]:
        """Besides pooled features and logits, track the class token at every depth."""
        cls_tokens = {f"cls_{name}": stages[name][:, 0] for name in ("stage1", "stage2", "stage3")}
        return {**cls_tokens, **super().invariant_vectors(stages)}

    @torch.no_grad()
    def attention_rollout(self, x: Tensor) -> Tensor:
        """Attention rollout (Abnar & Zuidema, 2020): how much each patch feeds the class token.

        Averages heads, adds the identity for the residual path, and multiplies layer by layer.
        Returns a ``(B, h, w)`` map.
        """
        attention: list[Tensor] = []
        # Fused attention never materializes the weights; the explicit path sends them through attn_drop.
        layers = [block.attn for block in self.vit.blocks]
        fused = [layer.fused_attn for layer in layers]
        hooks = [layer.attn_drop.register_forward_hook(lambda _m, _i, out: attention.append(out)) for layer in layers]
        try:
            for layer in layers:
                layer.fused_attn = False
            self(x)
        finally:
            for layer, flag, hook in zip(layers, fused, hooks):
                layer.fused_attn = flag
                hook.remove()
        tokens = attention[0].shape[-1]
        identity = torch.eye(tokens, device=x.device)
        rollout = identity.expand(len(x), -1, -1)
        for weights in attention:
            layer_map = 0.5 * weights.float().mean(dim=1) + 0.5 * identity
            rollout = layer_map @ rollout
        prefix = self.vit.num_prefix_tokens
        return rollout[:, 0, prefix:].reshape(len(x), self.grid, self.grid)
