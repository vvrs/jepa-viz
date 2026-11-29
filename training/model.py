"""Nano I-JEPA: the same three networks as facebookresearch/ijepa, at a size a browser can show cell by cell.

The forward pass here is the contract for `src/model/jepa.ts`. Change one and the parity test fails.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
LN_EPS = 1e-6


@dataclass
class Config:
    image_size: int = 64
    patch_size: int = 8
    enc_dim: int = 48
    enc_depth: int = 3
    enc_heads: int = 3
    pred_dim: int = 24
    pred_depth: int = 2
    pred_heads: int = 3
    mlp_ratio: int = 4

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid**2

    def to_dict(self) -> dict:
        return asdict(self)


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding, [grid*grid, dim]. Half the channels encode the row, half the column."""

    def one_axis(d: int, pos: np.ndarray) -> np.ndarray:
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    ys, xs = np.meshgrid(np.arange(grid, dtype=np.float64), np.arange(grid, dtype=np.float64), indexing="ij")
    emb = np.concatenate([one_axis(dim // 2, ys), one_axis(dim // 2, xs)], axis=1)
    return torch.from_numpy(emb).float()


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        # qkv output channel = (q|k|v) * C + head * head_dim + a
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LN_EPS)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=LN_EPS)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


def take(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Keep the tokens listed in idx. x: [B, N, D], idx: [B, K] -> [B, K, D]."""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def init_weights(module: nn.Module, depth_scaled: list[Block]) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    for i, blk in enumerate(depth_scaled):
        blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (i + 1)))
        blk.fc2.weight.data.div_(math.sqrt(2.0 * (i + 1)))


class Encoder(nn.Module):
    """ViT without a class token. The context encoder and the target encoder are both this."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, cfg.enc_dim, cfg.patch_size, cfg.patch_size)
        self.register_buffer("pos_embed", sincos_2d(cfg.enc_dim, cfg.grid), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg.enc_dim, cfg.enc_heads, cfg.mlp_ratio) for _ in range(cfg.enc_depth)])
        self.norm = nn.LayerNorm(cfg.enc_dim, eps=LN_EPS)
        init_weights(self, list(self.blocks))

    def forward(self, img: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        x = self.patch_embed(img).flatten(2).transpose(1, 2) + self.pos_embed
        if keep is not None:
            x = take(x, keep)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class Predictor(nn.Module):
    """Narrow ViT that fills in the target block's embeddings from the context embeddings."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.embed = nn.Linear(cfg.enc_dim, cfg.pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.pred_dim))
        self.register_buffer("pos_embed", sincos_2d(cfg.pred_dim, cfg.grid), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg.pred_dim, cfg.pred_heads, cfg.mlp_ratio) for _ in range(cfg.pred_depth)])
        self.norm = nn.LayerNorm(cfg.pred_dim, eps=LN_EPS)
        self.proj = nn.Linear(cfg.pred_dim, cfg.enc_dim)
        init_weights(self, list(self.blocks))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
        """ctx: [B, Nc, enc_dim]; ctx_idx: [B, Nc]; tgt_idx: [B, Nt] -> predictions [B, Nt, enc_dim]."""
        B, n_ctx, _ = ctx.shape
        pos = self.pos_embed.unsqueeze(0).expand(B, -1, -1)
        x = self.embed(ctx) + take(pos, ctx_idx)
        x = torch.cat([x, self.mask_token + take(pos, tgt_idx)], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x)[:, n_ctx:])


def target_embeddings(target_encoder: Encoder, img: torch.Tensor) -> torch.Tensor:
    """What the predictor is trained to match: target-encoder output, layer-normalised without learned scale."""
    h = target_encoder(img)
    return F.layer_norm(h, (h.size(-1),))
