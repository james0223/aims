"""LVSM transformer blocks using native PyTorch scaled dot-product attention."""

from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


def init_weights(module: nn.Module, std: float = 0.02) -> None:
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight.type_as(x)


class MLP(nn.Module):
    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4,
        bias: bool = False,
        dropout: float = 0.0,
        activation=nn.GELU,
        mlp_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        hidden_dim = mlp_dim if mlp_dim is not None else int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=bias),
            activation(),
            nn.Linear(hidden_dim, dim, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)


class SelfAttention(nn.Module):
    """Self-attention with optional QK RMSNorm, run through SDPA."""

    def __init__(
        self,
        dim: int,
        head_dim: int,
        qkv_bias: bool = False,
        fc_bias: bool = True,
        attn_dropout: float = 0.0,
        fc_dropout: float = 0.0,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        assert dim % head_dim == 0, f"dim {dim} not divisible by head_dim {head_dim}"
        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.attn_dropout = attn_dropout
        self.use_qk_norm = use_qk_norm

        self.to_qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.fc = nn.Linear(dim, dim, bias=fc_bias)
        self.attn_fc_dropout = nn.Dropout(fc_dropout)
        if use_qk_norm:
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        # SDPA wants [b, heads, len, head_dim]; xformers wanted [b, len, heads, head_dim].
        q, k, v = (rearrange(t, "b l (nh dh) -> b nh l dh", dh=self.head_dim) for t in (q, k, v))
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        x = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0
        )
        x = rearrange(x, "b nh l dh -> b l (nh dh)")
        return self.attn_fc_dropout(self.fc(x))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block, identical parameterization to the official one."""

    def __init__(
        self,
        dim: int,
        head_dim: int,
        ln_bias: bool = False,
        attn_qkv_bias: bool = False,
        attn_dropout: float = 0.0,
        attn_fc_bias: bool = False,
        attn_fc_dropout: float = 0.0,
        mlp_ratio: float = 4,
        mlp_bias: bool = False,
        mlp_dropout: float = 0.0,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, bias=ln_bias)
        self.attn = SelfAttention(
            dim=dim,
            head_dim=head_dim,
            qkv_bias=attn_qkv_bias,
            fc_bias=attn_fc_bias,
            attn_dropout=attn_dropout,
            fc_dropout=attn_fc_dropout,
            use_qk_norm=use_qk_norm,
        )
        self.norm2 = nn.LayerNorm(dim, bias=ln_bias)
        self.mlp = MLP(dim=dim, mlp_ratio=mlp_ratio, bias=mlp_bias, dropout=mlp_dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


def initialize_blocks(blocks):
    """Depth-dependent initialization used by both stacks."""
    for i, block in enumerate(blocks):
        std = 0.02 / (2 * (i + 1)) ** 0.5
        block.apply(lambda layer, scale=std: init_weights(layer, scale))
