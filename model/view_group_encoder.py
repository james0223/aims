"""Integrate local groups into a fixed number of scene tokens."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .transformer import TransformerBlock, init_weights, initialize_blocks


class ViewGroupEncoder(nn.Module):
    """Apply a shared transformer to each group of K + 1 views."""

    def __init__(self, cfg):
        super().__init__()
        dim = cfg["dim"]
        self.group_chunk_size = cfg["group_chunk_size"]
        self.gradient_checkpointing = cfg["gradient_checkpointing"]
        self.group_tokens = nn.Parameter(torch.empty(cfg["num_group_tokens"], dim))
        self.self_blocks = nn.ModuleList(
            TransformerBlock(dim, cfg["head_dim"]) for _ in range(cfg["encoder_layers"])
        )
        self.output_norm = nn.LayerNorm(dim, bias=False)
        self.apply(init_weights)
        initialize_blocks(self.self_blocks)
        nn.init.trunc_normal_(self.group_tokens, std=0.02)

    def _transform(self, tokens):
        for block in self.self_blocks:
            tokens = block(tokens)
        return tokens

    def forward(self, features):
        """Map [B, G, K + 1, P, D] patches to [B, G * L, D] scene tokens."""
        batch, groups, _, _, dim = features.shape
        context = features.flatten(2, 3)
        latents = self.group_tokens.to(context)[None, None].expand(batch, groups, -1, -1)
        length = self.group_tokens.size(0)
        outputs = []
        for start in range(0, groups, self.group_chunk_size):
            section = slice(start, start + self.group_chunk_size)
            tokens = torch.cat((latents[:, section], context[:, section]), dim=2).flatten(0, 1)
            if self.training and self.gradient_checkpointing:
                tokens = checkpoint(self._transform, tokens, use_reentrant=False)
            else:
                tokens = self._transform(tokens)
            encoded = self.output_norm(tokens[:, :length])
            outputs.append(encoded.reshape(batch, -1, length, dim))
        return torch.cat(outputs, dim=1).flatten(1, 2)
