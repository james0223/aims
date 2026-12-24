"""Anchor-Integrated Multi-View Synthesis."""

import torch
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn
from torch.utils.checkpoint import checkpoint
from utils.camera import compute_rays

from .transformer import TransformerBlock, init_weights, initialize_blocks
from .view_group_encoder import ViewGroupEncoder
from .view_sampling import group_views


def patchify(channels, patch, dim):
    module = nn.Sequential(
        Rearrange("b v c (h p) (w q) -> (b v) (h w) (p q c)", p=patch, q=patch),
        nn.Linear(channels * patch**2, dim, bias=False),
    )
    module.apply(init_weights)
    return module


def plucker_rays(c2w, intrinsics, height, width):
    origins, directions = compute_rays(c2w, intrinsics, height, width)
    return torch.cat((torch.cross(origins, directions, dim=2), directions), dim=2)


class AIMS(nn.Module):
    """Encode a list of variable-length scenes and render arbitrary posed targets."""

    def __init__(self, config):
        super().__init__()
        cfg = config["model"]
        self.sampling = config["sampling"].copy()
        self.patch = cfg["patch_size"]
        self.checkpointing = cfg["gradient_checkpointing"]
        dim = cfg["dim"]
        # Keep the original parameter names for strict loading of released weights.
        self.image_tokenizer = patchify(9, self.patch, dim)
        self.target_pose_tokenizer = patchify(6, self.patch, dim)
        self.image_token_decoder = nn.Sequential(
            nn.LayerNorm(dim, bias=False),
            nn.Linear(dim, 3 * self.patch**2, bias=False),
            nn.Sigmoid(),
        )
        self.image_token_decoder.apply(init_weights)
        self.integrator = ViewGroupEncoder(cfg)
        self.transformer_decoder = nn.ModuleList(
            TransformerBlock(dim, cfg["head_dim"]) for _ in range(cfg["decoder_layers"])
        )
        initialize_blocks(self.transformer_decoder)
        self.transformer_input_layernorm_decoder = nn.LayerNorm(dim, bias=False)

    def select_groups(self, scenes):
        return [group_views(scene["c2w"], **self.sampling) for scene in scenes]

    def _tokenize(self, scene, indices):
        """Only tokenize each selected image once, including overlapping groups."""
        unique, inverse = torch.unique(indices.flatten(), sorted=True, return_inverse=True)
        images = scene["image"][unique][None]
        rays = plucker_rays(
            scene["c2w"][unique][None], scene["fxfycxcy"][unique][None], *images.shape[-2:]
        )
        patches = self.image_tokenizer(torch.cat((images * 2.0 - 1.0, rays), dim=2))
        return patches[inverse].reshape(*indices.shape, *patches.shape[1:])

    def encode_scene(self, scenes, groups=None):
        """Return [B, G * L, D]. Optional precomputed groups separate sampling from timing."""
        if groups is None:
            groups = self.select_groups(scenes)
        features = [self._tokenize(scene, ids) for scene, ids in zip(scenes, groups, strict=True)]
        return self.integrator(torch.stack(features))

    def decode(self, tokens, c2w, intrinsics, image_size, chunk_size=1):
        """Render [B, T, 3, H, W] from target cameras alone, reusing the scene tokens."""
        height, width = image_size
        rays = plucker_rays(c2w, intrinsics, height, width)
        batch = len(tokens)
        outputs = []
        for target in rays.split(chunk_size, dim=1):
            count = target.shape[1]
            query = self.target_pose_tokenizer(target)
            context = repeat(tokens, "b s d -> (b v) s d", v=count)
            x = self.transformer_input_layernorm_decoder(torch.cat((query, context), dim=1))
            for block in self.transformer_decoder:
                if self.training and self.checkpointing:
                    x = checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
            rgb = self.image_token_decoder(x[:, : query.shape[1]])
            outputs.append(
                rearrange(
                    rgb,
                    "(b v) (h w) (p q c) -> b v c (h p) (w q)",
                    b=batch,
                    v=count,
                    h=height // self.patch,
                    w=width // self.patch,
                    p=self.patch,
                    q=self.patch,
                    c=3,
                )
            )
        return torch.cat(outputs, dim=1)

    def forward(self, scenes, c2w, intrinsics, image_size, chunk_size=1):
        tokens = self.encode_scene(scenes)
        return self.decode(tokens, c2w, intrinsics, image_size, chunk_size)
