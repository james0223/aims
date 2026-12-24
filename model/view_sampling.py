"""Deterministic pose-space farthest point sampling and local groups."""

from collections.abc import Sequence

import torch
from torch import Tensor


def pairwise_pose_components(c2w: Tensor) -> tuple[Tensor, Tensor]:
    """Return pairwise center distances and SO(3) angles in float64."""
    if c2w.ndim != 3 or tuple(c2w.shape[-2:]) != (4, 4):
        raise ValueError(f"c2w must have shape [V,4,4], got {tuple(c2w.shape)}")
    pose = c2w.detach().to(device="cpu", dtype=torch.float64)
    centers = pose[:, :3, 3]
    translation = torch.cdist(centers, centers)
    # cdist's matrix-multiply path can give identical centers a tiny distance.
    same_center = (centers[:, None] == centers[None, :]).all(dim=-1)
    translation.masked_fill_(same_center, 0.0)

    rotation = pose[:, :3, :3]
    relative = rotation.transpose(1, 2)[:, None] @ rotation[None, :]
    trace = relative.diagonal(dim1=-2, dim2=-1).sum(-1)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    angle = torch.acos(cosine)
    # Float32 input rotations need not satisfy R.T @ R == I exactly. Identical
    # stored rotations must nevertheless have zero separation (no tolerance
    # that would intentionally merge genuinely different nearby cameras).
    same_rotation = (rotation[:, None] == rotation[None, :]).all(dim=-1).all(dim=-1)
    angle.masked_fill_(same_rotation, 0.0)
    return translation, angle


def pairwise_pose_distance(
    c2w: Tensor,
    translation_weight: float,
    rotation_weight: float,
) -> Tensor:
    """Pairwise SE(3)-style distance for one scene, computed in float64."""
    if translation_weight < 0 or rotation_weight < 0:
        raise ValueError("pose-distance weights must be non-negative")
    translation, angle = pairwise_pose_components(c2w)
    distance_sq = (
        float(translation_weight) * translation.square() + float(rotation_weight) * angle.square()
    )
    return distance_sq.clamp_min(0.0).sqrt()


def _stable_argmin(values: Tensor) -> int:
    minimum = values.min()
    tied = torch.nonzero(
        torch.isclose(values, minimum, rtol=1e-10, atol=1e-12),
        as_tuple=False,
    ).flatten()
    return int(tied.min().item())


def _stable_argmax(values: Tensor) -> int:
    maximum = values.max()
    tied = torch.nonzero(
        torch.isclose(values, maximum, rtol=1e-10, atol=1e-12),
        as_tuple=False,
    ).flatten()
    return int(tied.min().item())


def cycle_view_indices(indices: Sequence[int], count: int) -> list[int]:
    """Fill slots by cycling an ordered, nonempty list of original indices."""
    if not indices or count <= 0:
        raise ValueError("Cycling requires available view indices and a positive count")
    return [indices[index % len(indices)] for index in range(count)]


def group_views(
    c2w: Tensor,
    num_anchors: int,
    num_neighbors: int,
    translation_weight: float = 1.0,
    rotation_weight: float = 0.25,
) -> Tensor:
    """Return [G, K + 1] indices. Each row starts with the anchor.

    Initialize with the pose medoid. When no distinct pose remains, repeat
    selected anchors. Fill short neighborhoods in nearest-first order.
    """
    n = len(c2w)
    if n < 1 or num_anchors < 1 or num_neighbors < 0:
        raise ValueError("Expected at least one source, G >= 1 and K >= 0")
    dist = pairwise_pose_distance(c2w, translation_weight, rotation_weight)
    anchors = [_stable_argmin(dist.sum(dim=1))]
    nearest = dist[anchors[0]].clone()
    while len(anchors) < min(n, num_anchors):
        scores = nearest.clone()
        scores[anchors] = -torch.inf
        if float(scores.max()) <= 0:
            break
        scores[scores <= 0] = -torch.inf
        index = _stable_argmax(scores)
        anchors.append(index)
        nearest = torch.minimum(nearest, dist[index])
    groups = []
    for anchor in cycle_view_indices(anchors, num_anchors):
        ordered = torch.argsort(dist[anchor], stable=True).tolist()
        members = [anchor] + [i for i in ordered if i != anchor]
        groups.append(cycle_view_indices(members, num_neighbors + 1))
    return torch.tensor(groups, dtype=torch.long, device=c2w.device)


def held_out_views(n: int, num_targets: int):
    """Reserve uniform targets before source selection, leaving at least two sources."""
    if n < 3 or num_targets < 1:
        raise ValueError("Evaluation needs at least three views and one target")
    count = min(num_targets, n - 2)
    targets = [n // 2] if count == 1 else [round(i * (n - 1) / (count - 1)) for i in range(count)]
    sources = [i for i in range(n) if i not in targets]
    return sources, targets
