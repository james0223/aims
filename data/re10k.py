"""RealEstate10K in the packed pixelSplat format. No frame extraction required."""

import json
import math
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from utils.camera import preprocess_poses, resize_crop


class RealEstate10K(Dataset):
    def __init__(self, root, split, view_cap, image_size, patch_size, scene_scale_factor):
        self.directory = Path(root) / split
        self.view_cap = view_cap
        self.image_size = image_size
        self.patch_size = patch_size
        self.scene_scale_factor = scene_scale_factor
        self.index = json.loads((self.directory / "index.json").read_text(encoding="utf-8"))
        if not isinstance(self.index, dict) or not self.index:
            raise ValueError(f"Expected a nonempty scene-to-shard index in {self.directory}")
        self.scenes = list(self.index)
        shards = defaultdict(list)
        for i, name in enumerate(self.index.values()):
            shards[name].append(i)
        self.shards = list(shards.values())
        self.cache_name = None
        self.cache = {}

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        scene = self.scenes[index]
        name = self.index[scene]
        if self.cache_name != name:
            examples = torch.load(self.directory / name, map_location="cpu", weights_only=True)
            self.cache = {str(example["key"]): example for example in examples}
            self.cache_name = name
        record = self.cache[scene]
        cameras = torch.as_tensor(record["cameras"], dtype=torch.float32)
        encoded = record["images"]
        if (
            cameras.ndim != 2
            or cameras.shape[1] < 18
            or len(cameras) != len(encoded)
            or not len(encoded)
        ):
            raise ValueError(f"Invalid cameras or images for {scene}")
        n = len(encoded)
        selected = np.rint(np.linspace(0, n - 1, min(n, self.view_cap))).astype(int).tolist()
        cameras = cameras[selected]
        w2c = torch.eye(4, dtype=torch.float32).repeat(len(selected), 1, 1)
        w2c[:, :3, :] = cameras[:, 6:18].reshape(-1, 3, 4)
        poses = preprocess_poses(torch.linalg.inv(w2c), self.scene_scale_factor)
        if not torch.isfinite(poses).all():
            raise ValueError(f"Non-finite camera pose in {scene}")

        images, intrinsics = [], []
        for frame, camera in zip(selected, cameras, strict=True):
            data = encoded[frame]
            raw = data.numpy().tobytes() if torch.is_tensor(data) else bytes(data)
            with Image.open(BytesIO(raw)) as source:
                intrinsic = camera[:4].numpy().astype(np.float64) * np.array(source.size * 2)
                rgb, adjusted = resize_crop(source, intrinsic, self.image_size, self.patch_size)
            images.append(rgb)
            intrinsics.append(adjusted)
        return {
            "scene": scene,
            "frames": [str(i) for i in selected],
            "image": torch.stack(images),
            "fxfycxcy": torch.stack(intrinsics),
            "c2w": poses,
        }


class ShardSampler(Sampler):
    """Shuffle shards and the scenes within them. Pad only the training split."""

    def __init__(self, dataset, train, seed, rank=0, world_size=1):
        self.dataset = dataset
        self.train = train
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def __len__(self):
        remaining = len(self.dataset) - (0 if self.train else self.rank)
        return max(0, math.ceil(remaining / self.world_size))

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)

        def order(length):
            if self.train:
                return torch.randperm(length, generator=generator).tolist()
            return range(length)

        indices = []
        for i in order(len(self.dataset.shards)):
            shard = self.dataset.shards[i]
            indices.extend(shard[j] for j in order(len(shard)))
        if self.train:
            padding = len(self) * self.world_size - len(indices)
            indices.extend((indices * math.ceil(padding / len(indices)))[:padding])
        yield from indices[self.rank :: self.world_size]
