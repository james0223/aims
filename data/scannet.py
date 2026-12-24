"""ScanNet RGB frames with color intrinsics and matching camera poses."""

import os
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from utils.camera import preprocess_poses, resize_crop


def discover_scenes(root: str) -> list[str]:
    """Return sorted scene ids under ``root`` carrying color/pose/intrinsic."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"ScanNet root not found: {root}")
    scenes = [
        name
        for name in sorted(os.listdir(root))
        if all(
            os.path.isdir(os.path.join(root, name, sub)) for sub in ("color", "pose", "intrinsic")
        )
    ]
    if not scenes:
        raise RuntimeError(f"No valid ScanNet scenes found under {root}")
    return scenes


def numeric_stem_key(stem: str) -> tuple[int, Any]:
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def uniform_indices(length: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        raise ValueError("length and count must both be positive")
    if length <= count:
        return list(range(length))
    return np.rint(np.linspace(0, length - 1, count)).astype(np.int64).tolist()


class ScanNet(Dataset):
    """Load all ScanNet views to a cap without dropping short scenes."""

    def __init__(
        self,
        root: str,
        view_cap: int,
        image_size: int,
        patch_size: int,
        scene_scale_factor: float,
    ) -> None:
        super().__init__()
        if image_size % patch_size:
            raise ValueError(
                f"image_size={image_size} must be divisible by patch_size={patch_size}"
            )
        self.root = os.path.abspath(root)
        self.view_cap = int(view_cap)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        scenes = discover_scenes(self.root)
        self.scene_scale_factor = float(scene_scale_factor)
        self.scene_frames: dict[str, list[tuple[str, str]]] = {}
        self.scene_intrinsics: dict[str, np.ndarray] = {}
        usable: list[str] = []

        for scene in scenes:
            color_dir = os.path.join(self.root, scene, "color")
            pose_dir = os.path.join(self.root, scene, "pose")
            intrinsic_path = os.path.join(self.root, scene, "intrinsic", "intrinsic_color.txt")
            if not (
                os.path.isdir(color_dir)
                and os.path.isdir(pose_dir)
                and os.path.isfile(intrinsic_path)
            ):
                continue
            colors: dict[str, str] = {}
            for filename in os.listdir(color_dir):
                stem, extension = os.path.splitext(filename)
                if extension.lower() in {".png", ".jpg", ".jpeg"}:
                    colors[stem] = os.path.join(color_dir, filename)
            pose_stems = {
                os.path.splitext(filename)[0]
                for filename in os.listdir(pose_dir)
                if filename.lower().endswith(".txt")
            }
            common = sorted(set(colors) & pose_stems, key=numeric_stem_key)
            if not common:
                continue
            selected = uniform_indices(len(common), self.view_cap)
            chosen = [common[index] for index in selected]
            matrix = np.loadtxt(intrinsic_path, dtype=np.float64)
            if matrix.shape[0] < 2 or matrix.shape[1] < 3:
                continue
            self.scene_frames[scene] = [(stem, colors[stem]) for stem in chosen]
            self.scene_intrinsics[scene] = np.array(
                [matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]],
                dtype=np.float64,
            )
            usable.append(scene)

        dropped = len(scenes) - len(usable)
        if dropped:
            print(f"[data] ScanNet: ignored {dropped} scene(s) with no valid views")
        self.scenes = usable
        if not self.scenes:
            raise RuntimeError(f"No usable ScanNet scenes in {self.root}")

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> dict[str, Any]:
        scene = self.scenes[int(index)]
        intrinsic = self.scene_intrinsics[scene]
        images, intrinsics, poses, stems = [], [], [], []
        for stem, image_path in self.scene_frames[scene]:
            with Image.open(image_path) as source:
                image, adjusted = resize_crop(source, intrinsic, self.image_size, self.patch_size)
            pose_path = os.path.join(self.root, scene, "pose", f"{stem}.txt")
            pose = torch.from_numpy(np.loadtxt(pose_path, dtype=np.float32))
            if pose.shape != (4, 4) or not torch.isfinite(pose).all():
                raise ValueError(f"Invalid ScanNet pose: {pose_path}")
            images.append(image)
            intrinsics.append(adjusted)
            poses.append(pose)
            stems.append(stem)
        c2w = preprocess_poses(torch.stack(poses), scene_scale_factor=self.scene_scale_factor)
        if not torch.isfinite(c2w).all():
            raise ValueError(f"Pose normalization became non-finite for {scene}")
        return {
            "scene": scene,
            "frames": stems,
            "image": torch.stack(images),
            "fxfycxcy": torch.stack(intrinsics),
            "c2w": c2w,
        }
