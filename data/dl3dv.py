"""Read the official DL3DV benchmark's Nerfstudio images and cameras directly.

No converted copy of the dataset is needed. Camera matrices in transforms.json
are OpenGL camera-to-world matrices; AIMS uses OpenCV.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from utils.camera import preprocess_poses


def validate_dl3dv_benchmark(root, image_subdir="images_4"):
    """Use the official scene list, never silently evaluate a partial download."""
    root = Path(root)
    if image_subdir not in {"images", "images_2", "images_4", "images_8"}:
        raise ValueError(f"Unsupported DL3DV image directory: {image_subdir}")
    metadata = root / "benchmark-meta.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"DL3DV benchmark scene list is missing: {metadata}")
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    scenes = [row.get("hash", "").strip() for row in rows]
    if (
        not scenes
        or len(set(scenes)) != len(scenes)
        or any(re.fullmatch(r"[0-9a-f]{64}", scene) is None for scene in scenes)
    ):
        raise ValueError(f"Invalid or duplicate scene hashes in {metadata}")
    missing = []
    for scene in scenes:
        folder = root / scene / "nerfstudio"
        for path, present in (
            (folder / "transforms.json", (folder / "transforms.json").is_file()),
            (folder / image_subdir, (folder / image_subdir).is_dir()),
        ):
            if not present:
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            f"Incomplete DL3DV benchmark: {len(missing)} missing camera files/image directories. "
            f"First missing path: {missing[0]}. Download the images as well as transforms.json; "
            f"the image filter is '*/nerfstudio/{image_subdir}/*'."
        )
    return sorted(scenes)


class DL3DV(Dataset):
    """Deterministic capped frame pools for the shared held-out comparison protocol."""

    split = "benchmark"

    def __init__(
        self,
        root,
        view_cap=104,
        image_size=256,
        patch_size=8,
        scene_scale_factor=1.35,
        image_subdir="images_4",
    ):
        if min(view_cap, image_size, patch_size) < 1 or image_size % patch_size:
            raise ValueError(
                "View cap/image/patch sizes must be positive; image size must divide into patches"
            )
        if not np.isfinite(scene_scale_factor) or scene_scale_factor <= 0:
            raise ValueError("scene_scale_factor must be positive and finite")
        self.root = str(Path(root).resolve())
        self.view_cap = int(view_cap)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.scene_scale_factor = float(scene_scale_factor)
        self.image_subdir = image_subdir
        self.scenes = validate_dl3dv_benchmark(self.root, image_subdir)

    def __len__(self):
        return len(self.scenes)

    @staticmethod
    def _frame_name(frame):
        # The JSON refers to images/, even when only images_4/ was downloaded.
        return Path(str(frame["file_path"]).replace("\\", "/")).name

    @classmethod
    def _frame_sort_key(cls, frame):
        name = cls._frame_name(frame)
        match = re.fullmatch(r"(.*?)(\d+)", Path(name).stem)
        return (match[1], int(match[2]), name) if match else (Path(name).stem, -1, name)

    def _load_image(self, path, metadata, frame, undistortion_maps):
        def value(key, default=None):
            return frame.get(key, metadata.get(key, default))

        with Image.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        reference = np.array([value("w"), value("h")], dtype=np.float64)
        intrinsics = np.array(
            [value("fl_x"), value("fl_y"), value("cx"), value("cy")], dtype=np.float64
        )
        if (
            not np.isfinite(reference).all()
            or (reference <= 0).any()
            or not np.isfinite(intrinsics).all()
            or (intrinsics[:2] <= 0).any()
        ):
            raise ValueError(f"Invalid DL3DV camera intrinsics: {path}")
        # JSON w/h and intrinsics usually describe 4K; use the actual image size
        # rather than assuming the downsample factor or landscape orientation.
        intrinsics *= np.array([width / reference[0], height / reference[1]] * 2)
        model = str(value("camera_model", "OPENCV"))
        if model not in {"OPENCV", "PINHOLE"}:
            raise ValueError(f"Unsupported DL3DV camera model {model!r}: {path}")
        distortion = np.array(
            [value(key, 0.0) for key in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")],
            dtype=np.float64,
        )
        if not np.isfinite(distortion).all():
            raise ValueError(f"Non-finite DL3DV lens distortion: {path}")
        if np.any(distortion):
            try:
                import cv2
            except ImportError as error:
                raise RuntimeError(
                    "Install opencv-python-headless to undistort DL3DV images."
                ) from error
            key = (width, height, tuple(intrinsics), tuple(distortion))
            if key not in undistortion_maps:
                fx, fy, cx, cy = intrinsics
                matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
                adjusted, _ = cv2.getOptimalNewCameraMatrix(
                    matrix, distortion, (width, height), 0, (width, height)
                )
                map_x, map_y = cv2.initUndistortRectifyMap(
                    matrix, distortion, None, adjusted, (width, height), cv2.CV_32FC1
                )
                undistortion_maps[key] = (map_x, map_y, adjusted)
            map_x, map_y, adjusted = undistortion_maps[key]
            image = Image.fromarray(cv2.remap(np.asarray(image), map_x, map_y, cv2.INTER_LINEAR))
            intrinsics = adjusted[[0, 1, 0, 1], [0, 1, 2, 2]].copy()

        scale = self.image_size / min(width, height)
        resized_width, resized_height = [
            max(self.image_size, round(size * scale / self.patch_size) * self.patch_size)
            for size in (width, height)
        ]
        image = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
        intrinsics *= np.array([resized_width / width, resized_height / height] * 2)
        left = (resized_width - self.image_size) // 2
        top = (resized_height - self.image_size) // 2
        image = image.crop((left, top, left + self.image_size, top + self.image_size))
        intrinsics[2:] -= [left, top]
        pixels = (
            torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1).contiguous() / 255
        )
        return pixels, torch.from_numpy(intrinsics.astype(np.float32))

    def _load_camera_data(self, index):
        scene = self.scenes[int(index)]
        folder = Path(self.root) / scene / "nerfstudio"
        metadata = json.loads((folder / "transforms.json").read_text(encoding="utf-8"))
        frames = sorted(metadata["frames"], key=self._frame_sort_key)
        if not frames:
            raise ValueError(f"DL3DV scene has no camera frames: {scene}")
        names = [self._frame_name(frame) for frame in frames]
        if len({Path(name).stem for name in names}) != len(names):
            raise ValueError(f"Duplicate DL3DV frame IDs: {scene}")
        # Validate the full scene before sampling: missing images must not change
        # the pool or quietly turn a benchmark into a smaller/easier subset.
        missing = [name for name in names if not (folder / self.image_subdir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"DL3DV scene {scene}: {len(missing)} missing images in "
                f"{folder / self.image_subdir}; first: {missing[0]}"
            )
        selected = (
            list(range(len(frames)))
            if len(frames) <= self.view_cap
            else np.rint(np.linspace(0, len(frames) - 1, self.view_cap)).astype(int).tolist()
        )
        poses, frame_ids = [], []
        for position in selected:
            frame = frames[position]
            pose = np.asarray(frame["transform_matrix"], dtype=np.float32)
            if (
                pose.shape != (4, 4)
                or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3)
            ):
                raise ValueError(f"Invalid DL3DV camera pose: {scene}/{names[position]}")
            pose = pose.copy()
            pose[:3, 1:3] *= -1  # OpenGL -> OpenCV camera axes; keep world coordinates.
            # applied_transform records a world transform already applied by
            # Nerfstudio. Applying it here again would transform the scene twice.
            poses.append(torch.from_numpy(pose))
            frame_ids.append(Path(names[position]).stem)
        raw = torch.stack(poses)
        normalized = preprocess_poses(raw, scene_scale_factor=self.scene_scale_factor)
        if not torch.isfinite(normalized).all():
            raise ValueError(f"Pose normalization became non-finite for DL3DV scene {scene}")
        item = {"scene": scene, "frames": frame_ids, "c2w": normalized}
        return item, folder, metadata, [frames[i] for i in selected]

    def __getitem__(self, index):
        item, folder, metadata, frames = self._load_camera_data(index)
        images, intrinsics, undistortion_maps = [], [], {}
        for frame in frames:
            image, intrinsic = self._load_image(
                folder / self.image_subdir / self._frame_name(frame),
                metadata,
                frame,
                undistortion_maps,
            )
            images.append(image)
            intrinsics.append(intrinsic)
        return dict(item, image=torch.stack(images), fxfycxcy=torch.stack(intrinsics))
