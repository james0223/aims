"""Shared configuration, device and data helpers."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "aims_re10k.yaml"
FIELDS = ("image", "fxfycxcy", "c2w")


def read_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    model = config["model"]
    for name in (
        "dim",
        "head_dim",
        "encoder_layers",
        "decoder_layers",
        "num_group_tokens",
        "group_chunk_size",
        "image_size",
        "patch_size",
    ):
        if not isinstance(model[name], int) or model[name] < 1:
            raise ValueError(f"model.{name} must be a positive integer")
    if model["image_size"] % model["patch_size"] or model["dim"] % model["head_dim"]:
        raise ValueError("Incompatible image/patch size or embedding/head dimensions")
    if config["sampling"]["num_neighbors"] < 0 or config["sampling"]["num_anchors"] < 1:
        raise ValueError("G must be positive and K must be nonnegative")
    for name in ("training", "evaluation"):
        if min(config[name]["num_targets"], config[name]["target_chunk_size"]) <= 0:
            raise ValueError("Both target counts and chunk sizes must be positive")
    if any(value < 3 for value in config["data"]["view_cap"].values()):
        raise ValueError("View caps must allow two sources and one target")
    if config["data"]["scene_scale_factor"] <= 0:
        raise ValueError("Scene scale must be positive")
    return config


def dataset_args(config, dataset):
    return dict(
        image_size=config["model"]["image_size"],
        patch_size=config["model"]["patch_size"],
        scene_scale_factor=config["data"]["scene_scale_factor"],
        view_cap=config["data"]["view_cap"][dataset],
    )


def select_views(scene, indices, device):
    return {key: scene[key][indices].to(device) for key in FIELDS}


def autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requires a compatible GPU. Use --precision fp32.")
    return torch.autocast("cuda", dtype=torch.bfloat16)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
