"""Evaluate AIMS or time encoding and single-view rendering."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from data.dl3dv import DL3DV
from data.re10k import RealEstate10K
from data.scannet import ScanNet
from model.loss import lpips_vgg
from model.view_sampling import held_out_views
from PIL import Image
from tqdm import tqdm
from utils.checkpoint import load_aims
from utils.metrics import psnr, ssim
from utils.misc import (
    DEFAULT_CONFIG,
    autocast,
    dataset_args,
    read_config,
    select_views,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["re10k", "scannet", "dl3dv"], default="re10k")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, help="Default: outputs/<dataset>/<mode>")
    parser.add_argument("--max_scenes", type=int, help="Default: all scenes, or 5 for timing")
    parser.add_argument(
        "--save_images", action="store_true", help="Write prediction and target PNGs"
    )
    parser.add_argument("--skip_lpips", action="store_true", help="Compute PSNR and SSIM only")
    parser.add_argument(
        "--benchmark", action="store_true", help="Measure latency instead of quality"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--precision", choices=["bf16", "fp32"], help="Default: bf16 on CUDA, fp32 on CPU"
    )
    args = parser.parse_args()
    if args.max_scenes is not None and args.max_scenes <= 0:
        parser.error("--max_scenes must be positive")
    if args.benchmark and args.save_images:
        parser.error("Use --save_images in evaluation mode")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for a small test.")
    args.precision = args.precision or ("bf16" if args.device == "cuda" else "fp32")
    return args


def make_dataset(root, name, config):
    opts = dataset_args(config, name)
    if name == "re10k":
        return RealEstate10K(root, split="test", **opts)
    if name == "scannet":
        return ScanNet(root, **opts)
    return DL3DV(root, image_subdir=config["data"]["dl3dv_image_subdir"], **opts)


def save_images(directory, prediction, target):
    directory.mkdir(parents=True, exist_ok=True)
    for label, images in (("render", prediction), ("target", target)):
        for index, image in enumerate(images):
            pixels = (image.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
            Image.fromarray(pixels.cpu().numpy()).save(directory / f"{label}_{index:02d}.png")


def measure(operation, device, warmup=3, repeats=10):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        operation()
    durations = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        operation()
        sync()
        durations.append((time.perf_counter() - start) * 1000)
    return statistics.mean(durations)


class Inference:
    """Share camera selection and reporting between quality and timing runs."""

    def __init__(self, args, config):
        self.args = args
        self.settings = config["evaluation"]
        self.device = torch.device(args.device)
        self.model = load_aims(config, args.checkpoint).to(self.device)
        self.dataset = make_dataset(args.data_root, args.dataset, config)
        self.mode = "timing" if args.benchmark else "evaluation"
        self.perceptual = None if args.benchmark or args.skip_lpips else lpips_vgg(self.device)
        self.output = args.output_dir or Path("outputs") / args.dataset / self.mode
        self.output.mkdir(parents=True, exist_ok=True)

    def evaluate(self):
        """Score every held-out target in dataset order."""
        indices = range(len(self.dataset))[: self.args.max_scenes]
        return self.run_scenes(indices, self.score_scene)

    def score_scene(self, index, sources, groups, target):
        truth = target["image"]
        with autocast(self.device, self.args.precision):
            tokens = self.model.encode_scene(sources, groups)
            rendered = self.model.decode(
                tokens,
                target["c2w"][None],
                target["fxfycxcy"][None],
                truth.shape[-2:],
                self.settings["target_chunk_size"],
            )
        prediction = rendered[0].float().clamp(0, 1)
        scores = {"psnr": psnr(prediction, truth).item(), "ssim": ssim(prediction, truth).item()}
        if self.perceptual is not None:
            distances = self.perceptual(truth, prediction, normalize=True)
            scores["lpips"] = distances.double().mean().item()
        if self.args.save_images:
            save_images(self.output / "images" / f"{index:06d}", prediction, truth)
        return scores

    def benchmark(self):
        """Time one middle held-out target per scene on a fixed random subset."""
        indices = list(range(len(self.dataset)))
        random.Random(42).shuffle(indices)
        limit = self.args.max_scenes or 5
        return self.run_scenes(indices[:limit], self.time_scene, single_target=True)

    def time_scene(self, _index, sources, groups, target):
        """Keep data transfer, source selection and quality metrics outside timing."""
        poses = target["c2w"][None]
        intrinsics = target["fxfycxcy"][None]
        size = target["image"].shape[-2:]

        def encode():
            return self.model.encode_scene(sources, groups)

        with autocast(self.device, self.args.precision):
            encoding = measure(encode, self.device)
            tokens = encode()
            rendering = measure(
                lambda: self.model.decode(tokens, poses, intrinsics, size), self.device
            )
        return {"encode_ms_per_scene": encoding, "render_ms_per_view": rendering}

    def prepare_scene(self, index, item, single_target):
        """Reserve targets before grouping. Report original frame IDs in the JSONL."""
        frames = item["frames"]
        sources, targets = held_out_views(len(frames), self.settings["num_targets"])
        if single_target:
            targets = [targets[len(targets) // 2]]
        inputs = [select_views(item, sources, self.device)]
        target = select_views(item, targets, self.device)
        groups = self.model.select_groups(inputs)
        record = {
            "scene": item["scene"],
            "index": index,
            "target_frames": [frames[i] for i in targets],
            "groups": [[frames[sources[j]] for j in group] for group in groups[0].tolist()],
        }
        return record, inputs, groups, target

    def run_scenes(self, indices, operation, *, single_target=False):
        """Write one record per scene and average scores over the measured targets."""
        counts = {"scenes": 0, "targets": 0, "skipped": 0}
        sums = {}
        with (self.output / "per_scene.jsonl").open("w", encoding="utf-8") as records:
            for index in tqdm(indices, desc=self.mode):
                item = self.dataset[index]
                if len(item["frames"]) < 3:
                    counts["skipped"] += 1
                    record = {"scene": item["scene"], "skipped": "fewer than three views"}
                else:
                    record, inputs, groups, target = self.prepare_scene(index, item, single_target)
                    values = operation(index, inputs, groups, target)
                    record.update(values)
                    n = len(record["target_frames"])
                    counts["scenes"] += 1
                    counts["targets"] += n
                    for key, value in values.items():
                        sums[key] = sums.get(key, 0.0) + value * n
                print(json.dumps(record, allow_nan=False), file=records, flush=True)

        if not counts["targets"]:
            raise RuntimeError("No eligible scenes. Each needs two source frames and one target.")
        means = {key: value / counts["targets"] for key, value in sums.items()}
        return {**counts, **means}

    def write_summary(self, results):
        summary = {
            "mode": self.mode,
            "dataset": self.args.dataset,
            "checkpoint": self.args.checkpoint.name,
            "precision": self.args.precision,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda"
            else "cpu",
            "sampling": self.model.sampling,
            "num_group_tokens": len(self.model.integrator.group_tokens),
            "view_cap": self.dataset.view_cap,
            "requested_targets": self.settings["num_targets"],
            **results,
        }
        write_json(self.output / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        print(f"Saved results in {self.output}")


@torch.inference_mode()
def main():
    args = parse_args()
    config = read_config(args.config)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = args.precision == "bf16"
    torch.backends.cudnn.allow_tf32 = args.precision == "bf16"
    run = Inference(args, config)
    sampling = run.model.sampling
    print(
        f"{run.mode}: {args.dataset}, G={sampling['num_anchors']}, "
        f"K={sampling['num_neighbors']}, L={len(run.model.integrator.group_tokens)}"
    )
    results = run.benchmark() if args.benchmark else run.evaluate()
    run.write_summary(results)


if __name__ == "__main__":
    main()
