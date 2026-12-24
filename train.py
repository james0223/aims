"""Train AIMS on RealEstate10K with one GPU or torchrun."""

import argparse
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from data.re10k import RealEstate10K, ShardSampler
from model.aims import AIMS
from model.loss import ReconstructionLoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.checkpoint import TrainingCheckpoints, initialize_from_lvsm, load_training_state
from utils.metrics import psnr
from utils.misc import (
    DEFAULT_CONFIG,
    FIELDS,
    autocast,
    dataset_args,
    read_config,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data_root", required=True, type=Path)
    parser.add_argument("--output_dir", default=Path("outputs/train"), type=Path)
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "--from_scratch", action="store_true", help="Randomly initialize and train all AIMS layers"
    )
    start.add_argument("--init_checkpoint", type=Path, help="Override the LVSM checkpoint path")
    start.add_argument("--resume", type=Path, help="Restore training mode and state from last.pt")
    parser.add_argument("--batch_size", type=int, help="Per GPU. Also caps validation batch size.")
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--wandb", action="store_true", help="Optional logging with an existing W&B login"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["bf16", "fp32"])
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. For small tests use --device cpu.")
    args.precision = args.precision or ("bf16" if args.device == "cuda" else "fp32")
    return args


def training_config(args, resume=None):
    config = read_config(args.config)
    settings = config["training"]
    scratch = settings.pop("from_scratch", {})
    if resume is not None:
        settings["init_checkpoint"] = resume["config"]["training"]["init_checkpoint"]
    elif args.from_scratch:
        settings["init_checkpoint"] = None
    elif args.init_checkpoint is not None:
        settings["init_checkpoint"] = str(args.init_checkpoint)
    if settings["init_checkpoint"] is None:
        settings.update(scratch)
    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size
        settings["val_batch_size"] = min(args.batch_size, settings["val_batch_size"])
    if args.workers is not None:
        config["data"]["workers"] = args.workers
    counts = ("epochs", "batch_size", "val_batch_size", "grad_accum_steps")
    if any(settings[key] < 1 for key in counts):
        raise ValueError("Epochs, batch sizes and accumulation must be positive")
    if config["data"]["workers"] < 0 or settings["lpips_weight"] < 0:
        raise ValueError("Workers and LPIPS weight must be nonnegative")
    config["runtime"] = {"precision": args.precision, "device": args.device}
    return config


def seed_training(seed, precision):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = precision == "bf16"
    torch.backends.cudnn.allow_tf32 = precision == "bf16"


def make_loader(root, config, train, rank, world_size):
    split = "train" if train else "test"
    ds = RealEstate10K(root, split, **dataset_args(config, "re10k"))
    settings = config["training"]
    sampler = ShardSampler(ds, train, settings["seed"], rank, world_size)
    workers = config["data"]["workers"]
    return DataLoader(
        ds,
        sampler=sampler,
        batch_size=settings["batch_size" if train else "val_batch_size"],
        num_workers=workers,
        prefetch_factor=1 if workers else None,
        collate_fn=list,
        generator=torch.Generator().manual_seed(settings["seed"] + rank),
    )


def render_batch(model, batch, device, settings):
    """Training and validation select targets from all views, including sources.

    Pad short sequences for batched decoding. A mask excludes repeated targets
    from the loss and validation score.
    """
    count = settings["num_targets"]
    scenes, targets, masks = [], [], []
    slots = torch.arange(count, device=device)
    for item in batch:
        scene = {key: item[key].to(device) for key in FIELDS}
        n = len(scene["image"])
        size = min(count, n)
        if model.training:
            ids = torch.randperm(n, device=device)[:size]
        else:
            ids = torch.linspace(0, n - 1, size, device=device).round().long()
        ids = ids[slots % size]
        targets.append({key: scene[key][ids] for key in FIELDS})
        scenes.append(scene)
        masks.append(slots < size)
    target = {key: torch.stack([x[key] for x in targets]) for key in FIELDS}
    mask = torch.stack(masks)
    render = model(
        scenes,
        target["c2w"],
        target["fxfycxcy"],
        target["image"].shape[-2:],
        settings["target_chunk_size"],
    )
    return render[mask], target["image"][mask]


def make_optimizer(model, settings, num_batches, device):
    """Use separate learning rates for encoder and decoder and skip decay on norms."""
    groups = []
    for encoder, lr in ((True, settings["encoder_lr"]), (False, settings["decoder_lr"])):
        for decay in (True, False):
            params = [
                p
                for name, p in model.named_parameters()
                if p.requires_grad
                and name.startswith(("integrator.", "image_tokenizer.")) == encoder
                and (p.ndim != 1) == decay
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": lr,
                        "weight_decay": settings["weight_decay"] if decay else 0.0,
                    }
                )
    opt = torch.optim.AdamW(groups, betas=tuple(settings["betas"]), fused=device.type == "cuda")
    total = settings["epochs"] * math.ceil(num_batches / settings["grad_accum_steps"])
    warmup, floor = settings["warmup_steps"], settings["min_lr_ratio"]

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, multiplier)


def epoch_mean(totals):
    # Match the reference validation score: mean of batch means across all ranks.
    if dist.is_initialized():
        dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()


class Trainer:
    """Train AIMS and validate the unwrapped model on each rank."""

    def __init__(self, args, device, rank, world_size):
        self.args = args
        resume = load_training_state(args.resume) if args.resume else None
        config = training_config(args, resume)
        self.config = config
        self.settings = config["training"]
        self.device = device
        self.primary = rank == 0
        seed_training(self.settings["seed"] + rank, args.precision)
        self.train_loader = make_loader(args.data_root, config, True, rank, world_size)
        self.val_loader = make_loader(args.data_root, config, False, rank, world_size)

        self.model = AIMS(config)
        weights = self.settings["init_checkpoint"]
        if weights is not None:
            if resume is None:
                initialize_from_lvsm(self.model, weights)
            self.model.image_tokenizer.requires_grad_(False)
        self.model.to(device)
        self.criterion = ReconstructionLoss(self.settings["lpips_weight"], device)
        self.optimizer, self.scheduler = make_optimizer(
            self.model, self.settings, len(self.train_loader), device
        )
        self.checkpoints = TrainingCheckpoints(
            args.output_dir, config, self.model, self.optimizer, self.scheduler
        )
        self.train_model = self.model
        if world_size > 1:
            ids = [device.index] if device.type == "cuda" else None
            self.train_model = DDP(
                self.model, device_ids=ids, gradient_as_bucket_view=True, broadcast_buffers=False
            )
        self.start_epoch = self.checkpoints.resume(resume) if resume is not None else 0

    def train_epoch(self, epoch):
        self.train_model.train()
        self.train_loader.sampler.epoch = epoch
        accumulation = self.settings["grad_accum_steps"]
        steps = len(self.train_loader)
        totals = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.optimizer.zero_grad(set_to_none=True)
        progress = tqdm(self.train_loader, desc=f"train {epoch + 1}", disable=not self.primary)
        for step, batch in enumerate(progress):
            # The last accumulation window can be shorter than the others.
            start = step - step % accumulation
            window = min(accumulation, steps - start)
            update = step + 1 == start + window
            sync = nullcontext()
            if not update and isinstance(self.train_model, DDP):
                sync = self.train_model.no_sync()
            with sync:
                with autocast(self.device, self.args.precision):
                    prediction, truth = render_batch(
                        self.train_model, batch, self.device, self.settings
                    )
                    loss = self.criterion(prediction, truth)
                (loss / window).backward()
            if update:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.settings["grad_clip_norm"]
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
            totals[0] += loss.detach()
            totals[1] += 1
            if self.primary and step % 20 == 0:
                progress.set_postfix(loss=f"{loss.item():.4f}")
        return epoch_mean(totals)

    @torch.no_grad()
    def validate(self, epoch):
        # Validation partitions can differ in length. Synchronize only the final totals.
        self.model.eval()
        self.val_loader.sampler.epoch = epoch
        totals = torch.zeros(2, dtype=torch.float64, device=self.device)
        progress = tqdm(self.val_loader, desc=f"validation {epoch + 1}", disable=not self.primary)
        for step, batch in enumerate(progress):
            with autocast(self.device, self.args.precision):
                prediction, truth = render_batch(self.model, batch, self.device, self.settings)
            score = psnr(prediction, truth)
            totals[0] += score
            totals[1] += 1
            if self.primary and step % 20 == 0:
                progress.set_postfix(psnr=f"{score.item():.4f}")
        return epoch_mean(totals)

    def setup_logging(self):
        if not self.primary:
            return None
        output = self.args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "config.json", self.config)
        print(
            f"{len(self.train_loader.dataset)} train scenes, "
            f"{len(self.val_loader.dataset)} validation scenes"
        )
        if self.args.wandb:
            import wandb

            return wandb.init(project="AIMS", config=self.config)
        return None

    def fit(self):
        start = self.start_epoch
        if self.primary and start:
            print(f"Resumed after epoch {start} of {self.settings['epochs']}")
        run = self.setup_logging()
        try:
            for epoch in range(start, self.settings["epochs"]):
                loss = self.train_epoch(epoch)
                score = self.validate(epoch)
                if not (math.isfinite(loss) and math.isfinite(score)):
                    raise RuntimeError("Non-finite loss or validation metric")
                self.checkpoints.save(epoch, score)
                if self.primary:
                    print(f"Epoch {epoch + 1}: loss {loss:.6f}, validation PSNR {score:.4f}")
                    if run:
                        run.log({"loss": loss, "val_psnr": score, "epoch": epoch + 1})
                if dist.is_initialized():
                    dist.barrier()
        finally:
            if run:
                run.finish()


def main():
    args = parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(8)
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        Trainer(args, device, rank, world_size).fit()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
