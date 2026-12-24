"""Load AIMS weights, initialize from LVSM, and export model-only releases."""

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def load_weights(path):
    """Accept a state dict, a model wrapper, or a training checkpoint.

    Legacy AIMS runs saved the NumPy RNG state next to the model. Allow
    those specific array types while keeping the restricted torch loader.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    reconstruct = np._core.multiarray._reconstruct
    numpy_types = [
        reconstruct,
        (reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray,
        np.dtype,
        type(np.dtype(np.uint32)),
    ]
    with torch.serialization.safe_globals(numpy_types):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a checkpoint dictionary in {path}")
    state = payload.get("model", payload.get("state_dict", payload))
    if not isinstance(state, Mapping) or not all(
        isinstance(x, torch.Tensor) for x in state.values()
    ):
        raise ValueError("Expected a tensor state dict under 'model' or 'state_dict'")
    return {k.removeprefix("module."): v for k, v in state.items()}


def load_aims(config, path):
    """L is part of the checkpoint. G and K can be changed at inference."""
    from model.aims import AIMS

    weights = load_weights(path)
    if "integrator.group_tokens" not in weights:
        raise ValueError("Expected AIMS weights with integrator.group_tokens")
    count = weights["integrator.group_tokens"].shape[0]
    model = AIMS({**config, "model": {**config["model"], "num_group_tokens": count}})
    model.load_state_dict(weights, strict=True)
    return model.eval()


def initialize_from_lvsm(model, path):
    """Initialize the source tokenizer and all target-side layers."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"LVSM checkpoint not found: {path}. Set --init_checkpoint or use --from_scratch."
        )
    weights = load_weights(path)
    shared = {name for name in model.state_dict() if not name.startswith("integrator.")}
    missing = sorted(shared.difference(weights))
    if missing:
        raise ValueError(f"Missing LVSM encoder-decoder tensors: {missing[:5]}")
    model.load_state_dict({name: weights[name] for name in shared}, strict=False)


def save_checkpoint(payload, path):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_training_state(path):
    """Read the initialization mode before assembling the optimizer parameter groups."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(state, Mapping) or not {"config", "optimizer", "model"} <= state.keys():
        raise ValueError("Use the trainer's last.pt to resume training")
    return state


@dataclass
class TrainingCheckpoints:
    """Save a model-only best.pt and an epoch-level last.pt for resuming."""

    directory: Path
    config: dict
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    best_psnr: float = float("-inf")

    def resume(self, state):
        """Restore all training state and return the next epoch index."""
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if state.get("config") != self.config or state.get("world_size") != world_size:
            raise ValueError(
                "Resume with last.pt, the same training config and the same world size"
            )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.best_psnr = state["best_psnr"]

        rank = dist.get_rank() if dist.is_initialized() else 0
        rng = state["rng_states"][rank]
        device = next(self.model.parameters()).device
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng, device)
        else:
            torch.set_rng_state(rng)
        return state["epoch"] + 1

    def save(self, epoch, score):
        """Collect target sampling state from every rank before rank zero writes."""
        device = next(self.model.parameters()).device
        local = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
        states = [local]
        if dist.is_initialized():
            states = [None] * dist.get_world_size()
            dist.all_gather_object(states, local)
            if dist.get_rank() != 0:
                return

        weights = self.model.state_dict()
        if score > self.best_psnr:
            self.best_psnr = score
            save_checkpoint(weights, self.directory / "best.pt")
        state = {
            "model": weights,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": epoch,
            "best_psnr": self.best_psnr,
            "config": self.config,
            "world_size": len(states),
            "rng_states": states,
        }
        save_checkpoint(state, self.directory / "last.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export AIMS weights without optimizer or run data"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    weights = load_weights(args.source)
    if "integrator.group_tokens" not in weights:
        parser.error("The source must be an AIMS checkpoint")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("xb") as output:
        torch.save(weights, output)
    print(f"Saved {len(weights)} tensors to {args.destination}")
