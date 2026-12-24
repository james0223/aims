# AIMS (ICLR)

This is the **official repository** for the paper *"AIMS: Anchor-Integrated Multi-View Synthesis"*.

## Setup

Use Python 3.10 or 3.11 with [PyTorch](https://pytorch.org/get-started/locally/).

```bash
pip install -r requirements.txt
```

Prepare the dataset separately and pass its root to `--data_root`.

- `re10k` — RealEstate10K in [pixelSplat format](https://github.com/dcharatan/pixelsplat#acquiring-datasets)
- `scannet` — ScanNet scenes with `color/`, `pose/` and `intrinsic/`
- `dl3dv` — DL3DV benchmark with `benchmark-meta.csv` and Nerfstudio files

## Inference

Save [aims_re10k_l192.pt](https://huggingface.co/james9840/AIMS/resolve/main/aims_re10k_l192.pt?download=true) or [aims_re10k_l256.pt](https://huggingface.co/james9840/AIMS/resolve/main/aims_re10k_l256.pt?download=true) in `checkpoints/`, or use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) below. Inference reads L (tokens per group) from the checkpoint.

```bash
L=256  # 192 or 256
hf download james9840/AIMS "aims_re10k_l${L}.pt" --local-dir checkpoints
python inference.py --checkpoint "checkpoints/aims_re10k_l${L}.pt" \
    --dataset re10k --data_root /path/to/re10k
```

Add `--max_scenes 1 --save_images` to preview one scene or `--benchmark` to measure latency.

## Training

Use `--from_scratch` to train all layers without LVSM. By default, AIMS loads the [LVSM checkpoint](https://huggingface.co/coast01/LVSM/blob/main/scene_encoder_decoder_256.pt) and freezes the image tokenizer, as in both released models.

```bash
# From scratch
python train.py --data_root /path/to/re10k --batch_size 1 \
    --from_scratch --output_dir outputs/scratch

# From LVSM
python train.py --data_root /path/to/re10k --batch_size 1 \
    --init_checkpoint checkpoints/scene_encoder_decoder_256.pt
```

For four GPUs, replace `python` with `torchrun --standalone --nproc_per_node=4`. See the [training settings](configs/aims_re10k.yaml) for both schedules.

The trainer selects `best.pt` using the RealEstate10K test split for validation. To resume, replace the initialization option with `--resume path/to/last.pt`.

## License

We adapted the [LVSM](https://github.com/Haian-Jin/LVSM) camera and transformer code for AIMS. This repository uses [CC BY-NC-SA 4.0](LICENSE.md).
