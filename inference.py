import argparse
import json
import os
import random
from typing import List

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torchvision.io import write_video
from tqdm import tqdm


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_switches(raw) -> List[int]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw]
    if hasattr(raw, "__iter__") and not isinstance(raw, str):
        return [int(x) for x in list(raw)]
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(description="Head Forcing inference")
    p.add_argument("--config", "--config_path", dest="config_path", type=str, required=True)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--output_folder", type=str, default=None)
    p.add_argument("--generator_ckpt", type=str, default=None)
    p.add_argument("--lora_ckpt", type=str, default=None)
    p.add_argument("--num_output_frames", type=int, default=None)
    p.add_argument("--switch_frame_indices", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max_prompts", type=int, default=None)
    p.add_argument("--use_triton", type=lambda v: v.lower() in ("1", "true", "yes"), default=None)
    return p.parse_args()


def main():
    args = parse_args()

    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank, world_size = 0, 1

    from pipeline.head_forcing import HeadForcingPipeline
    from utils.dataset import MultiTextDataset, TextDataset
    from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb

    cfg = OmegaConf.load(args.config_path)
    for key in (
        "data_path",
        "output_folder",
        "generator_ckpt",
        "lora_ckpt",
        "num_output_frames",
        "switch_frame_indices",
        "seed",
    ):
        val = getattr(args, key)
        if val is not None:
            setattr(cfg, key, val)
    if args.use_triton is not None:
        cfg.model_kwargs.use_triton = args.use_triton

    _set_seed(int(getattr(cfg, "seed", 0)) + rank)
    free_gb = get_cuda_free_memory_gb(device) if device.type == "cuda" else 0.0
    low_memory = device.type == "cuda" and free_gb < 40.0
    if rank == 0:
        print(f"Device: {device} | Free VRAM: {free_gb:.2f} GB | low_memory={low_memory}")

    torch.set_grad_enabled(False)
    pipeline = HeadForcingPipeline(cfg, device=device)

    adapter_cfg = OmegaConf.to_container(cfg.adapter, resolve=True) if getattr(cfg, "adapter", None) is not None else None
    pipeline.generator.load_checkpoint(
        generator_ckpt=getattr(cfg, "generator_ckpt", None),
        use_ema=bool(getattr(cfg, "use_ema", True)),
        lora_ckpt=getattr(cfg, "lora_ckpt", None),
        adapter_config=adapter_cfg,
        merge_lora=True,
        is_main_process=(rank == 0),
    )

    pipeline = pipeline.to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    else:
        pipeline.text_encoder.to(device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)

    is_interactive = str(cfg.data_path).endswith(".jsonl")
    dataset = MultiTextDataset(cfg.data_path) if is_interactive else TextDataset(cfg.data_path)
    switches = _parse_switches(getattr(cfg, "switch_frame_indices", None)) if is_interactive else []

    num_prompts = len(dataset)
    if args.max_prompts is not None:
        num_prompts = min(num_prompts, args.max_prompts)
    if getattr(cfg, "inference_iter", -1) != -1:
        num_prompts = min(num_prompts, int(cfg.inference_iter) + 1)

    if rank == 0:
        os.makedirs(cfg.output_folder, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    num_samples = int(getattr(cfg, "num_samples", 1))
    all_stats = []
    for idx in tqdm(range(rank, num_prompts, world_size), disable=(rank != 0), desc="HeadForcing"):
        item = dataset[idx]
        if is_interactive:
            text_prompts = [[p] * num_samples for p in item["prompts_list"]]
        else:
            text_prompts = [item["prompts"]] * num_samples

        noise = torch.randn([num_samples, int(cfg.num_output_frames), 16, 60, 104], device=device, dtype=torch.bfloat16)
        video = pipeline.inference(
            noise=noise,
            text_prompts=text_prompts,
            switch_frame_indices=switches,
            kv_switch_strategy=getattr(cfg, "kv_switch_strategy", "no_switch"),
            low_memory=low_memory,
            target_rgb_frames=getattr(cfg, "target_rgb_frames", None),
            decode_to_cpu=True,
        )
        video_u8 = (video.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 1, 3, 4, 2).cpu().contiguous()
        del video

        for s in range(num_samples):
            fname = f"interactive_{idx:03d}_s{s}.mp4" if is_interactive else f"{idx}-{s}.mp4"
            out_path = os.path.join(cfg.output_folder, fname)
            write_video(out_path, video_u8[s], fps=16)
            print(f"  Saved: {out_path} {tuple(video_u8[s].shape)}")
        del video_u8
        all_stats.append({"idx": idx, **pipeline.last_run_stats})

    with open(os.path.join(cfg.output_folder, f"run_stats_rank{rank}.json"), "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
