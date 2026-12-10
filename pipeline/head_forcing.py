import time
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist

from utils.head_budget import get_head_type, summarize_head_budget
from utils.memory_update_utils import HeadForcingState
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


def _cfg_get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class HeadForcingPipeline(torch.nn.Module):
    def __init__(
        self,
        args,
        device,
        generator: Optional[WanDiffusionWrapper] = None,
        text_encoder: Optional[WanTextEncoder] = None,
        vae: Optional[WanVAEWrapper] = None,
    ):
        super().__init__()
        self.args = args
        self.device = torch.device(device)
        mk = _cfg_get(args, "model_kwargs", {})

        wan_model_dir = _cfg_get(args, "wan_model_dir", None)
        if wan_model_dir is None:
            wan_model_dir = f"wan_models/{_cfg_get(args, 'model_name', 'Wan2.1-T2V-1.3B')}"
        self.wan_model_dir = wan_model_dir

        self.num_layers = 30
        self.num_heads = 12
        self.head_dim = 128
        self.frame_seq_length = 1560

        self.num_frame_per_block = int(_cfg_get(args, "num_frame_per_block", 3))
        self.anchor_frames = int(_cfg_get(mk, "anchor_frames", 3))
        self.local_history_frames = int(_cfg_get(mk, "local_history_frames", 1))
        self.memory_sink_frames = int(_cfg_get(mk, "memory_sink_frames", 1))
        self.b_fast = int(_cfg_get(mk, "b_fast", 3))
        self.b_epi = int(_cfg_get(mk, "b_epi", 4))
        self.tau_novel = float(_cfg_get(mk, "tau_novel", 0.95))
        self.record_interval = int(_cfg_get(mk, "record_interval", 3))
        self.use_triton = bool(_cfg_get(mk, "use_triton", True))
        self.head_profile_path = _cfg_get(mk, "head_profile_path", _cfg_get(args, "head_profile_path", None))
        self.decode_chunk_size = int(_cfg_get(args, "decode_chunk_size", 60) or 60)
        self.context_noise = float(_cfg_get(args, "context_noise", 0.0))

        self.kv_head_type = _cfg_get(mk, "kv_head_type", None)
        if self.kv_head_type is None:
            self.kv_head_type = get_head_type(num_layers=self.num_layers, profile_path=self.head_profile_path)

        self.budget_summary = summarize_head_budget(
            self.kv_head_type,
            num_frame_per_block=self.num_frame_per_block,
            anchor_frames=self.anchor_frames,
            local_history_frames=self.local_history_frames,
            b_fast=self.b_fast,
            b_epi=self.b_epi,
            memory_sink_frames=self.memory_sink_frames,
        )

        self.generator = (
            WanDiffusionWrapper(
                model_name=_cfg_get(args, "model_name", "Wan2.1-T2V-1.3B"),
                wan_model_dir=self.wan_model_dir,
                timestep_shift=float(_cfg_get(mk, "timestep_shift", 5.0)),
                local_attn_size=int(_cfg_get(mk, "local_attn_size", 21)),
            )
            if generator is None
            else generator
        )
        self.text_encoder = WanTextEncoder(wan_model_dir=self.wan_model_dir) if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper(wan_model_dir=self.wan_model_dir) if vae is None else vae

        self.scheduler = self.generator.scheduler
        self.denoising_step_list = torch.tensor(args.denoising_step_list, dtype=torch.long)
        if _cfg_get(args, "warp_denoising_step", True):
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0.0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        self.hf_state: Optional[HeadForcingState] = None
        self.crossattn_cache: Optional[List[dict]] = None
        self.last_run_stats: Dict[str, object] = {}

        if not dist.is_initialized() or dist.get_rank() == 0:
            c = self.budget_summary["counts"]
            print(
                f"[HeadForcing] block={self.num_frame_per_block}f, anchor={self.anchor_frames}f, "
                f"local_hist={self.local_history_frames}f, mem_sink={self.memory_sink_frames}f, "
                f"B_fast={self.b_fast}f, B_epi={self.b_epi}f, tau={self.tau_novel}, "
                f"interval={self.record_interval}, triton={self.use_triton} | "
                f"heads=({c['local']}L/{c['anchor']}A/{c['memory']}M), "
                f"slots={self.budget_summary['total_logical_frame_slots']}"
            )

    def _init_caches(self, batch_size: int, dtype: torch.dtype, device: torch.device) -> None:
        self.hf_state = HeadForcingState(
            head_types=self.kv_head_type,
            batch_size=batch_size,
            head_dim=self.head_dim,
            frame_seqlen=self.frame_seq_length,
            num_frame_per_block=self.num_frame_per_block,
            anchor_frames=self.anchor_frames,
            local_history_frames=self.local_history_frames,
            b_fast=self.b_fast,
            b_epi=self.b_epi,
            tau_novel=self.tau_novel,
            record_interval=self.record_interval,
            dtype=dtype,
            device=device,
            use_triton=self.use_triton,
            memory_sink_frames=self.memory_sink_frames,
        )
        self.crossattn_cache = [
            {
                "k": torch.zeros([batch_size, 512, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "is_init": False,
            }
            for _ in range(self.num_layers)
        ]

    def _reset_crossattn_cache(self) -> None:
        if self.crossattn_cache is not None:
            for blk in self.crossattn_cache:
                blk["k"].zero_()
                blk["v"].zero_()
                blk["is_init"] = False

    def release_kv_cache(self) -> None:
        self.hf_state = None
        self.crossattn_cache = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _validate_switches(self, switch_indices: List[int], num_segments: int, num_frames: int) -> List[int]:
        if len(switch_indices) != num_segments - 1:
            raise ValueError(f"Expected {num_segments - 1} switch indices, got {len(switch_indices)}")
        f = self.num_frame_per_block
        effective = []
        for idx in switch_indices:
            if idx <= 0 or idx >= num_frames:
                raise ValueError(f"Switch index {idx} out of range (0, {num_frames})")
            eff = ((int(idx) + f - 1) // f) * f
            if eff >= num_frames:
                raise ValueError(f"Effective switch {eff} (from {idx}) >= num_output_frames ({num_frames})")
            if effective and eff <= effective[-1]:
                raise ValueError(f"Effective switches must be strictly increasing: {effective + [eff]}")
            effective.append(eff)
        return effective

    def _run_block(self, noisy_input: torch.Tensor, cond: dict, block_idx: int) -> torch.Tensor:
        b, f = noisy_input.shape[:2]
        device = noisy_input.device
        if self.crossattn_cache is not None and not self.crossattn_cache[0]["is_init"]:
            self.generator.prepare_crossattn_cache(cond, self.crossattn_cache)
        self.hf_state.maybe_update_episodic(
            block_idx=block_idx,
            crossattn_cache=self.crossattn_cache,
            prompt_lens=cond.get("prompt_lens", None),
        )
        x_t = noisy_input
        num_steps = len(self.denoising_step_list)
        for step_idx, cur_t in enumerate(self.denoising_step_list):
            t_in = torch.ones([b, f], device=device, dtype=torch.int64) * cur_t.to(device=device)
            _, denoised = self.generator(
                noisy_image_or_video=x_t,
                conditional_dict=cond,
                timestep=t_in,
                hf_state=self.hf_state,
                crossattn_cache=self.crossattn_cache,
                block_idx=block_idx,
                update_cache=False,
            )
            if step_idx < num_steps - 1:
                next_t = self.denoising_step_list[step_idx + 1].to(device=device)
                x_t = self.scheduler.add_noise(
                    denoised.flatten(0, 1),
                    torch.randn_like(denoised.flatten(0, 1)),
                    next_t * torch.ones([b * f], device=device, dtype=torch.long),
                ).unflatten(0, denoised.shape[:2])

        ctx_t = torch.ones([b, f], device=device, dtype=torch.int64) * self.context_noise
        self.generator(
            noisy_image_or_video=denoised,
            conditional_dict=cond,
            timestep=ctx_t,
            hf_state=self.hf_state,
            crossattn_cache=self.crossattn_cache,
            block_idx=block_idx,
            update_cache=True,
        )
        return denoised

    def _decode_chunked(self, latent: torch.Tensor, decode_device: torch.device, target_device: torch.device) -> torch.Tensor:
        if latent.shape[0] > 1:
            return torch.cat(
                [self._decode_chunked(latent[b : b + 1], decode_device, target_device) for b in range(latent.shape[0])],
                dim=0,
            )
        total = int(latent.shape[1])
        chunk_size = min(self.decode_chunk_size, total) if self.decode_chunk_size > 0 else total
        while True:
            try:
                chunks = []
                if hasattr(self.vae.model, "clear_cache"):
                    self.vae.model.clear_cache()
                try:
                    for start in range(0, total, chunk_size):
                        end = min(start + chunk_size, total)
                        lc = latent[:, start:end].to(decode_device, non_blocking=True)
                        pc = (self.vae.decode_to_pixel(lc, use_cache=True) * 0.5 + 0.5).clamp(0, 1)
                        if pc.ndim == 4:
                            pc = pc.unsqueeze(0)
                        chunks.append(pc.to(target_device, non_blocking=(target_device.type != "cpu")))
                        del lc, pc
                        if decode_device.type == "cuda":
                            torch.cuda.empty_cache()
                finally:
                    if hasattr(self.vae.model, "clear_cache"):
                        self.vae.model.clear_cache()
                return torch.cat(chunks, dim=1)
            except RuntimeError as err:
                if "out of memory" not in str(err).lower() or chunk_size <= 1:
                    raise
                if decode_device.type == "cuda":
                    torch.cuda.empty_cache()
                chunk_size = max(1, chunk_size // 2)

    @torch.no_grad()
    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: Union[List[str], List[List[str]]],
        switch_frame_indices: Optional[List[int]] = None,
        kv_switch_strategy: str = "no_switch",
        return_latents: bool = False,
        low_memory: bool = False,
        target_rgb_frames: Optional[int] = None,
        decode_to_cpu: bool = True,
    ):
        if kv_switch_strategy != "no_switch":
            raise ValueError(f"Unsupported kv_switch_strategy={kv_switch_strategy!r}; only 'no_switch' is supported.")

        batch_size, num_output_frames = int(noise.shape[0]), int(noise.shape[1])
        if num_output_frames % self.num_frame_per_block != 0:
            raise ValueError(f"num_output_frames ({num_output_frames}) must be divisible by {self.num_frame_per_block}")
        num_blocks = num_output_frames // self.num_frame_per_block
        run_device = noise.device

        if text_prompts and isinstance(text_prompts[0], list):
            prompts_list: List[List[str]] = text_prompts
        else:
            prompts_list = [text_prompts]
        switches = list(switch_frame_indices or [])
        effective_switches = self._validate_switches(switches, len(prompts_list), num_output_frames)

        if run_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(run_device)
            torch.cuda.synchronize(run_device)
        t_e2e = time.perf_counter()

        cond_list = [self.text_encoder(seg, device=run_device) for seg in prompts_list]
        if low_memory and run_device.type == "cuda":
            torch.cuda.empty_cache()

        out_dev = torch.device("cpu") if low_memory else run_device
        output = torch.zeros(noise.shape, device=out_dev, dtype=noise.dtype)
        self._init_caches(batch_size=batch_size, dtype=noise.dtype, device=run_device)

        seg_idx = 0
        next_sw = effective_switches[0] if effective_switches else None
        self.generator.prepare_crossattn_cache(cond_list[0], self.crossattn_cache)

        if run_device.type == "cuda":
            torch.cuda.synchronize(run_device)
        t_dit = time.perf_counter()

        cur_frame = 0
        for block_idx in range(num_blocks):
            if next_sw is not None and cur_frame >= next_sw:
                seg_idx += 1
                self._reset_crossattn_cache()
                self.generator.prepare_crossattn_cache(cond_list[seg_idx], self.crossattn_cache)
                next_sw = effective_switches[seg_idx] if seg_idx < len(effective_switches) else None
                if not dist.is_initialized() or dist.get_rank() == 0:
                    print(f"[HeadForcing] Switch -> segment {seg_idx} at latent {cur_frame}: {prompts_list[seg_idx][0][:80]}")

            noisy_in = noise[:, cur_frame : cur_frame + self.num_frame_per_block]
            denoised = self._run_block(noisy_in, cond_list[seg_idx], block_idx)
            output[:, cur_frame : cur_frame + self.num_frame_per_block] = denoised.to(out_dev)
            cur_frame += self.num_frame_per_block

        if run_device.type == "cuda":
            torch.cuda.synchronize(run_device)
        dit_s = time.perf_counter() - t_dit
        epi_stats = dict(self.hf_state.stats) if self.hf_state is not None else {}
        peak_dit_gb = torch.cuda.max_memory_allocated(run_device) / (1024**3) if run_device.type == "cuda" else 0.0

        self.release_kv_cache()

        t_vae = time.perf_counter()
        vae_dev = torch.device("cpu") if (low_memory or decode_to_cpu) else output.device
        video = self._decode_chunked(output, run_device, vae_dev)
        if target_rgb_frames is not None and video.shape[1] > target_rgb_frames:
            video = video[:, :target_rgb_frames]

        if run_device.type == "cuda":
            torch.cuda.synchronize(run_device)
        vae_s = time.perf_counter() - t_vae
        e2e_s = time.perf_counter() - t_e2e
        peak_tot_gb = torch.cuda.max_memory_allocated(run_device) / (1024**3) if run_device.type == "cuda" else 0.0

        num_rgb = int(video.shape[1])
        self.last_run_stats = {
            "num_latent_frames": num_output_frames,
            "num_rgb_frames": num_rgb,
            "effective_switches": effective_switches,
            "dit_seconds": dit_s,
            "vae_seconds": vae_s,
            "total_seconds": e2e_s,
            "dit_fps": num_rgb / max(dit_s, 1e-6),
            "dit_vae_fps": num_rgb / max(dit_s + vae_s, 1e-6),
            "e2e_fps": num_rgb / max(e2e_s, 1e-6),
            "peak_vram_dit_gb": peak_dit_gb,
            "peak_vram_total_gb": peak_tot_gb,
            "episodic_stats": epi_stats,
            "budget": self.budget_summary,
        }
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[HeadForcing][Stats] {num_rgb} RGB ({num_output_frames} lat) | "
                f"DiT: {dit_s:.2f}s ({self.last_run_stats['dit_fps']:.2f} FPS) | "
                f"VAE: {vae_s:.2f}s | E2E: {e2e_s:.2f}s ({self.last_run_stats['e2e_fps']:.2f} FPS) | "
                f"Peak VRAM: {peak_tot_gb:.2f} GB | Epi: {epi_stats}"
            )
        return (video, output) if return_latents else video
