import os
from typing import List, Optional

import torch

from utils.scheduler import FlowMatchScheduler
from wan.modules.causal_model import CausalWanModel
from wan.modules.t5 import umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.vae import _video_vae


def _configure_lora(transformer: torch.nn.Module, lora_config: dict):
    import peft

    targets = []
    for name, module in transformer.named_modules():
        if module.__class__.__name__ == "CausalWanAttentionBlock":
            for sub_name, sub in module.named_modules(prefix=name):
                if isinstance(sub, torch.nn.Linear):
                    targets.append(sub_name)
    r = lora_config.get("rank", 256)
    alpha = lora_config.get("alpha", None) or r
    cfg = peft.LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=lora_config.get("dropout", 0.0),
        target_modules=sorted(set(targets)),
    )
    return peft.get_peft_model(transformer, cfg)


class WanTextEncoder(torch.nn.Module):
    def __init__(self, wan_model_dir: str = "wan_models/Wan2.1-T2V-1.3B") -> None:
        super().__init__()
        self.text_encoder = (
            umt5_xxl(dtype=torch.float32, device=torch.device("cpu"))
            .eval()
            .requires_grad_(False)
        )
        t5_path = os.path.join(wan_model_dir, "models_t5_umt5-xxl-enc-bf16.pth")
        self.text_encoder.load_state_dict(torch.load(t5_path, map_location="cpu", weights_only=False))
        self._exec_device: Optional[torch.device] = None
        self.tokenizer = HuggingfaceTokenizer(
            name=os.path.join(wan_model_dir, "google/umt5-xxl/"),
            seq_len=512,
            clean="whitespace",
        )

    @property
    def device(self) -> torch.device:
        swap_dev = getattr(self, "_dynamic_swap_device", None)
        if swap_dev is not None:
            return torch.device(swap_dev)
        if self._exec_device is not None:
            return self._exec_device
        return next(self.text_encoder.parameters()).device

    def forward(self, text_prompts: List[str], device: Optional[torch.device] = None) -> dict:
        ids, mask = self.tokenizer(text_prompts, return_mask=True, add_special_tokens=True)
        exec_device = torch.device(device) if device is not None else self.device
        ids = ids.to(exec_device)
        mask = mask.to(exec_device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)
        for u, v in zip(context, seq_lens):
            u[v:] = 0.0
        return {"prompt_embeds": context, "prompt_lens": seq_lens, "prompt_mask": mask.gt(0)}


class WanVAEWrapper(torch.nn.Module):
    def __init__(self, wan_model_dir: str = "wan_models/Wan2.1-T2V-1.3B"):
        super().__init__()
        self.mean = torch.tensor(
            [
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ],
            dtype=torch.float32,
        )
        self.std = torch.tensor(
            [
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
            ],
            dtype=torch.float32,
        )
        vae_path = os.path.join(wan_model_dir, "Wan2.1_VAE.pth")
        self.model = _video_vae(pretrained_path=vae_path, z_dim=16).eval().requires_grad_(False)

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        zs = latent.permute(0, 2, 1, 3, 4)
        if use_cache:
            assert latent.shape[0] == 1
        scale = [
            self.mean.to(device=latent.device, dtype=latent.dtype),
            1.0 / self.std.to(device=latent.device, dtype=latent.dtype),
        ]
        decode_fn = self.model.cached_decode if use_cache else self.model.decode
        out = [decode_fn(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0) for u in zs]
        return torch.stack(out, dim=0).permute(0, 2, 1, 3, 4)


class WanDiffusionWrapper(torch.nn.Module):
    def __init__(
        self,
        model_name: str = "Wan2.1-T2V-1.3B",
        wan_model_dir: Optional[str] = None,
        timestep_shift: float = 5.0,
        local_attn_size: int = 21,
    ):
        super().__init__()
        model_path = wan_model_dir if wan_model_dir is not None else os.path.join("wan_models", model_name)
        self.model = CausalWanModel.from_pretrained(model_path).eval()
        self.scheduler = FlowMatchScheduler(shift=timestep_shift, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000)
        self.seq_len = 1560 * local_attn_size if local_attn_size > 21 else 32760

    def load_checkpoint(
        self,
        generator_ckpt: Optional[str],
        use_ema: bool = True,
        lora_ckpt: Optional[str] = None,
        adapter_config: Optional[dict] = None,
        merge_lora: bool = True,
        is_main_process: bool = True,
    ) -> None:
        if generator_ckpt:
            sd = torch.load(generator_ckpt, map_location="cpu", weights_only=False)
            if use_ema and "generator_ema" in sd:
                key = "generator_ema"
            elif "generator" in sd:
                key = "generator"
            elif "generator_ema" in sd:
                key = "generator_ema"
            else:
                key = None
            raw_sd = sd[key] if key is not None else sd
            if any(k.startswith("model.") for k in raw_sd.keys()):
                self.load_state_dict(raw_sd, strict=True)
            else:
                self.model.load_state_dict(raw_sd, strict=True)
            if is_main_process:
                print(f"[Checkpoint] Loaded base weights from {generator_ckpt} (key={key}, tensors={len(raw_sd)})")
            del sd, raw_sd

        if lora_ckpt:
            import peft

            cfg = dict(adapter_config) if adapter_config is not None else {"rank": 256, "alpha": 256, "dropout": 0.0}
            lora_model = _configure_lora(self.model, cfg)
            lora_sd = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
            lora_weights = lora_sd["generator_lora"] if "generator_lora" in lora_sd else lora_sd
            expected = len(peft.get_peft_model_state_dict(lora_model))
            res = peft.set_peft_model_state_dict(lora_model, lora_weights)
            missing_lora = [k for k in res.missing_keys if "lora_" in k]
            if missing_lora or res.unexpected_keys or len(lora_weights) < expected:
                raise RuntimeError(
                    f"LoRA mismatch ({lora_ckpt}): expected={expected}, got={len(lora_weights)}, "
                    f"missing={len(missing_lora)}, unexpected={len(res.unexpected_keys)}"
                )
            if is_main_process:
                print(f"[Checkpoint] Loaded generator_lora from {lora_ckpt} (tensors={len(lora_weights)})")
            self.model = lora_model.merge_and_unload() if merge_lora else lora_model
            del lora_sd, lora_weights
        self.model.eval()

    def prepare_crossattn_cache(self, conditional_dict: dict, crossattn_cache: List[dict]) -> None:
        self.model.prepare_crossattn_cache(conditional_dict["prompt_embeds"], crossattn_cache)

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        orig_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device),
            (flow_pred, xt, self.scheduler.sigmas, self.scheduler.timesteps),
        )
        tid = torch.argmin((timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[tid].reshape(-1, 1, 1, 1)
        return (xt - sigma_t * flow_pred).to(orig_dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        hf_state,
        crossattn_cache: Optional[List[dict]] = None,
        block_idx: int = 0,
        update_cache: bool = False,
    ):
        flow_pred = self.model(
            noisy_image_or_video.permute(0, 2, 1, 3, 4),
            t=timestep,
            context=conditional_dict["prompt_embeds"],
            seq_len=self.seq_len,
            hf_state=hf_state,
            crossattn_cache=crossattn_cache,
            block_idx=block_idx,
            update_cache=update_cache,
        ).permute(0, 2, 1, 3, 4)
        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred.flatten(0, 1),
            noisy_image_or_video.flatten(0, 1),
            timestep.flatten(0, 1),
        ).unflatten(0, flow_pred.shape[:2])
        return flow_pred, pred_x0
