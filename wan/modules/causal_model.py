import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from utils.triton_kv_update import apply_spatial_rope, build_wan_rope_tables
from wan.modules.attention import flash_attention, flash_attention_varlen


def sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


class WanRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class WanLayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        return super().forward(x).type_as(x)


class CausalWanSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        grid_sizes: torch.Tensor,
        rope_tables: dict,
        layer_idx: int,
        hf_state,
        return_clean_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        q_sp = apply_spatial_rope(q, grid_sizes, rope_tables)
        k_sp = apply_spatial_rope(k, grid_sizes, rope_tables)

        q_packed, k_packed, v_packed, cu_qlen, cu_klen, max_q, max_k = hf_state.assemble_and_pack(
            layer_idx=layer_idx,
            q_curr_sp=q_sp,
            k_curr_sp=k_sp,
            v_curr=v,
            rope_tables=rope_tables,
        )
        attn_out = flash_attention_varlen(
            q_packed,
            k_packed,
            v_packed,
            cu_qlen=cu_qlen,
            cu_klen=cu_klen,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            causal=False,
        )
        out = self.o(attn_out.reshape(b, n, s, d).permute(0, 2, 1, 3).reshape(b, s, n * d))
        if return_clean_kv:
            return out, k_sp, v
        return out, None, None


class CausalWanCrossAttention(nn.Module):
    def __init__(self, dim, num_heads, qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, crossattn_cache=None):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                crossattn_cache["is_init"] = True
                k = self.norm_k(self.k(context)).view(b, -1, n, d)
                v = self.v(context).view(b, -1, n, d)
                crossattn_cache["k"] = k
                crossattn_cache["v"] = v
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)
        return self.o(flash_attention(q, k, v).flatten(2))


class CausalWanAttentionBlock(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, qk_norm=True, cross_attn_norm=True, eps=1e-6):
        super().__init__()
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim, num_heads, qk_norm, eps)
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = CausalWanCrossAttention(dim, num_heads, qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        grid_sizes: torch.Tensor,
        rope_tables: dict,
        context: Optional[torch.Tensor],
        layer_idx: int,
        hf_state,
        crossattn_cache: Optional[dict] = None,
        return_clean_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        num_frames = e.shape[1]
        frame_seqlen = x.shape[1] // num_frames
        e_mod = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)

        sa_in = (self.norm1(x).unflatten(1, (num_frames, frame_seqlen)) * (1 + e_mod[1]) + e_mod[0]).flatten(1, 2)
        y, k_sp, v_clean = self.self_attn(
            sa_in,
            grid_sizes=grid_sizes,
            rope_tables=rope_tables,
            layer_idx=layer_idx,
            hf_state=hf_state,
            return_clean_kv=return_clean_kv,
        )
        x = x + (y.unflatten(1, (num_frames, frame_seqlen)) * e_mod[2]).flatten(1, 2)
        x = x + self.cross_attn(self.norm3(x), context, crossattn_cache=crossattn_cache)
        ffn_in = (self.norm2(x).unflatten(1, (num_frames, frame_seqlen)) * (1 + e_mod[4]) + e_mod[3]).flatten(1, 2)
        x = x + (self.ffn(ffn_in).unflatten(1, (num_frames, frame_seqlen)) * e_mod[5]).flatten(1, 2)
        return x, k_sp, v_clean


class CausalHead(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        num_frames, frame_seqlen = e.shape[1], x.shape[1] // e.shape[1]
        e = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        return self.head(self.norm(x).unflatten(1, (num_frames, frame_seqlen)) * (1 + e[1]) + e[0])


class CausalWanModel(ModelMixin, ConfigMixin):
    ignore_for_config = ["patch_size", "cross_attn_norm", "qk_norm", "text_dim"]

    @register_to_config
    def __init__(
        self,
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=1536,
        ffn_dim=8960,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=12,
        num_layers=30,
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    ):
        super().__init__()
        assert model_type == "t2v"
        self.patch_size = patch_size
        self.text_len = text_len
        self.dim = dim
        self.freq_dim = freq_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [CausalWanAttentionBlock(dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps) for _ in range(num_layers)]
        )
        self.head = CausalHead(dim, out_dim, patch_size, eps)
        self._rope_tables: Optional[dict] = None

    def _get_rope_tables(self, device: torch.device) -> dict:
        if self._rope_tables is None or self._rope_tables["cos_t"].device != device:
            self._rope_tables = build_wan_rope_tables(
                max_t=128,
                max_h=128,
                max_w=128,
                head_dim=self.dim // self.num_heads,
                theta=10000.0,
                device=device,
            )
        return self._rope_tables

    def _embed_text(self, context: torch.Tensor) -> torch.Tensor:
        ref = self.text_embedding[0].weight
        stacked = torch.stack(
            [torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context]
        ).to(device=ref.device, dtype=ref.dtype)
        return self.text_embedding(stacked)

    @torch.no_grad()
    def prepare_crossattn_cache(self, context: torch.Tensor, crossattn_cache: List[dict]) -> None:
        context_emb = self._embed_text(context)
        b = context_emb.shape[0]
        for layer_idx, block in enumerate(self.blocks):
            ca = block.cross_attn
            n, d = ca.num_heads, ca.head_dim
            crossattn_cache[layer_idx]["k"] = ca.norm_k(ca.k(context_emb)).view(b, -1, n, d)
            crossattn_cache[layer_idx]["v"] = ca.v(context_emb).view(b, -1, n, d)
            crossattn_cache[layer_idx]["is_init"] = True

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        hf_state,
        crossattn_cache: Optional[List[dict]] = None,
        block_idx: int = 0,
        update_cache: bool = False,
    ):
        if hf_state is None:
            raise ValueError("CausalWanModel requires hf_state.")
        device = self.patch_embedding.weight.device
        rope_tables = self._get_rope_tables(device)

        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        assert max(u.size(1) for u in x) <= seq_len
        x = torch.cat(x)

        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(0, t.shape)

        need_text = crossattn_cache is None or any(not blk.get("is_init", False) for blk in crossattn_cache)
        context_emb = self._embed_text(context) if need_text else None

        k_clean = [] if update_cache else None
        v_clean = [] if update_cache else None
        for layer_idx, block in enumerate(self.blocks):
            x, k_sp, v_c = block(
                x,
                e=e0,
                grid_sizes=grid_sizes,
                rope_tables=rope_tables,
                context=context_emb,
                layer_idx=layer_idx,
                hf_state=hf_state,
                crossattn_cache=crossattn_cache[layer_idx] if crossattn_cache is not None else None,
                return_clean_kv=update_cache,
            )
            if update_cache:
                k_clean.append(k_sp)
                v_clean.append(v_c)

        if update_cache:
            hf_state.commit_clean_block(k_clean, v_clean, block_idx=block_idx)

        x = self.head(x, e.unflatten(0, t.shape).unsqueeze(2))
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[: math.prod(v)].view(*v, *self.patch_size, self.out_dim)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            out.append(u.reshape(self.out_dim, *[i * j for i, j in zip(v, self.patch_size)]))
        return torch.stack(out)
