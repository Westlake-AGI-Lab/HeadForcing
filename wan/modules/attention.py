import warnings
import torch

try:
    import flash_attn_interface
except ModuleNotFoundError:
    flash_attn_interface = None

try:
    import flash_attn
except ModuleNotFoundError:
    flash_attn = None

_FA3_CHECKED = None


def _is_fa3_available():
    global _FA3_CHECKED
    if _FA3_CHECKED is None:
        if flash_attn_interface is None or not torch.cuda.is_available():
            _FA3_CHECKED = False
        else:
            name = torch.cuda.get_device_name().lower()
            _FA3_CHECKED = "h100" in name or "hopper" in name
    return _FA3_CHECKED


def flash_attention_varlen(
    q,
    k,
    v,
    cu_qlen,
    cu_klen,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.device.type == "cuda" and q.size(-1) <= 256
    out_dtype = q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    v = half(v)
    q = half(q).to(v.dtype)
    k = half(k).to(v.dtype)
    cu_qlen = cu_qlen.to(device=q.device, dtype=torch.int32, non_blocking=True)
    cu_klen = cu_klen.to(device=q.device, dtype=torch.int32, non_blocking=True)

    fa3 = _is_fa3_available()
    if version == 3 and not fa3:
        warnings.warn("FlashAttention-3 unavailable; falling back to FlashAttention-2.")

    if (version is None or version == 3) and fa3:
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_qlen,
            cu_seqlens_k=cu_klen,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic,
        )[0]
    else:
        assert flash_attn is not None
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_qlen,
            cu_seqlens_k=cu_klen,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
        )
    return x.type(out_dtype)


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    b, lq, lk = q.size(0), q.size(1), k.size(1)
    if q_lens is None:
        q_flat = q.flatten(0, 1)
        q_lens = torch.full((b,), lq, dtype=torch.int32, device=q.device)
    else:
        q_flat = torch.cat([u[:n] for u, n in zip(q, q_lens)])
    if k_lens is None:
        k_flat = k.flatten(0, 1)
        v_flat = v.flatten(0, 1)
        k_lens = torch.full((b,), lk, dtype=torch.int32, device=k.device)
    else:
        k_flat = torch.cat([u[:n] for u, n in zip(k, k_lens)])
        v_flat = torch.cat([u[:n] for u, n in zip(v, k_lens)])
    if q_scale is not None:
        q_flat = q_flat * q_scale
    cu_q = torch.cat([q_lens.new_zeros(1), q_lens]).cumsum(0, dtype=torch.int32)
    cu_k = torch.cat([k_lens.new_zeros(1), k_lens]).cumsum(0, dtype=torch.int32)
    out = flash_attention_varlen(
        q_flat,
        k_flat,
        v_flat,
        cu_qlen=cu_q,
        cu_klen=cu_k,
        max_seqlen_q=lq,
        max_seqlen_k=lk,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        deterministic=deterministic,
        dtype=dtype,
        version=version,
    )
    return out.unflatten(0, (b, lq))
