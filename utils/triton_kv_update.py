from typing import Optional

import torch
import triton
import triton.language as tl


def build_wan_rope_tables(max_t: int = 64, max_h: int = 64, max_w: int = 64,
                          head_dim: int = 128, theta: float = 10000.0,
                          device: Optional[torch.device] = None) -> dict:
    if head_dim < 2 or head_dim % 2 or min(max_t, max_h, max_w) < 1 or theta <= 0:
        raise ValueError("RoPE requires positive axis lengths, theta and an even head dimension")
    c = head_dim // 2
    tables = {"head_dim": head_dim}
    for axis, length, width in (("t", max_t, c - 2 * (c // 3)),
                                ("h", max_h, c // 3), ("w", max_w, c // 3)):
        powers = torch.arange(width, dtype=torch.float64, device=device) / max(1, width)
        inv = torch.pow(theta, powers).reciprocal()
        angle = torch.arange(length, dtype=torch.float64, device=device)[:, None] * inv
        tables["c_" + axis] = width
        tables["cos_" + axis] = angle.cos().float()
        tables["sin_" + axis] = angle.sin().float()
    return tables


def _rotate(x, cos, sin):
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


def apply_spatial_rope(x: torch.Tensor, grid_sizes: torch.Tensor, rope_tables: dict) -> torch.Tensor:
    if x.ndim != 4 or x.size(-1) != rope_tables["head_dim"] or grid_sizes.shape != (x.size(0), 3):
        raise ValueError("Expected [B,L,H,D] inputs and [B,3] grids")
    f, h, w = grid_sizes.to(device=x.device).long().unbind(-1)
    pos = torch.arange(x.size(1), device=x.device)[None, :]
    valid = pos < (f * h * w)[:, None]
    within = pos % (h * w).clamp_min(1)[:, None]
    width = w.clamp_min(1)[:, None]
    out = x.clone()
    start = 2 * rope_tables["c_t"]
    for axis, coord in (("h", within // width), ("w", within % width)):
        end = start + 2 * rope_tables["c_" + axis]
        coord = torch.where(valid, coord, 0)
        rotated = _rotate(x[..., start:end], rope_tables["cos_" + axis][coord, None, :],
                          rope_tables["sin_" + axis][coord, None, :])
        out[..., start:end] = torch.where(valid[:, :, None, None], rotated, x[..., start:end])
        start = end
    return out


def apply_temporal_rope_ref(x: torch.Tensor, frame_indices: torch.Tensor,
                            rope_tables: dict, frame_seqlen: int) -> torch.Tensor:
    if frame_indices.ndim != 1 or x.size(1) != frame_indices.numel() * frame_seqlen:
        raise ValueError("Expected one temporal index per complete frame")
    frame_indices = frame_indices.to(device=x.device, dtype=torch.long)
    ct = rope_tables["c_t"]
    sub = x[..., :2 * ct].unflatten(1, (frame_indices.numel(), frame_seqlen))
    cos = rope_tables["cos_t"][frame_indices][:, None, None, :]
    sin = rope_tables["sin_t"][frame_indices][:, None, None, :]
    out = x.clone()
    out[..., :2 * ct] = _rotate(sub, cos, sin).flatten(1, 2)
    return out


@triton.jit
def _commit_kernel(K, V, BANK_K, BANK_V, BASE, start, stage,
                   H: tl.constexpr, F: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                   N: tl.constexpr, A: tl.constexpr, R: tl.constexpr, MS: tl.constexpr, FAST: tl.constexpr,
                   KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr, KS3: tl.constexpr,
                   VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr, VS3: tl.constexpr,
                   TILE: tl.constexpr):
    tile, bh, r = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = (bh // H).to(tl.int64), bh % H
    absolute = start + r
    row = BASE + h * 9
    pinned = tl.load(row)
    recent = tl.load(row + 1)
    fast = tl.load(row + 2)
    staged = tl.load(row + 4)
    role = tl.load(row + 8)
    dst = -1
    if pinned >= 0 and absolute < tl.where(role == 2, MS, A):
        dst = pinned + absolute
    elif recent >= 0 and r >= F - R:
        dst = recent + absolute % max(1, R)
    elif fast >= 0 and r >= F - FAST:
        dst = fast + absolute % max(1, FAST)
    save = (stage >= 0) & (staged >= 0) & (r == 0)
    if dst >= 0 or save:
        i = tile * TILE + tl.arange(0, TILE)
        u, d = i // D, i % D
        k = tl.load(K + b * KS0 + (r * S + u) * KS1 + h * KS2 + d * KS3, i < S * D, 0)
        v = tl.load(V + b * VS0 + (r * S + u) * VS1 + h * VS2 + d * VS3, i < S * D, 0)
        if dst >= 0:
            offset = (b * N + dst) * (S * D) + i
            tl.store(BANK_K + offset, k, i < S * D)
            tl.store(BANK_V + offset, v, i < S * D)
        if save:
            offset = (b * N + staged + stage) * (S * D) + i
            tl.store(BANK_K + offset, k, i < S * D)
            tl.store(BANK_V + offset, v, i < S * D)


def triton_commit_clean_history(layer_state, k_clean_sp, v_clean, start_frame, stage_slot=-1,
                                use_triton: bool = True):
    l = layer_state
    st = l.state
    b, length, heads, d = k_clean_sp.shape
    s = st.frame_seqlen
    frames = length // s
    if use_triton:
        _commit_kernel[(triton.cdiv(s * d, 512), b * heads, frames)](
            k_clean_sp, v_clean, l.bank_k, l.bank_v, l.base, start_frame, stage_slot,
            heads, frames, s, d, l.bank_k.size(1), st.anchor_frames, st.local_history_frames,
            st.memory_sink_frames, st.b_fast, *k_clean_sp.stride(), *v_clean.stride(), 512)
        return
    for h, (pin, recent, fast, _, stage, *prefix, role) in enumerate(l.base_rows):
        sink = st.memory_sink_frames if role == 2 else st.anchor_frames
        for r in range(frames):
            abs_id = start_frame + r
            slots = []
            if pin >= 0 and abs_id < sink:
                slots.append(pin + abs_id)
            elif recent >= 0 and r >= frames - st.local_history_frames:
                slots.append(recent + abs_id % st.local_history_frames)
            elif fast >= 0 and r >= frames - st.b_fast:
                slots.append(fast + abs_id % st.b_fast)
            if stage >= 0 and stage_slot >= 0 and r == 0:
                slots.append(stage + stage_slot)
            for slot in slots:
                src = slice(r * s, (r + 1) * s)
                l.bank_k[:, slot].copy_(k_clean_sp[:, src, h])
                l.bank_v[:, slot].copy_(v_clean[:, src, h])


@triton.jit
def _episodic_kernel(KA, VA, KB, VB, KO, VO, INDEX,
                     AK0: tl.constexpr, AK1: tl.constexpr, AK2: tl.constexpr,
                     AV0: tl.constexpr, AV1: tl.constexpr, AV2: tl.constexpr,
                     BK0: tl.constexpr, BK1: tl.constexpr, BK2: tl.constexpr,
                     BV0: tl.constexpr, BV1: tl.constexpr, BV2: tl.constexpr,
                     OK0: tl.constexpr, OK1: tl.constexpr, OK2: tl.constexpr,
                     OV0: tl.constexpr, OV1: tl.constexpr, OV2: tl.constexpr,
                     S: tl.constexpr, D: tl.constexpr,
                     GATHER: tl.constexpr, TILE: tl.constexpr):
    h = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    u, d = i // D, i % D
    valid = u < S
    if GATHER:
        idx = tl.load(INDEX + u, valid, 0)
        source_u = idx % S
        first = idx < S
        k = tl.load(KA + h * AK0 + source_u * AK1 + d * AK2, valid & first, 0)
        v = tl.load(VA + h * AV0 + source_u * AV1 + d * AV2, valid & first, 0)
        k = tl.where(first, k, tl.load(KB + h * BK0 + source_u * BK1 + d * BK2, valid & ~first, 0))
        v = tl.where(first, v, tl.load(VB + h * BV0 + source_u * BV1 + d * BV2, valid & ~first, 0))
    else:
        k = tl.load(KA + h * AK0 + u * AK1 + d * AK2, valid, 0)
        v = tl.load(VA + h * AV0 + u * AV1 + d * AV2, valid, 0)
    tl.store(KO + h * OK0 + u * OK1 + d * OK2, k, valid)
    tl.store(VO + h * OV0 + u * OV1 + d * OV2, v, valid)


def _copy_episode(a, b, dest, indices, use_triton):
    ak, av = a
    bk, bv = b
    ok, ov = dest
    heads, s, d = ak.shape
    if not heads:
        return
    if indices is not None and (indices.shape != (s,) or indices.dtype not in (torch.int32, torch.int64)
                                or indices.device != ak.device):
        raise ValueError("Expected one integer source index per output token")
    if use_triton:
        _episodic_kernel[(triton.cdiv(s * d, 512), heads)](
            ak, av, bk, bv, ok, ov, indices.contiguous() if indices is not None else ak,
            *ak.stride(), *av.stride(), *bk.stride(), *bv.stride(), *ok.stride(), *ov.stride(),
            s, d, indices is not None, 512)
    elif indices is None:
        ok.copy_(ak)
        ov.copy_(av)
    else:
        ok.copy_(torch.cat((ak, bk), 1).index_select(1, indices))
        ov.copy_(torch.cat((av, bv), 1).index_select(1, indices))


def triton_episodic_write(layer_state, sample_idx, dst_slot, k_candidate, v_candidate, use_triton=True):
    src = (k_candidate, v_candidate)
    _copy_episode(src, src, layer_state.episode(sample_idx, dst_slot), None, use_triton)


def triton_episodic_compress_gather(layer_state, sample_idx, src_a, src_b, top_indices, dst_slot,
                                    use_triton=True, *, candidate=None):
    if dst_slot in (src_a, src_b) or (src_b is not None and src_a == src_b):
        raise ValueError("Compression needs distinct source and destination slots")
    a = layer_state.episode(sample_idx, src_a)
    b = candidate if src_b is None else layer_state.episode(sample_idx, src_b)
    _copy_episode(a, b, layer_state.episode(sample_idx, dst_slot), top_indices, use_triton)


@triton.jit
def _descriptor_kernel(BASE, EPI_MAP, EPI_COUNT, DESC, CUQ, CUK, start,
                       B: tl.constexpr, H: tl.constexpr, S: tl.constexpr, F: tl.constexpr,
                       A: tl.constexpr, R: tl.constexpr, MS: tl.constexpr, FAST: tl.constexpr, E: tl.constexpr,
                       NL: tl.constexpr, NA: tl.constexpr, NM: tl.constexpr,
                       MAXF: tl.constexpr, LANES: tl.constexpr, BATCH_LANES: tl.constexpr):
    p = tl.program_id(0)
    b, h = p // H, p % H
    row = BASE + h * 9
    pin = tl.load(row)
    recent = tl.load(row + 1)
    fast = tl.load(row + 2)
    epi = tl.load(row + 3)
    nl = tl.load(row + 5)
    na = tl.load(row + 6)
    nm = tl.load(row + 7)
    role = tl.load(row + 8)
    npin = tl.minimum(A, start)
    local_len = tl.minimum(R, start)
    anchor_recent = tl.minimum(R, start - npin)
    nmpin = tl.minimum(MS, start)
    fast_len = tl.minimum(FAST, start - nmpin)
    e = tl.load(EPI_COUNT + b)
    batch_ids = tl.arange(0, BATCH_LANES)
    prev_epi = tl.sum(tl.load(EPI_COUNT + batch_ids, batch_ids < b, 0), 0)
    base_frames = H * F + NL * local_len + NA * (npin + anchor_recent) + NM * (nmpin + fast_len)
    prefix = (b * base_frames + NM * prev_epi + h * F + nl * local_len
              + na * (npin + anchor_recent) + nm * (nmpin + e + fast_len))
    tl.store(CUQ + p, p * F * S)
    tl.store(CUK + p, prefix * S)
    m = tl.arange(0, LANES)
    if role == 2:
        history = nmpin + e + fast_len
        j = m - nmpin
        physical = tl.load(EPI_MAP + b * E + j, (j >= 0) & (j < e), 0)
        tail = fast + (start - fast_len + j - e) % max(FAST, 1)
        slot = tl.where(m < nmpin, pin + m, tl.where(j < e, epi + physical, tail))
    elif role == 1:
        history = npin + anchor_recent
        slot = tl.where(m < npin, pin + m, recent + (start - anchor_recent + m - npin) % max(R, 1))
    else:
        history = local_len
        slot = recent + (start - local_len + m) % max(R, 1)
    tl.store(DESC + p * MAXF + m, tl.where(m < history, slot, -1 - (m - history)), m < MAXF)
    if p == B * H - 1:
        tl.store(CUQ + p + 1, B * H * F * S)
        tl.store(CUK + p + 1, (prefix + history + F) * S)


@triton.jit
def _time_rotate(x, co, si, T: tl.constexpr, W: tl.constexpr, CT: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (T, W // 2, 2)))
    mask = tl.arange(0, W // 2)[None, :] < CT
    even, odd = even.to(tl.float32), odd.to(tl.float32)
    re = tl.where(mask, even * co - odd * si, even)
    im = tl.where(mask, even * si + odd * co, odd)
    return tl.reshape(tl.join(re, im), (T, W))


@triton.jit
def _pack_kernel(BK, BV, Q, K, V, DESC, CUK, CUQ, COS, SIN, OUTQ, OUTK, OUTV,
                 H: tl.constexpr, S: tl.constexpr, D: tl.constexpr, CT: tl.constexpr,
                 N: tl.constexpr, MAXF: tl.constexpr,
                 QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr, QS3: tl.constexpr,
                 KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr, KS3: tl.constexpr,
                 VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr, VS3: tl.constexpr,
                 T: tl.constexpr, W: tl.constexpr):
    tile, m, p = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = (p // H).to(tl.int64), p % H
    base = tl.load(CUK + p)
    if base + m * S < tl.load(CUK + p + 1):
        slot = tl.load(DESC + p * MAXF + m)
        u = tile * T + tl.arange(0, T)[:, None]
        d = tl.arange(0, W)[None, :]
        valid = (u < S) & (d < D)
        j = tl.arange(0, W // 2)
        co = tl.load(COS + m * CT + j, j < CT, 0)[None, :]
        si = tl.load(SIN + m * CT + j, j < CT, 0)[None, :]
        if slot >= 0:
            off = ((b * N + slot) * S + u) * D + d
            k = tl.load(BK + off, valid, 0)
            v = tl.load(BV + off, valid, 0)
        else:
            token = (-1 - slot) * S + u
            k = tl.load(K + b * KS0 + token * KS1 + h * KS2 + d * KS3, valid, 0)
            v = tl.load(V + b * VS0 + token * VS1 + h * VS2 + d * VS3, valid, 0)
            q = tl.load(Q + b * QS0 + token * QS1 + h * QS2 + d * QS3, valid, 0)
            qoff = (tl.load(CUQ + p).to(tl.int64) + token) * D + d
            tl.store(OUTQ + qoff, _time_rotate(q, co, si, T, W, CT), valid)
        out = (base.to(tl.int64) + m * S + u) * D + d
        tl.store(OUTK + out, _time_rotate(k, co, si, T, W, CT), valid)
        tl.store(OUTV + out, v, valid)


def _pack_reference(l, q, k, v, tables, frames):
    st = l.state
    s = st.frame_seqlen
    cu = [0]
    for b in range(st.batch_size):
        for h in range(st.num_heads):
            slots = l.history_slots(b, h)
            hist_k = l.bank_k[b, slots].reshape(-1, 1, st.head_dim)
            hist_v = l.bank_v[b, slots].reshape(-1, 1, st.head_dim)
            key = torch.cat((hist_k, k[b, :, h:h+1]), 0)
            value = torch.cat((hist_v, v[b, :, h:h+1]), 0)
            pos = torch.arange(len(slots) + frames, device=q.device)
            end = cu[-1] + key.size(0)
            l.k_packed[cu[-1]:end].copy_(apply_temporal_rope_ref(key[None], pos, tables, s)[0])
            l.v_packed[cu[-1]:end].copy_(value)
            q0 = (b * st.num_heads + h) * q.size(1)
            l.q_packed[q0:q0+q.size(1)].copy_(
                apply_temporal_rope_ref(q[b:b+1, :, h:h+1], pos[-frames:], tables, s)[0])
            cu.append(end)
    l.cu_klen.copy_(torch.tensor(cu, dtype=torch.int32, device=q.device))
    l.cu_qlen.copy_(torch.arange(len(cu), dtype=torch.int32, device=q.device) * q.size(1))


def triton_assemble_rope_pack(layer_state, q_curr_sp, k_curr_sp, v_curr, rope_tables,
                              use_triton: bool = True):
    l = layer_state
    st = l.state
    q, k, v = q_curr_sp, k_curr_sp, v_curr
    frames = st.check_inputs((q, k, v))
    b, h, s, d = st.batch_size, st.num_heads, st.frame_seqlen, st.head_dim
    max_frames, total = l.packed_size(frames)
    ct = rope_tables["c_t"]
    cos, sin = rope_tables["cos_t"], rope_tables["sin_t"]
    if (rope_tables["head_dim"] != d or cos.ndim != 2 or cos.shape != sin.shape
            or cos.size(0) < max_frames or cos.size(1) != ct
            or any(t.device != q.device or t.dtype != torch.float32 or not t.is_contiguous()
                   for t in (cos, sin))):
        raise ValueError("Expected contiguous FP32 temporal tables covering the packed sequence")
    if use_triton:
        signature = (st.version, frames)
        if l.descriptor_version != signature:
            nl, na, nm = l.counts
            _descriptor_kernel[(b * h,)](
                l.base, st.epi_map_gpu, st.epi_count_gpu, l.descriptor, l.cu_qlen, l.cu_klen,
                st.frames_committed, b, h, s, frames, st.anchor_frames, st.local_history_frames,
                st.memory_sink_frames, st.b_fast, st.b_epi, nl, na, nm, l.max_frames,
                triton.next_power_of_2(l.max_frames), triton.next_power_of_2(b))
            l.descriptor_version = signature
        _pack_kernel[(triton.cdiv(s, 16), max_frames, b * h)](
            l.bank_k, l.bank_v, q, k, v, l.descriptor, l.cu_klen, l.cu_qlen, cos, sin,
            l.q_packed, l.k_packed, l.v_packed, h, s, d, ct, l.bank_k.size(1), l.max_frames,
            *q.stride(), *k.stride(), *v.stride(), 16, triton.next_power_of_2(d),
            enable_fp_fusion=False)
    else:
        _pack_reference(l, q, k, v, rope_tables, frames)
        l.descriptor_version = None
    q_total = b * h * frames * s
    return (l.q_packed[:q_total], l.k_packed[:total], l.v_packed[:total],
            l.cu_qlen, l.cu_klen, frames * s, max_frames * s)
