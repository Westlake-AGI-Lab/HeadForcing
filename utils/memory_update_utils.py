import math
import weakref
from typing import List, Optional

import torch
import torch.nn.functional as F

from utils.triton_kv_update import (
    triton_assemble_rope_pack,
    triton_commit_clean_history,
    triton_episodic_compress_gather,
    triton_episodic_write,
)

_ROLES = ("local", "anchor", "memory")


def _history_ranges(start, sink, window):
    pinned = min(start, sink)
    return range(pinned), range(max(pinned, start - window), start)


class _LayerHistory:

    def __init__(self, state, roles):
        self.state = weakref.proxy(state)
        st = state
        self.roles = tuple(roles)
        b, h, f = st.batch_size, len(roles), st.num_frame_per_block
        s, d = st.frame_seqlen, st.head_dim
        options = dict(device=st.device, dtype=st.dtype)
        self.counts = tuple(roles.count(role) for role in _ROLES)
        nl, na, nm = self.counts
        self.mem_heads = tuple(i for i, role in enumerate(roles) if role == "memory")
        self.mem_index = torch.tensor(self.mem_heads, dtype=torch.long, device=st.device)
        shape = (
            ("pinned", na, st.anchor_frames), ("anchor_recent", na, st.local_history_frames),
            ("local_recent", nl, st.local_history_frames), ("memory_sink", nm, st.memory_sink_frames),
            ("fast", nm, st.b_fast), ("episodic", nm, st.b_epi + 1), ("staging", nm, st.stage_capacity),
        )
        total_slots = sum(n * cap for _, n, cap in shape)
        self.bank_k, self.bank_v = (torch.empty(b, total_slots, s, d, **options) for _ in range(2))
        offsets = {}
        base = 0
        for name, n, cap in shape:
            offsets[name] = (base, cap)
            for kind, bank in (("k", self.bank_k), ("v", self.bank_v)):
                slab = bank[:, base:base + n * cap].view(b, n, cap, s, d)
                setattr(self, name + "_" + kind, slab)
            base += n * cap

        counts = [0, 0, 0]
        self.base_rows = []
        for role in roles:
            role_id = _ROLES.index(role)

            def offset(name):
                start, cap = offsets[name]
                return start + counts[role_id] * cap if cap else -1

            if role == "memory":
                slots = (offset("memory_sink"), -1, offset("fast"), offset("episodic"), offset("staging"))
            else:
                pin = offset("pinned") if role == "anchor" else -1
                slots = (pin, offset(role + "_recent"), -1, -1, -1)
            self.base_rows.append((*slots, *counts, role_id))
            counts[role_id] += 1
        self.base = torch.tensor(self.base_rows, device=st.device, dtype=torch.int32)

        budgets = (st.local_history_frames, st.anchor_frames + st.local_history_frames,
                   st.memory_sink_frames + st.b_epi + st.b_fast)
        self.max_frames = f + max(budgets)
        q_size = b * h * f * s
        kv_size = q_size + b * s * sum(n * c for n, c in zip(self.counts, budgets))
        if kv_size > torch.iinfo(torch.int32).max:
            raise ValueError("FlashAttention cumulative lengths exceed int32")
        self.q_packed = torch.empty(q_size, 1, d, **options)
        self.k_packed, self.v_packed = (torch.empty(kv_size, 1, d, **options) for _ in range(2))
        meta = dict(dtype=torch.int32, device=st.device)
        self.descriptor = torch.empty(b * h, self.max_frames, **meta)
        self.cu_qlen, self.cu_klen = (torch.empty(b * h + 1, **meta) for _ in range(2))
        self.descriptor_version = None
        self.size_key = None

    def packed_size(self, frames):
        st = self.state
        key = (st.version, frames)
        if self.size_key != key:
            nl, na, nm = self.counts
            t = st.frames_committed
            local = min(t, st.local_history_frames)
            anchor = min(t, st.anchor_frames + st.local_history_frames)
            memory = min(t, st.memory_sink_frames + st.b_fast)
            max_hist = max(local if nl else 0, anchor if na else 0, memory + max(st.num_epi) if nm else 0)
            total = st.batch_size * (st.num_heads * frames + nl * local + na * anchor + nm * memory)
            self.size = (max_hist + frames, (total + nm * sum(st.num_epi)) * st.frame_seqlen)
            self.size_key = key
        return self.size

    def history_slots(self, b, h):
        st = self.state
        t = st.frames_committed
        pin, recent, fast, epi, *_, role = self.base_rows[h]
        if role == 2:
            sinks, tail = _history_ranges(t, st.memory_sink_frames, st.b_fast)
            return ([pin + i for i in sinks] + [epi + slot for slot in st.epi_slot_map[b]]
                    + [fast + i % st.b_fast for i in tail])
        sinks, tail = _history_ranges(t, st.anchor_frames if role == 1 else 0, st.local_history_frames)
        return [pin + i for i in sinks] + [recent + i % st.local_history_frames for i in tail]

    def episode(self, b, slot):
        return self.episodic_k[b, :, slot], self.episodic_v[b, :, slot]

    def candidate(self, b, slot):
        return self.staging_k[b, :, slot], self.staging_v[b, :, slot]


class HeadForcingState:

    def __init__(
        self, head_types: List[List[str]], batch_size: int = 1, head_dim: int = 128,
        frame_seqlen: int = 1560, num_frame_per_block: int = 3, anchor_frames: int = 3,
        local_history_frames: int = 1, b_fast: int = 3, b_epi: int = 4, tau_novel: float = 0.95,
        record_interval: int = 3, dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cuda"), use_triton: bool = True, memory_sink_frames: int = 1,
    ):
        if (not head_types or not head_types[0] or any(len(row) != len(head_types[0]) for row in head_types)
                or min(batch_size, head_dim, frame_seqlen, num_frame_per_block, record_interval) < 1
                or head_dim % 2 or min(anchor_frames, local_history_frames, b_fast, b_epi, memory_sink_frames) < 0):
            raise ValueError("Invalid head profile, frame dimensions or cache capacities")
        aliases = {"sink": "anchor", "recent": "local"}
        self.head_types = [[aliases.get(role, role) for role in row] for row in head_types]
        if any(role not in _ROLES for row in self.head_types for role in row):
            raise ValueError("Unknown head role")
        self.batch_size, self.head_dim, self.frame_seqlen = batch_size, head_dim, frame_seqlen
        self.num_layers, self.num_heads = len(head_types), len(head_types[0])
        self.num_frame_per_block, self.record_interval = num_frame_per_block, record_interval
        self.anchor_frames, self.local_history_frames = anchor_frames, local_history_frames
        self.memory_sink_frames = memory_sink_frames
        self.b_fast, self.b_epi, self.tau_novel = b_fast, b_epi, tau_novel
        self.dtype, self.device, self.use_triton = dtype, torch.empty(0, device=device).device, use_triton
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Head Forcing supports FP32, FP16 and BF16")
        if use_triton and self.device.type != "cuda":
            raise ValueError("Use use_triton=False for CPU reference")
        self.total_mem_heads = sum(row.count("memory") for row in self.head_types)
        self.delay = 1 + math.ceil(b_fast / num_frame_per_block)
        max_inflight_blocks = 1 + max(b_fast, self.delay)
        self.stage_capacity = math.ceil(max_inflight_blocks / record_interval) if b_epi and self.total_mem_heads else 0
        self.layers = [_LayerHistory(self, row) for row in self.head_types]
        self.mem_layers = [(i, l) for i, l in enumerate(self.layers) if l.mem_heads]
        gpu = dict(device=self.device)
        self.epi_count_gpu = torch.empty(batch_size, dtype=torch.int32, **gpu)
        self.epi_map_gpu = torch.empty(batch_size, b_epi, dtype=torch.int32, **gpu)
        self.pooled_epi = torch.empty(batch_size, b_epi, self.total_mem_heads, head_dim, dtype=torch.float32, **gpu)
        self.sim_matrix = torch.empty(batch_size, b_epi, b_epi, dtype=torch.float32, **gpu)
        self.reset()

    def reset(self):
        self.frames_committed = 0
        self.version = 0
        self.block_starts = [0]
        self.pending = {}
        self.num_epi = [0] * self.batch_size
        self.has_summary = [False] * self.batch_size
        self.epi_slot_map = [[] for _ in range(self.batch_size)]
        self.epi_frame_ids = [[] for _ in range(self.batch_size)]
        self.epi_events = [{} for _ in range(self.batch_size)]
        self.stats = {"considered": 0, "admitted": 0, "rejected": 0, "compressed": 0}
        self.epi_map_gpu.fill_(-1)
        self.epi_count_gpu.zero_()
        self.sim_matrix.zero_()
        self.pooled_epi.zero_()
        for layer in self.layers:
            layer.descriptor_version = layer.size_key = None
            layer.staging_k.zero_()
            layer.staging_v.zero_()

    def get_budget_summary(self) -> dict:
        counts = {role: sum(row.count(role) for row in self.head_types) for role in _ROLES}
        f = self.num_frame_per_block
        per_role = dict(local=f + self.local_history_frames,
                        anchor=f + self.anchor_frames + self.local_history_frames,
                        memory=f + self.memory_sink_frames + self.b_fast + self.b_epi)
        slots = {role: n * per_role[role] for role, n in counts.items()}
        return {"counts": counts, "slots_per_head": per_role, "slots_by_role": slots,
                "total_logical_frame_slots": sum(slots.values())}

    def check_inputs(self, tensors):
        x = tensors[0]
        if (x.ndim != 4 or x.size(0) != self.batch_size or x.size(2) != self.num_heads or x.size(-1) != self.head_dim
                or x.size(1) % self.frame_seqlen or not 0 < x.size(1) <= self.num_frame_per_block * self.frame_seqlen
                or any(t.shape != x.shape or t.dtype != self.dtype or t.device != self.device for t in tensors)):
            raise ValueError("Expected matching [batch, complete frame tokens, heads, dim] in the cache dtype/device")
        return x.size(1) // self.frame_seqlen

    def assemble_and_pack(self, layer_idx: int, q_curr_sp: torch.Tensor, k_curr_sp: torch.Tensor,
                          v_curr: torch.Tensor, rope_tables: dict):
        return triton_assemble_rope_pack(self.layers[layer_idx], q_curr_sp, k_curr_sp, v_curr,
                                         rope_tables, self.use_triton)

    @torch.no_grad()
    def commit_clean_block(self, k_clean_sp_per_layer: List[torch.Tensor], v_clean_per_layer: List[torch.Tensor],
                           block_idx: int) -> None:
        if block_idx != len(self.block_starts) - 1:
            raise ValueError("Clean blocks must be committed once in chronological order")
        if len(k_clean_sp_per_layer) != self.num_layers or len(v_clean_per_layer) != self.num_layers:
            raise ValueError("Need clean K and V for every layer")
        frames = self.check_inputs((k_clean_sp_per_layer[0],))
        for k, v in zip(k_clean_sp_per_layer, v_clean_per_layer):
            if self.check_inputs((k, v)) != frames:
                raise ValueError("All layers must commit the same frames")
        if any(ready_frames <= self.frames_committed for ready_frames, _ in self.pending.values()):
            raise ValueError("Call maybe_update_episodic at the start of every block before commit")
        stage_slot = -1
        if (self.stage_capacity and block_idx % self.record_interval == 0
                and self.frames_committed >= self.memory_sink_frames):
            used_slots = {slot for _, slot in self.pending.values()}
            free_slots = [s for s in range(self.stage_capacity) if s not in used_slots]
            if not free_slots:
                raise ValueError("Call maybe_update_episodic at the start of every block before commit")
            stage_slot = free_slots[0]
        for l, k, v in zip(self.layers, k_clean_sp_per_layer, v_clean_per_layer):
            triton_commit_clean_history(l, k, v, self.frames_committed, stage_slot, self.use_triton)
        self.frames_committed += frames
        if stage_slot >= 0:
            self.pending[block_idx] = (self.frames_committed + self.b_fast, stage_slot)
        self.block_starts.append(self.frames_committed)
        self.version += 1

    def get_attention_frame_ids(self, sample_idx: int, layer_idx: int, block_idx: int) -> List[List[int]]:
        start = self.block_starts[block_idx]
        end = (self.block_starts[block_idx + 1] if block_idx + 1 < len(self.block_starts)
               else start + self.num_frame_per_block)
        current = list(range(start, end))
        anchor_pin, anchor_recent = _history_ranges(start, self.anchor_frames, self.local_history_frames)
        anchor = [*anchor_pin, *anchor_recent]
        local = list(range(max(0, start - self.local_history_frames), start))
        events = self.epi_events[sample_idx]
        last = next((j for j in reversed(events) if j <= block_idx), None)
        epi = [] if last is None else list(events[last])
        sinks, fast = _history_ranges(start, self.memory_sink_frames, self.b_fast)
        histories = {"local": local, "anchor": anchor, "memory": [*sinks, *epi, *fast]}
        return [histories[role] + current for role in self.head_types[layer_idx]]

    def _representative(self, sample, slot, staged=False):
        keys = [(l.candidate(sample, slot) if staged else l.episode(sample, slot))[0]
                for _, l in self.mem_layers]
        return F.normalize(torch.cat([k.float().mean(1) for k in keys]), dim=-1, eps=1e-8)

    def _write_candidate(self, b, src, dst):
        for _, l in self.mem_layers:
            triton_episodic_write(l, b, dst, *l.candidate(b, src), self.use_triton)

    def _choose_pair(self, b):
        n = self.num_epi[b]
        if n == 1:
            return 0, None
        sim = self.sim_matrix[b, :n, :n]
        if self.has_summary[b]:
            mean = (sim.sum(1) - sim.diagonal()) / (n - 1)
            return 0, 1 + int(mean[1:].argmax())
        forbidden = torch.ones_like(sim, dtype=torch.bool).tril()
        return divmod(int(sim.masked_fill(forbidden, -torch.inf).argmax()), n)

    def _compress(self, b, stage, first, second, spare, prompts):
        a = self.epi_slot_map[b][first]
        other = None if second is None else self.epi_slot_map[b][second]
        for i, l in self.mem_layers:
            candidate = l.candidate(b, stage)
            ka = l.episode(b, a)[0]
            kb = candidate[0] if other is None else l.episode(b, other)[0]
            tokens = F.normalize(torch.cat((ka, kb), dim=1).float(), dim=-1, eps=1e-8)
            score = (tokens * prompts[i][:, None, :]).sum(-1).mean(0)
            selected = torch.argsort(score, descending=True, stable=True)[:self.frame_seqlen].sort().values
            triton_episodic_compress_gather(l, b, a, other, selected, spare, self.use_triton, candidate=candidate)
        return self._representative(b, spare)

    def _prompt_keys(self, cache, b, lengths):
        if cache is None or len(cache) != self.num_layers:
            raise ValueError("Overflow needs the active cross-attention K cache for every memory layer")
        keys = {}
        for i, l in self.mem_layers:
            k = cache[i]["k"]
            if (k.ndim != 4 or k.size(0) != self.batch_size or k.shape[2:] != (self.num_heads, self.head_dim)
                    or k.device != self.device):
                raise ValueError("Expected prompt keys [B,text,H,D] on the state device")
            limit = k.size(1) if lengths is None else lengths[b]
            if not 0 <= limit <= k.size(1):
                raise ValueError("prompt_lens must be within the cached text")
            active = k[b, :limit].index_select(1, l.mem_index).float()
            pooled = active.sum(0) / max(1, limit)
            keys[i] = F.normalize(pooled, dim=-1, eps=1e-8)
        return keys

    def _publish(self, b, slots, ids, block_idx):
        n = len(slots)
        self.epi_slot_map[b] = slots
        self.epi_frame_ids[b] = ids
        self.epi_events[b][block_idx] = tuple(ids)
        self.num_epi[b] = n
        self.epi_map_gpu[b, :n] = torch.as_tensor(slots, dtype=torch.int32, device=self.device)
        self.epi_count_gpu[b] = n

    @torch.no_grad()
    def maybe_update_episodic(self, block_idx: int, crossattn_cache: List[dict],
                              prompt_lens: Optional[torch.Tensor] = None) -> dict:
        decisions = []
        result = {"block_idx": block_idx, "source_block_idx": None, "samples": decisions}
        ready_sources = sorted(
            src_idx for src_idx, (ready_frames, _) in self.pending.items()
            if ready_frames <= self.frames_committed
        )
        if not ready_sources:
            return result
        if block_idx != len(self.block_starts) - 1:
            raise ValueError("A staged candidate must be considered before the next clean commit")
        source = ready_sources[0]
        _, stage = self.pending[source]
        frame_id = self.block_starts[source]
        result["source_block_idx"] = source
        plans = []
        lengths = None if prompt_lens is None else torch.as_tensor(prompt_lens).reshape(-1).tolist()
        if lengths is not None and len(lengths) != self.batch_size:
            raise ValueError("Expected one prompt length per sample")
        for b, n in enumerate(self.num_epi):
            u = self._representative(b, stage, staged=True)
            scores = (self.pooled_epi[b, :n] * u).sum(-1).mean(-1)
            delta = float(scores.max()) if n else -1.0
            admit = n == 0 or delta < self.tau_novel
            overflow = admit and n == self.b_epi
            prompts = self._prompt_keys(crossattn_cache, b, lengths) if overflow else None
            pair = self._choose_pair(b) if overflow else None
            decisions.append({"sample_idx": b, "delta": delta, "admitted": admit, "merged": pair})
            plans.append((u, scores, admit, pair, prompts))

        for b, (u, scores, admit, pair, prompts) in enumerate(plans):
            self.stats["considered"] += 1
            if not admit:
                self.stats["rejected"] += 1
                continue
            slots, ids, n = self.epi_slot_map[b], self.epi_frame_ids[b], self.num_epi[b]
            spare = next(slot for slot in range(self.b_epi + 1) if slot not in slots)
            pool = self.pooled_epi[b]
            sim = self.sim_matrix[b]
            if pair is None:
                self._write_candidate(b, stage, spare)
                pool[n].copy_(u)
                sim[n, :n].copy_(scores)
                sim[:n, n].copy_(scores)
                sim[n, n] = u.square().sum(-1).mean()
                new_slots, new_ids = slots + [spare], ids + [frame_id]
            else:
                first, second = pair
                summary = self._compress(b, stage, first, second, spare, prompts)
                keep = [idx for idx in range(n) if idx not in pair]
                new_slots = [spare] + [slots[idx] for idx in keep]
                new_ids = [-100] + [ids[idx] for idx in keep]
                if second is not None:
                    self._write_candidate(b, stage, slots[first])
                    new_slots.append(slots[first])
                    new_ids.append(frame_id)
                    if keep:
                        pool[1:1 + len(keep)].copy_(pool[keep])
                    pool[n - 1].copy_(u)
                pool[0].copy_(summary)
                for row in range(n):
                    sim[row, :n].copy_((pool[:n] * pool[row]).sum(-1).mean(-1))
                self.has_summary[b] = True
                self.stats["compressed"] += 1
            self._publish(b, new_slots, new_ids, block_idx)
            self.stats["admitted"] += 1
        del self.pending[source]
        self.version += 1
        return result
