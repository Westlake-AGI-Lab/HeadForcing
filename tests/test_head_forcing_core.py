import json
import math
import unittest
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F

from utils.memory_update_utils import HeadForcingState
from utils.triton_kv_update import (
    apply_spatial_rope,
    apply_temporal_rope_ref,
    build_wan_rope_tables,
    triton_episodic_compress_gather,
    triton_episodic_write,
)
from wan.modules.attention import flash_attention_varlen


CUDA = torch.device("cuda")
ROLES = [["memory", "anchor", "local", "memory"], ["local", "anchor", "local", "anchor"]]


def _rope_params(length, dim):
    powers = torch.arange(0, dim, 2, dtype=torch.float64) / dim
    angles = torch.arange(length, dtype=torch.float64)[:, None] / (10000.0 ** powers)
    return torch.polar(torch.ones_like(angles), angles)


def _causal_rope_apply(x, grid, freqs, start_frame):
    pairs = x.size(-1) // 2
    spatial = pairs // 3
    ft, fh, fw = freqs.split((pairs - 2 * spatial, spatial, spatial), dim=1)
    out = x.clone()
    for b, (f, h, w) in enumerate(grid.tolist()):
        t, y, z = torch.meshgrid(*(torch.arange(n, device=x.device) for n in (f, h, w)), indexing="ij")
        phases = torch.cat((ft[start_frame + t], fh[y], fw[z]), -1).reshape(f*h*w, 1, pairs)
        values = torch.view_as_complex(x[b, :f*h*w].double().reshape(f*h*w, -1, pairs, 2))
        out[b, :f*h*w] = torch.view_as_real(values * phases).flatten(-2)
    return out


def state(roles=ROLES, **kw):
    options = dict(batch_size=2, head_dim=32, frame_seqlen=5, dtype=torch.float32, device=CUDA)
    return HeadForcingState(roles, **dict(options, **kw))


def inputs(st, text=False):
    length = 4 if text else st.frame_seqlen * st.num_frame_per_block
    return torch.randn(st.batch_size, length, st.num_heads, st.head_dim, device=CUDA, dtype=st.dtype)


def cache(st):
    return [{"k": inputs(st, text=True)} for _ in st.layers]


def poison(st):
    for l in st.layers:
        l.bank_k.fill_(torch.nan)
        l.bank_v.fill_(torch.nan)


def maxerr(a, b):
    return float((a.float() - b.float()).abs().max())


def check_sim(test, st):
    worst = 0.
    for b, slots in enumerate(st.epi_slot_map):
        if not slots:
            continue
        n = len(slots)
        test.assertEqual(len(set(slots)), n)
        residents = []
        for slot in slots:
            means = [l.episodic_k[b, :, slot].double().mean(1) for _, l in st.mem_layers]
            residents.append(F.normalize(torch.cat(means), dim=-1, eps=1e-8))
        pooled = torch.stack(residents)
        sim = torch.einsum("ihd,jhd->ij", pooled, pooled) / st.total_mem_heads
        worst = max(worst, maxerr(st.sim_matrix[b, :n, :n], sim), maxerr(st.pooled_epi[b, :n], pooled))
        test.assertLess(worst, 1e-5)
    return worst


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class HeadForcingCore(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261210)

    def test_wan_factorization_and_gathered_summary(self):
        tab = build_wan_rope_tables(30, 12, 12, device=CUDA)
        ct, ch, cw = (tab["c_" + axis] for axis in "thw")
        self.assertEqual((ct, ch, cw), (22, 21, 21))
        freqs = torch.cat([_rope_params(30, 2 * c) for c in (ct, ch, cw)], 1).to(CUDA)
        for axis in "thw":
            for trig in ("cos_", "sin_"):
                self.assertEqual(tab[trig + axis].dtype, torch.float32)
        grid = torch.tensor([[3, 3, 4], [3, 2, 6]], device=CUDA)
        for dtype, tol in ((torch.float32, 1.e-6), (torch.bfloat16, 0.008), (torch.float16, 0.001)):
            x = torch.randn(2, 36, 3, 128, device=CUDA, dtype=dtype)
            sp = apply_spatial_rope(x, grid, tab)
            self.assertTrue(torch.equal(sp[..., :2*ct], x[..., :2*ct]))
            pos = torch.arange(7, 10, device=CUDA)
            full = apply_temporal_rope_ref(sp, pos, tab, 12)
            expected = _causal_rope_apply(x, grid, freqs, start_frame=7)
            error = maxerr(full, expected)
            self.assertLessEqual(error, tol)
            self.assertTrue(torch.equal(full[..., 2*ct:], sp[..., 2*ct:]))

            indices = torch.tensor([29, 0, 19, 5, 33, 8, 24, 7, 21, 31, 14, 2], device=CUDA)
            summary = apply_temporal_rope_ref(sp[:, indices], pos[:1], tab, 12)
            one_frame = grid.clone()
            one_frame[:, 0] = 1
            oracle = torch.cat([
                _causal_rope_apply(x[:, off:off+12], one_frame, freqs, start_frame=7)
                for off in (0, 12, 24)], dim=1)[:, indices]
            gathered_err = maxerr(summary, oracle)
            self.assertLessEqual(gathered_err, tol)
            self.assertTrue(torch.equal(summary[..., 2*ct:], sp[:, indices, :, 2*ct:]))
            print(f"Wan {dtype}: intact={error:.9g}, gathered={gathered_err:.9g}")
        padded = torch.randn(2, 42, 1, 128, device=CUDA)
        self.assertTrue(torch.equal(apply_spatial_rope(padded, grid, tab)[:, 36:], padded[:, 36:]))

    def test_80_block_rollouts_with_and_without_memory_sink(self):
        profiles = Path(__file__).resolve().parents[1] / "configs" / "head_profiles"
        settings = (("self_forcing", 3, (2898, 3096)), ("longlive", 4, (3096, 3294)))
        for (name, fast, budgets), sink in product(settings, (0, 1)):
            with (profiles / f"{name}_profile.json").open() as profile:
                rows = json.load(profile)["head_types"]
            options = {} if sink else {"memory_sink_frames": 0}
            st = state(rows, b_fast=fast, frame_seqlen=2, **options)
            budget = st.get_budget_summary()
            self.assertEqual(st.memory_sink_frames, sink)
            self.assertEqual(budget["total_logical_frame_slots"], budgets[sink])
            self.assertEqual(budget["slots_per_head"]["memory"], 7 + fast + sink)
            self.assertEqual(budget["counts"], {"anchor": 90, "local": 72, "memory": 198})
            poison(st)
            s, d, h = st.frame_seqlen, st.head_dim, st.num_heads
            tab = build_wan_rope_tables(head_dim=d, device=CUDA)
            prompt = [{"k": torch.zeros(2, 1, h, d, device=CUDA)}] * len(rows)
            epis = [[], []]
            for n in range(80):
                start = 3 * n
                src = n - 1 - math.ceil(fast / 3)
                due = src * 3 >= sink and src % 3 == 0
                dec = st.maybe_update_episodic(n, prompt)
                self.assertEqual(dec["source_block_idx"], src if due else None)
                if due:
                    if not epis[0]:
                        epis[0] = [3 * src]
                    if len(epis[1]) == 4:
                        epis[1] = [-100] + epis[1][2:]
                    epis[1].append(3 * src)
                current = list(range(start, start+3))
                key = torch.zeros(2, 3*s, h, d, device=CUDA)
                key[0, ..., 0] = 1.
                key[1, ..., n // 3] = 1.
                ids = torch.arange(start, start+3, device=CUDA).repeat_interleave(s)
                value = (ids[None, :, None, None] + torch.arange(h, device=CUDA)[None, None, :, None] * 256
                         + torch.arange(2, device=CUDA)[:, None, None, None] * 5000).expand_as(key).float()
                expected_all = []
                for b in range(2):
                    memory_pin = list(range(min(sink, start)))
                    fast_ids = list(range(max(sink, start-fast), start))
                    pinned = list(range(min(start, 3)))
                    recent = [start-1] if start else []
                    anchor = pinned + ([start-1] if start > 3 else [])
                    expected_all.append(dict(memory=memory_pin + epis[b] + fast_ids + current, anchor=anchor + current,
                                             local=recent + current))
                    for layer, roles in enumerate(rows):
                        self.assertEqual(st.get_attention_frame_ids(b, layer, n),
                                         [expected_all[b][r] for r in roles])
                for idx in (0, 1 + n % 29):
                    q, k, v, cq, ck, mq, mk = st.assemble_and_pack(idx, key, key, value, tab)
                    expected, cu = [], [0]
                    for b in range(2):
                        for head, role in enumerate(rows[idx]):
                            hist = expected_all[b][role]
                            expected.extend(5000*b + 256*head + (epis[0][0] if i == -100 else i)
                                            for i in hist for _ in range(s))
                            cu.append(cu[-1] + len(hist)*s)
                    self.assertEqual(ck.tolist(), cu)
                    self.assertEqual(cq.tolist(), [i*3*s for i in range(2*h+1)])
                    self.assertEqual((mq, mk), (3*s, max(b-a for a,b in zip(cu, cu[1:]))))
                    self.assertTrue(torch.isfinite(k).all() and torch.isfinite(q).all())
                    self.assertEqual(v[:, 0, 0].tolist(), expected)
                st.commit_clean_block([key] * len(rows), [value] * len(rows), n)
            self.assertTrue(st.has_summary[1])
            self.assertFalse(st.has_summary[0])
            check_sim(self, st)

    def test_novelty_reject_reject_accept_and_global_head_weighting(self):
        rows = [["memory", "local", "local"], ["memory", "memory", "memory"]]
        st = state(rows, batch_size=1, b_fast=0, b_epi=4, tau_novel=1., record_interval=1, memory_sink_frames=0)
        diagnostics = []
        for n in range(4):
            clean = [torch.zeros_like(inputs(st)) for _ in rows]
            clean[0][..., 0] = 1.
            clean[1][..., int(n == 3)] = 1.
            st.commit_clean_block(clean, clean, n)
            diagnostics.append(st.maybe_update_episodic(n+1, None)["samples"][0])
            self.assertEqual(st.maybe_update_episodic(n+1, None)["samples"], [])
        self.assertEqual([r["admitted"] for r in diagnostics], [True, False, False, True])
        self.assertEqual([r["delta"] for r in diagnostics], [-1., 1., 1., .25])
        self.assertEqual(st.epi_frame_ids, [[0, 9]])
        self.assertEqual(st.stats, dict(considered=4, admitted=2, rejected=2, compressed=0))
        check_sim(self, st)

    def test_first_and_repeated_overflow(self):
        st = state([["memory"]], batch_size=1, b_epi=4, b_fast=0, record_interval=1, tau_novel=1.1,
                   memory_sink_frames=0)
        prompt = cache(st)
        prompt[0]["k"].zero_()[..., 0] = 1.
        pairs = []
        worst = 0.
        for n, angle in enumerate((20, 0, 50, 1, 200, 90)):
            x = inputs(st).zero_()
            x[..., 0], x[..., 1] = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            st.commit_clean_block([x], [torch.full_like(x, n)], n)
            diag = st.maybe_update_episodic(n+1, prompt)
            pairs.append(diag["samples"][0]["merged"])
            worst = max(worst, check_sim(self, st))
            if n == 4:
                self.assertEqual(st.epi_frame_ids, [[-100, 0, 6, 12]])
                mat = st.sim_matrix[0, 1:, 1:]
                self.assertEqual(int((mat.sum(1)-mat.diagonal()).argmax()) + 1, 2)
        self.assertEqual(pairs[-2:], [(1, 3), (0, 1)])
        self.assertEqual(st.epi_frame_ids, [[-100, 6, 12, 15]])
        print(f"Physical-slot FP64 similarity oracle max error={worst:.9g}")

    def test_prompt_length_and_content_choose_different_tokens(self):
        st = state([["local", "memory", "memory"], ["memory", "anchor", "memory"]],
                   batch_size=3, frame_seqlen=4, b_fast=0, b_epi=1, record_interval=1, tau_novel=1.1,
                   memory_sink_frames=0)
        prompt = cache(st)
        for i, l in st.mem_layers:
            p = prompt[i]["k"]
            p.fill_(torch.nan)
            for h in l.mem_heads:
                p[:, :, h] = 0
                p[:, 0, h, i] = 1
                p[:, 1:, h, 1-i] = 1
                p[2, 0, h, i], p[2, 0, h, 1-i] = 0, 1
        for n in range(2):
            keys, vals = [], []
            for i, l in st.mem_layers:
                x = torch.zeros_like(inputs(st))
                x[:, ::2, :, 0], x[:, 1::2, :, 1] = 1, 1
                tag = torch.arange(12, device=CUDA)[None, :, None, None] + 100*n + 1000*i
                keys.append(x)
                vals.append(tag.expand_as(x).float().contiguous())
            st.commit_clean_block(keys, vals, n)
            st.maybe_update_episodic(n+1, prompt, torch.tensor([1, 4, 1], device=CUDA))
        for i, l in st.mem_layers:
            for b in range(3):
                k, v = l.episode(b, st.epi_slot_map[b][0])
                pick = i if b == 0 else 1-i
                expected = torch.tensor([pick, pick+2, 100+pick, 102+pick], device=CUDA) + 1000*i
                self.assertTrue(torch.equal(v[:, :, 0], expected.expand(len(l.mem_heads), -1)))
                self.assertTrue(torch.all(k[:, :, pick] == 1))
        self.assertEqual(st.epi_frame_ids, [[-100], [-100], [-100]])
        check_sim(self, st)


    def test_gpu_kernel_parity_and_immutable_denoising_history(self):
        for dtype in (torch.bfloat16, torch.float32):
            states = [state(dtype=dtype, use_triton=mode, b_epi=2, b_fast=2, record_interval=1,
                            tau_novel=1.1, head_dim=30, frame_seqlen=19) for mode in (True, False)]
            for st in states:
                poison(st)
            st = states[0]
            tab = build_wan_rope_tables(head_dim=st.head_dim, device=CUDA)
            prompt = cache(st)
            worst_sim = 0.
            for n in range(8):
                decisions = [s.maybe_update_episodic(n, prompt) for s in states]
                self.assertEqual(decisions[0], decisions[1])
                clean, values = [], []
                for i in range(st.num_layers):
                    q = inputs(st).transpose(1, 2).contiguous().transpose(1, 2)
                    k = torch.randn(*q.shape[:-1], q.size(-1)*2, device=CUDA, dtype=dtype)[..., ::2]
                    v = inputs(st).transpose(0, 2).contiguous().transpose(0, 2)
                    clean.append(k)
                    values.append(v)
                    tr, ref = [s.assemble_and_pack(i, q, k, v, tab) for s in states]
                    for a, b in zip(tr[:3], ref[:3]):
                        self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
                    for a, b in zip(tr[3:5], ref[3:5]):
                        self.assertTrue(a.is_contiguous() and a.is_cuda and a.dtype == torch.int32)
                        self.assertTrue(torch.equal(a, b))
                    self.assertEqual(tr[5:], ref[5:])
                if n == 7:
                    before = [t.view(torch.uint8).clone() for l in st.layers for t in (l.bank_k, l.bank_v)]
                    before_meta = [t.clone() for t in (st.sim_matrix, st.pooled_epi, st.epi_map_gpu, st.epi_count_gpu)]
                    scratch = [[t.data_ptr() for t in (l.q_packed, l.k_packed, l.v_packed, l.cu_qlen,
                                                       l.cu_klen, l.descriptor)] for l in st.layers]
                    for _ in range(4):
                        for i in range(st.num_layers):
                            fresh = inputs(st)
                            packed = st.assemble_and_pack(i, fresh, fresh, fresh, tab)
                            self.assertEqual([t.data_ptr() for t in packed[:5]], scratch[i][:5])
                            self.assertEqual(st.layers[i].descriptor.data_ptr(), scratch[i][5])
                    after = [t.view(torch.uint8) for l in st.layers for t in (l.bank_k, l.bank_v)]
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, after)))
                    self.assertTrue(all(torch.equal(a, b) for a,b in zip(
                        before_meta, (st.sim_matrix, st.pooled_epi, st.epi_map_gpu, st.epi_count_gpu))))
                for s in states:
                    s.commit_clean_block(clean, values, n)
                    worst_sim = max(worst_sim, check_sim(self, s))
                for a, b in zip(states[0].layers, states[1].layers):
                    self.assertTrue(torch.equal(a.bank_k.view(torch.uint8), b.bank_k.view(torch.uint8)))
                    self.assertTrue(torch.equal(a.bank_v.view(torch.uint8), b.bank_v.view(torch.uint8)))
            self.assertEqual(st.stats["compressed"], 6)
            print(f"Kernels {dtype}: commit/write/gather/pack bit-exact, sim={worst_sim:.9g}")
            ptrs = [[x.data_ptr() for x in (l.bank_k, l.bank_v, l.descriptor, l.q_packed)] for l in st.layers]
            st.reset()
            self.assertEqual(st.num_epi, [0, 0])
            self.assertEqual(st.pending, {})
            self.assertTrue(torch.all(st.epi_map_gpu == -1))
            self.assertEqual(st.stats["considered"], 0)
            self.assertEqual(st.get_attention_frame_ids(0, 0, 0), [[0, 1, 2]] * 4)
            for l, saved in zip(st.layers, ptrs):
                self.assertEqual([x.data_ptr() for x in (l.bank_k, l.bank_v, l.descriptor, l.q_packed)], saved)
                self.assertEqual(l.staging_k.count_nonzero().item(), 0)
                fresh = inputs(st)
                self.assertTrue(torch.isfinite(st.assemble_and_pack(st.layers.index(l), fresh, fresh, fresh, tab)[1]).all())

    def test_packed_flash_attention_against_independent_sdpa(self):
        rows = [["local", "memory", "anchor"]]
        st = state(rows, dtype=torch.float16, b_fast=2, b_epi=3, record_interval=1, tau_novel=0.5)
        tab = build_wan_rope_tables(head_dim=st.head_dim, device=CUDA)
        s, d = st.frame_seqlen, st.head_dim
        raw_k, raw_v = [], []
        for n in range(5):
            st.maybe_update_episodic(n, None)
            k, v = inputs(st), inputs(st) * .1
            k[:, :, 1] = 0
            k[0, :, 1, 0], k[1, :, 1, n] = 1, 1
            for b in range(2):
                for h in range(3):
                    v[b, :, h] += b*3 + h + n*.1
                    v[b, :, h, 0] = b*3 + h
            raw_k.extend(k.split(s, 1))
            raw_v.extend(v.split(s, 1))
            if n < 4:
                st.commit_clean_block([k], [v], n)
        self.assertEqual(st.num_epi, [1, 2])
        q = inputs(st)
        args = st.assemble_and_pack(0, q, k, v, tab)
        actual = flash_attention_varlen(*args, causal=False, version=2, dtype=torch.float16)
        expected, values = [], []
        for b in range(2):
            for h in range(3):
                hist = [[11], ([0, 3] if b == 0 else [0, 3, 6]) + [10, 11], [0, 1, 2, 11]][h]
                ids = hist + [12, 13, 14]
                all_k = torch.cat([raw_k[j][b:b+1, :, h:h+1] for j in ids], dim=1)
                vv = torch.cat([raw_v[j][b:b+1, :, h:h+1] for j in ids], dim=1)
                pos = torch.arange(len(ids), device=CUDA)
                q1 = apply_temporal_rope_ref(q[b:b+1, :, h:h+1], pos[-3:], tab, s)
                k1 = apply_temporal_rope_ref(all_k, pos, tab, s)
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    out = F.scaled_dot_product_attention(q1.transpose(1,2).float(), k1.transpose(1,2).float(),
                                                         vv.transpose(1,2).float(), is_causal=False)
                expected.append(out[0].transpose(0,1))
                values.append(vv[0])
        self.assertTrue(torch.equal(args[2], torch.cat(values)))
        expected = torch.cat(expected)
        error = maxerr(actual, expected)
        self.assertLess(error, .004)
        self.assertTrue(torch.equal(actual[:, :, 0], expected[:, :, 0].round().half()))
        print(f"Packed FA2 vs independent per-sequence FP32 math SDPA max error={error:.9g}")

    def test_episodic_gather_arbitrary_indices_and_spare_isolation(self):
        st = state([["memory", "local", "memory"]], frame_seqlen=17, b_epi=3)
        l = st.layers[0]
        for b in range(2):
            for slot in range(3):
                k, v = (torch.randn(17, 2, 32, device=CUDA).transpose(0, 1) for _ in range(2))
                triton_episodic_write(l, b, slot, k, v)
                self.assertTrue(torch.equal(l.episode(b, slot)[0], k))
                self.assertTrue(torch.equal(l.episode(b, slot)[1], v))
        before = [t.clone() for t in (l.episodic_k, l.episodic_v)]
        for dtype in (torch.int64, torch.int32):
            indices = torch.tensor([33, 0, 1, 0, 17, 31, 2, 3, 27, 22, 11, 8, 19, 22, 2, 16, 12],
                                   dtype=dtype, device=CUDA)
            triton_episodic_compress_gather(l, 1, 2, 0, indices, 3)
            for original, slab in zip(before, (l.episodic_k, l.episodic_v)):
                expected = torch.cat((original[1, :, 2], original[1, :, 0]), 1).index_select(1, indices)
                self.assertTrue(torch.equal(slab[1, :, 3], expected))
                self.assertTrue(torch.equal(slab[1, :, :3], original[1, :, :3]))
                self.assertTrue(torch.equal(slab[0].view(torch.uint8), original[0].view(torch.uint8)))
        with self.assertRaises(ValueError):
            triton_episodic_compress_gather(l, 1, 2, 0, indices, 2)

    def test_short_blocks_disabled_banks_and_legacy_head_types(self):
        rows = [["recent", "sink", "memory"]]
        tab = build_wan_rope_tables(head_dim=32, device=CUDA)
        cases = ((0, 0, 0, 0), (1, 0, 2, 4), (0, 2, 4, 2))
        for (fast, epi, anchor, recent), mode in product(cases, (True, False)):
            st = state(rows, b_epi=epi, b_fast=fast, anchor_frames=anchor, local_history_frames=recent,
                       frame_seqlen=3, record_interval=2, tau_novel=-1, use_triton=mode)
            poison(st)
            start = 0
            for n, nf in enumerate((2, 3, 1, 3, 2, 3)):
                st.maybe_update_episodic(n, None)
                q = inputs(st)[:, :nf*3]
                v = torch.arange(start, start+nf, device=CUDA).repeat_interleave(3)[None, :, None, None]
                v = v.expand_as(q).float()
                packed = st.assemble_and_pack(0, q, q, v, tab)
                observed = packed[2][:, 0, 0].tolist()
                prior = list(range(start))
                ids = [prior[max(0, start-recent):], prior[:anchor] + prior[max(anchor, start-recent):],
                       prior[:1] + ([5] if n >= 3 and epi else []) + prior[max(1, start-fast):]]
                expected = [i for _ in range(2) for head in ids for i in head + list(range(start, start+nf))
                            for _ in range(3)]
                self.assertEqual(observed, expected)
                st.commit_clean_block([q], [v], n)
                start += nf
        st = state([["recent", "sink"]], b_epi=3, b_fast=4)
        for n in range(4):
            q = inputs(st)
            self.assertEqual(st.maybe_update_episodic(n, None)["samples"], [])
            st.commit_clean_block([q], [q], n)
        self.assertEqual(st.pending, {})
        self.assertEqual(st.total_mem_heads, 0)

    def test_short_commits_pin_sink_and_promote_at_source_end_plus_fast(self):
        with self.assertRaises(ValueError):
            state(memory_sink_frames=-1)
        tab = build_wan_rope_tables(head_dim=32, device=CUDA)
        for sink, mode in product((1, 4), (True, False)):
            st = state([["memory"]], batch_size=1, frame_seqlen=1, b_fast=4, b_epi=2,
                       record_interval=2, tau_novel=1.1, memory_sink_frames=sink, use_triton=mode)
            poison(st)
            layer = st.layers[0]
            due = {7: 2, 9: 4} if sink == 1 else {9: 4}
            episodic = []
            start = 0
            for n, frames in enumerate((1, 2, 2, 1, 1, 1, 1, 1, 1, 1)):
                update = st.maybe_update_episodic(n, None)
                self.assertEqual(update["source_block_idx"], due.get(n))
                if n in due:
                    episodic.append({2: 3, 4: 6}[due[n]])
                self.assertEqual(st.epi_frame_ids[0], episodic)
                end = start + frames
                frames_now = list(range(start, end))
                values = torch.arange(start, end, device=CUDA).view(1, frames, 1, 1).expand(1, frames, 1, 32).float()
                packed = st.assemble_and_pack(0, values, values, values, tab)
                ids = [*range(min(sink, start)), *episodic, *range(max(sink, start-4), start), *frames_now]
                self.assertEqual(packed[2][:, 0, 0].tolist(), ids)
                st.commit_clean_block([values], [values], n)
                self.assertEqual(st.get_attention_frame_ids(0, 0, n), [ids])
                held = min(sink, end)
                self.assertEqual(layer.memory_sink_v[0, 0, :held, 0, 0].tolist(), list(range(held)))
                self.assertFalse((layer.fast_v < sink).any().item())
                self.assertEqual(n in st.pending, start >= sink and n % 2 == 0)
                start = end


if __name__ == "__main__":
    unittest.main()
