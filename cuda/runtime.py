"""Run a Qwen3-style model (also Llama, Mistral and Phi-3/Phi-4 layouts) with its weights compressed on the GPU and decompressed
on the fly, one unit (a layer's seven matrices, the embedding, the LM head) just
before it is used: the way a DFloat11 runtime works.

Two options on top, to measure what they buy:

- pipeline: decompress unit k+1 on a second CUDA stream while unit k computes,
  alternating two buffers per kind of unit. Events guarantee a buffer is never
  overwritten while its previous user may still be reading it.
- cache_gb: keep as many units as fit in this budget decompressed permanently.

Formats: "df11" (official kernel) and "idx8" (this repo's kernel, v3 by default).

Mixture-of-experts models (Qwen3-MoE, compressed with arch/qwen3-moe.toml: one unit
per expert) decompress only the experts the router picks, in one of two ways:

- experts="grouped" (idx8 only): one kernel launch per layer decodes the routed
  experts, read from the router's output on the GPU, into a layer-sized buffer in
  transformers' layout; transformers' own grouped_mm forward then runs unchanged.
  No host round trip. The prefill, which routes to every expert, decodes all.
- experts="loop": transformers' "eager" loop with the weights fetched per expert;
  cache_gb is then an LRU cache of decompressed experts.

Either way the model computes exactly what BF16 with the same experts
implementation computes, except with fused= (below), which rounds its sums
differently from cuBLAS.

fused=4, 2 or 3 (the kernel variant; 4, which loads the sign/mantissa bytes before decoding,
is the default of e2e.py's "+fused" since 2026-09-29 (exactly variant 2's outputs on Llama-8B);
idx8, kernel v4, 3 symbols; no pipelining, no cache): a step that feeds
one token runs each linear layer as kernels.FusedMatvec2 (or kernels.FusedMatvecAny when
in_features is not a multiple of 2048), which decodes the weights inside the matvec and
never writes them; when the hidden size is not a multiple of 2048 the embedding is decoded
once at load and kept in BF16. Longer inputs (the prompt) decode the unit
and use F.linear as before. Its outputs are rounded differently from cuBLAS', so
its tokens may differ from BF16's. On a mixture-of-experts model (grouped experts)
the routed experts of a one-token step run as kernels.FusedMoE, picked on the GPU
from the router's output; that path never calls transformers' grouped_mm, so the
step can be captured as a CUDA graph.

graph=True makes one forward pass capturable as a CUDA graph (e2e.py
measure_graph): each pass starts from no pending events, the decode stream is
forked from the model's stream at the first unit, and the last unit does not
prefetch the next pass's first, so the decode stream is joined again at the end.
"""
from collections import OrderedDict

import math

import cupy as cp
import torch.nn.functional as F
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from kernels import Df11Unit, FusedMatvec2, FusedMatvecAny, FusedMoE, Idx8Multi, Idx8Unit
from units import DF11_FIELDS, IDX8_FIELDS, Dir, idx8_index, load_unit, unit_weight_names, words_be

UNIT_SUFFIXES = set(DF11_FIELDS) | set(IDX8_FIELDS) | {"split_positions"}

_TORCH = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
          "I64": torch.int64, "U8": torch.uint8}


def _cupy_u16(t):
    """A torch tensor's memory as a cupy uint16 array (zero copy)."""
    return cp.from_dlpack(t.view(torch.int16)).view(cp.uint16)


class CompressedModel:
    def __init__(self, source, packed, fmt, pipeline=False, cache_gb=0.0, device="cuda", experts="grouped",
                 embed_rows=True, kernel=3, syms=3, graph=False, fused=False, h5=None, v4x="", threads=0):
        self.fmt, self.pipeline, self.experts_mode, self.graph = fmt, pipeline, experts, graph
        self.fused = fused
        self.h5 = dict(h5 or {})       # variant 5 knobs (FusedMatvec2: persistent, prefetch, minb, pair, carveout)
        assert not self.h5 or fused == 5, "h5 knobs are for fused=5"
        assert fused in (0, 2, 3, 4, 5), "fused is 0 (off) or the kernel variant, 2, 3, 4 or 5"
        assert not fused or (fmt == "idx8" and kernel == 4 and syms == 3 and not pipeline and cache_gb == 0), \
            "fused needs idx8, kernel v4 with 3 symbols, no pipelining and no cache"
        cfg = AutoConfig.from_pretrained(source)
        # Row decoding starts at a row, so a row must be whole superblocks (32 blocks
        # of 64 weights); otherwise (e.g. Qwen3-14B, hidden size 5,120) decode it all.
        self.embed_rows = embed_rows and fmt == "idx8" and kernel >= 2 and cfg.hidden_size % (32 * 64) == 0
        # The fused path runs linear layers only, so the embedding is decoded by rows; when
        # its rows are not whole superblocks, it is decoded once at load and kept in BF16
        # (costs vocab x hidden x 2 bytes of GPU memory).
        self.embed_resident = bool(fused) and not self.embed_rows
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        d = Dir(packed)
        # df11pack leaves a tied embedding raw (one matrix for the embedding and the LM head,
        # e.g. Qwen3-0.6B and 1.7B): such a unit is loaded as plain BF16, not decoded.
        packed_units = set(d.units())
        if "model.embed_tokens" not in packed_units:
            self.embed_rows = self.embed_resident = False

        # Everything not compressed: norms, and whatever df11pack left raw.
        sd = {}
        for name in d.names():
            if name.rsplit(".", 1)[-1] in UNIT_SUFFIXES:
                continue
            *_, v = d.index[name]
            raw = torch.frombuffer(bytearray(d.read(name).tobytes()), dtype=torch.uint8)
            dt = _TORCH[v["dtype"]]
            sd[name] = (raw.view(torch.int16).view(dt) if dt == torch.bfloat16 else raw.view(dt)) \
                .reshape(v["shape"]).to(device)
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        assert not unexpected, unexpected[:5]
        tied = getattr(cfg, "tie_word_embeddings", False) and "lm_head" not in packed_units
        if tied:
            model.lm_head.weight = model.model.embed_tokens.weight

        # Buffers created on the meta device (rotary tables) must be rebuilt.
        rot = model.model.rotary_emb
        model.model.rotary_emb = type(rot)(config=cfg, device=device)

        # Units, in the order a forward pass uses them. Experts are kept apart.
        fields = IDX8_FIELDS if fmt == "idx8" else DF11_FIELDS

        def decoder(u):
            t = load_unit(d, u, fields)
            # The embedding decodes rows (decode_idx8_rows), which always stage and keep the table in shared memory:
            # it keeps the default threads and kernel, so v4x/threads apply to the full-unit decodes (MI300X, 2026-11-26:
            # 768 threads asked 68,608 B there).
            emb = u == "model.embed_tokens" and self.embed_rows
            return Idx8Unit(t, idx8_index(t), words_be(t["encoded_exponent"]), version=kernel,
                            threads=(0 if emb else threads) or (512 if kernel >= 3 else 256), syms=syms,
                            v4x="" if emb else v4x) \
                if fmt == "idx8" else Df11Unit(t)
        self.moe = getattr(cfg, "num_experts", 0) > 0
        layer_unit = "model.layers.{}.self_attn" if self.moe else "model.layers.{}"
        order = ([] if self.embed_rows or self.embed_resident else ["model.embed_tokens"]) \
            + [layer_unit.format(i) for i in range(cfg.num_hidden_layers)] + ["lm_head"]
        order = [u for u in order if u in packed_units]
        self.units = []                         # (name, [(module, shape)], decoder, n)
        for u in order:
            mods = self._modules(model, packed, u)
            shapes = [tuple(m.weight.shape) for m in mods]
            for m in mods:
                del m.weight                    # it becomes a plain attribute, set per use
            dec = decoder(u)
            self.units.append((u, list(zip(mods, shapes)), dec, dec.n))
        done = [u for u, *_ in self.units] + (["lm_head"] if tied else [])
        if self.embed_rows:
            self._init_embed_rows(model.model.embed_tokens, decoder("model.embed_tokens"), device)
            done.append("model.embed_tokens")
        elif self.embed_resident:
            emb, dec = model.model.embed_tokens, decoder("model.embed_tokens")
            V, H = emb.weight.shape
            full = torch.empty(V * H, dtype=torch.bfloat16, device=device)
            dec.decode(out=_cupy_u16(full))
            torch.cuda.synchronize()
            del emb.weight
            emb.weight = torch.nn.Parameter(full.view(V, H), requires_grad=False)
            done.append("model.embed_tokens")
        if self.moe:
            self._init_experts(model, cfg, decoder, cache_gb, device)
            done += [f"model.layers.{i}.mlp.experts" for i in range(cfg.num_hidden_layers)]
            cache_gb = 0.0                      # used by the expert cache instead
        left = [k for k in missing if not any(k.startswith(u + ".") for u in done)]
        assert not left, f"weights neither loaded nor compressed: {left[:5]}"
        leftover_meta = [n for n, b in model.named_buffers() if b.device.type == "meta"]
        assert not leftover_meta, leftover_meta

        # Cache: decompress the first units that fit in the budget, keep them.
        self.cached = {}
        budget = cache_gb * 1e9
        for u, mods, dec, n in sorted(self.units, key=lambda x: -x[3]):
            if n * 2 <= budget:
                buf = torch.empty(n, dtype=torch.bfloat16, device=device)
                dec.decode(out=_cupy_u16(buf))
                self.cached[u] = buf
                budget -= n * 2
        torch.cuda.synchronize()
        # A cached unit's compressed copy is never read again: drop it, or the
        # cache would cost more memory than it replaces.
        self.units = [(u, mods, None if u in self.cached else dec, n) for u, mods, dec, n in self.units]
        cp.get_default_memory_pool().free_all_blocks()

        # Working buffers: two per size class (layers; embedding/LM head), for the
        # units that are not cached. Consecutive uncached units of a class alternate
        # between its two buffers, so a prefetch never overwrites the unit in use.
        live = [(u, n) for u, *_, n in self.units if u not in self.cached]
        big = max((n for u, n in live if not u.startswith("model.layers.")), default=0)
        layer = max((n for u, n in live if u.startswith("model.layers.")), default=0)
        self.slot = {}                          # uncached unit -> (class, index)
        counts = {"big": 0, "layer": 0}
        for u, _ in live:
            c = "layer" if u.startswith("model.layers.") else "big"
            self.slot[u] = (c, counts[c] % 2)
            counts[c] += 1
        self.buffers = {c: [torch.empty(size, dtype=torch.bfloat16, device=device)
                            for _ in range(min(2, counts[c]))]
                        for c, size in (("big", big), ("layer", layer))}

        lo, hi = torch.cuda.Stream.priority_range() if hasattr(torch.cuda.Stream, "priority_range") else (0, -1)
        self.stream = torch.cuda.Stream(device=device, priority=lo)          # decoding
        self.compute_stream = torch.cuda.Stream(device=device, priority=hi)  # the model
        self.views = {}                         # slot or cached unit -> cupy view of its buffer
        self.ready = {}                         # unit -> event: decoded into its slot
        self.freed = {}                         # (class, index) -> event: last user done
        self.index = {u: i for i, (u, *_) in enumerate(self.units)}
        for i, (u, mods, dec, n) in enumerate(self.units):
            # Decode on entry to the unit's module (a decoder layer, an attention block, the
            # embedding, the LM head), which runs before any of its linears whatever the
            # unit's order (Phi-4's layer units start with o_proj).
            model.get_submodule(u).register_forward_pre_hook(self._hook(i), with_kwargs=True)
            if fused:
                first = 0
                for m, (o, k) in mods:
                    assert m.bias is None
                    fm = FusedMatvec2(dec, first, o, k, variant=int(fused), **self.h5) if k % 2048 == 0 \
                        else FusedMatvecAny(dec, first, o, k)         # widths not whole superblocks
                    self._fuse(m, fm, o, k)
                    first += o * k // 64
        if fused:
            self._check_fused_dense(device)
        self.model = model.eval()

    @staticmethod
    def _modules(model, packed, unit):
        """The modules whose weights a unit holds, in the unit's order: the names come
        from the pattern_dict in the compressed model's config.json (so Phi-3's fused
        qkv_proj and gate_up_proj work as Qwen3's separate projections do). The embedding
        and the LM head are one tensor each and may have no pattern."""
        if unit in ("lm_head", "model.embed_tokens"):
            return [model.get_submodule(unit)]
        return [model.get_submodule(n.removesuffix(".weight")) for n in unit_weight_names(packed, unit)]

    def _init_embed_rows(self, emb, dec, device):
        """The embedding decodes only the rows of the tokens it is asked for."""
        V, H = emb.weight.shape
        del emb.weight
        emb.weight = torch.empty(V, H, dtype=torch.bfloat16, device="meta")   # shape and dtype only
        self.embed_dec = dec

        def forward(input_ids):
            ids = input_ids.reshape(-1).contiguous()
            out = torch.empty(ids.numel(), H, dtype=torch.bfloat16, device=ids.device)
            s = torch.cuda.current_stream()
            dec.decode_rows(ids.data_ptr(), ids.numel(), H, out.data_ptr(),
                            stream=cp.cuda.ExternalStream(s.cuda_stream))
            return out.view(*input_ids.shape, H)
        emb.forward = forward

        # Check against a full decode, once: first, last and a middle row.
        ids = torch.tensor([0, V // 2 + 1, V - 1], dtype=torch.int64, device=device)
        full = torch.empty(V * H, dtype=torch.bfloat16, device=device)
        dec.decode(out=_cupy_u16(full))
        rows = forward(ids)
        torch.cuda.synchronize()
        assert torch.equal(rows.view(torch.int16), full.view(V, H)[ids].view(torch.int16)), "row decode differs"
        del full

    # --- mixture of experts -------------------------------------------------

    def _init_experts(self, model, cfg, decoder, cache_gb, device):
        E, H, I = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.expert_shapes = ((2 * I, H), (H, I))   # gate and up stacked, as transformers does
        self.experts = {}                           # (layer, expert) -> decoder
        grouped = self.experts_mode == "grouped"
        assert not grouped or self.fmt == "idx8", "grouped experts need the idx8 multi kernel"
        if grouped:
            self.gate_up = torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device=device)
            self.down = torch.empty(E, H, I, dtype=torch.bfloat16, device=device)
            self.all_experts = torch.arange(E, dtype=torch.int64, device=device)
            self.multi = []
        for i in range(cfg.num_hidden_layers):
            mod = model.get_submodule(f"model.layers.{i}.mlp.experts")
            del mod.gate_up_proj, mod.down_proj
            for e in range(E):
                self.experts[i, e] = decoder(f"model.layers.{i}.mlp.experts.{e}")
            if grouped:
                mod.gate_up_proj, mod.down_proj = self.gate_up, self.down
                self.multi.append(Idx8Multi([self.experts[i, e] for e in range(E)]))
                mod.register_forward_pre_hook(self._grouped_hook(i, cfg.num_experts_per_tok))
                if self.fused:
                    self._fuse_experts(mod, self.multi[-1], H, I)
                    if i == 0:
                        self.fused_check = (mod, H, I)
            else:
                mod.forward = self._experts_forward(i, mod)
        self.expert_stats = {}
        if grouped:
            self._check_multi()
            if self.fused:
                self._check_fused_experts(*self.fused_check)
            return
        n = 3 * I * H
        slots = max(2, int(cache_gb * 1e9 // (n * 2)))
        self.pool = torch.empty(slots, n, dtype=torch.bfloat16, device=device)
        self.lru = OrderedDict()                    # (layer, expert) -> slot, oldest first
        self.free_slots = list(range(slots))
        self.expert_stats = {"hits": 0, "misses": 0, "slots": slots}

    @staticmethod
    def _fuse_experts(mod, multi, H, I):
        """One token: gate+up for the k routed experts in one launch, the gate, then
        down in one launch; the outputs weighted and summed as transformers'
        grouped_mm forward does. More tokens: transformers' forward unchanged."""
        gate_up = FusedMoE(multi, 0, 2 * I, H)
        down = FusedMoE(multi, 2 * I * H // 64, H, I)
        orig = mod.forward
        gate = getattr(mod, "_apply_gate", None) or (lambda gu: mod.act_fn(gu[..., :I]) * gu[..., I:])

        def forward(hidden_states, top_k_index, top_k_weights):
            if hidden_states.shape[0] != 1:
                return orig(hidden_states, top_k_index, top_k_weights)
            k = top_k_index.shape[-1]
            sel = top_k_index.reshape(-1).contiguous()
            x = hidden_states.contiguous()
            assert x.dtype == torch.bfloat16
            s = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
            gu = torch.empty(k, 2 * I, dtype=torch.bfloat16, device=x.device)
            gate_up(sel.data_ptr(), k, x.data_ptr(), 0, gu.data_ptr(), 2 * I, stream=s)
            h = gate(gu).contiguous()
            out = torch.empty(k, H, dtype=torch.bfloat16, device=x.device)
            down(sel.data_ptr(), k, h.data_ptr(), I, out.data_ptr(), H, stream=s)
            weighted = out * top_k_weights.reshape(k, 1).to(out.dtype)
            return weighted.view(1, k, H).sum(dim=1)
        mod.forward = forward

    def _decode_routed(self, layer, sel, n_sel):
        n2 = self.gate_up[0].numel()
        s = torch.cuda.current_stream()
        self.multi[layer].decode(sel.data_ptr(), n_sel, self.gate_up.data_ptr(), n2, n2,
                                 self.down.data_ptr(), self.down[0].numel(),
                                 stream=cp.cuda.ExternalStream(s.cuda_stream))

    def _grouped_hook(self, layer, top_k):
        E = self.gate_up.shape[0]

        def hook(module, args):
            top_k_index = args[1]
            if self.fused and top_k_index.shape[0] == 1:
                return                                     # one token: the fused experts decode themselves
            if top_k_index.shape[0] * top_k >= E:          # prefill: every expert is likely used
                self._decode_routed(layer, self.all_experts, E)
            else:
                sel = top_k_index.reshape(-1).contiguous()
                self._decode_routed(layer, sel, sel.numel())
        return hook

    def _check_multi(self):
        """The multi kernel against the single-unit one, on the first layer."""
        self._decode_routed(0, self.all_experts, self.all_experts.numel())
        ref = torch.empty(self.gate_up[0].numel() + self.down[0].numel(), dtype=torch.bfloat16,
                          device=self.gate_up.device)
        for e in (0, self.gate_up.shape[0] - 1):
            self.experts[0, e].decode(out=_cupy_u16(ref))
            torch.cuda.synchronize()
            got = torch.cat([self.gate_up[e].reshape(-1), self.down[e].reshape(-1)])
            assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), f"multi kernel differs, expert {e}"

    def _check_fused_dense(self, device):
        """The fused matvecs of the first unit against the decoded weights (float64
        products), matrix by matrix, as bound by the runtime: every output within 2^-8
        of the largest."""
        u, mods, dec, n = self.units[0]
        buf = torch.empty(n, dtype=torch.bfloat16, device=device)
        dec.decode(out=_cupy_u16(buf))
        g = torch.Generator(device="cpu").manual_seed(0)
        off = 0
        for m, (o, k) in mods:
            w = buf[off:off + o * k].view(o, k)
            off += o * k
            x = torch.randn(1, 1, k, generator=g).to(torch.bfloat16).to(device)
            got = m.forward(x).view(-1)
            torch.cuda.synchronize()
            ref = w.double() @ x.view(-1).double()
            err = (got.double() - ref).abs().max().item() / ref.abs().max().item()
            assert err < 2 ** -8, f"fused matvec differs from the decoded weights: {u}, error {err:.3g}"
        del buf

    def _check_fused_experts(self, mod, H, I):
        """The fused experts against the decoded weights (float64 products), on the
        first layer's first and last expert: every output within 2^-8 of the largest."""
        E = self.gate_up.shape[0]
        sel = torch.tensor([0, E - 1], dtype=torch.int64, device=self.gate_up.device)
        self._decode_routed(0, self.all_experts, E)
        g = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn(1, H, generator=g).to(torch.bfloat16).to(sel.device)
        h = torch.randn(2, I, generator=g).to(torch.bfloat16).to(sel.device)
        s = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
        gu = torch.empty(2, 2 * I, dtype=torch.bfloat16, device=sel.device)
        FusedMoE(self.multi[0], 0, 2 * I, H)(sel.data_ptr(), 2, x.data_ptr(), 0, gu.data_ptr(), 2 * I, stream=s)
        dn = torch.empty(2, H, dtype=torch.bfloat16, device=sel.device)
        FusedMoE(self.multi[0], 2 * I * H // 64, H, I)(sel.data_ptr(), 2, h.data_ptr(), I, dn.data_ptr(), H, stream=s)
        torch.cuda.synchronize()
        for j, e in enumerate((0, E - 1)):
            for got, w, v in ((gu[j], self.gate_up[e], x[0]), (dn[j], self.down[e], h[j])):
                ref = w.double() @ v.double()
                err = (got.double() - ref).abs().max().item() / ref.abs().max().item()
                assert err < 2 ** -8, f"fused experts differ from the decoded weights: expert {e}, error {err:.3g}"

    def _expert(self, layer, e):
        key = (layer, e)
        if key in self.lru:
            self.lru.move_to_end(key)
            self.expert_stats["hits"] += 1
            slot = self.lru[key]
        else:
            self.expert_stats["misses"] += 1
            # Evicting is safe: everything runs on one stream, so the evicted
            # expert's matmuls are queued before this decode overwrites its slot.
            slot = self.free_slots.pop() if self.free_slots else self.lru.popitem(last=False)[1]
            s = torch.cuda.current_stream()
            self.experts[key].decode(out=_cupy_u16(self.pool[slot]), stream=cp.cuda.ExternalStream(s.cuda_stream))
            self.lru[key] = slot
        w = self.pool[slot]
        (a, b), (c, dd) = self.expert_shapes
        return w[:a * b].view(a, b), w[a * b:].view(c, dd)

    def _experts_forward(self, layer, mod):
        E = mod.num_experts

        def forward(hidden_states, top_k_index, top_k_weights):
            # transformers' eager Qwen3MoeExperts.forward, weights fetched per expert.
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=E)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            for expert_idx in expert_hit[:, 0].tolist():   # one host sync per layer
                if expert_idx == E:
                    continue
                gate_up_proj, down_proj = self._expert(layer, expert_idx)
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                current_state = hidden_states[token_idx]
                gate, up = F.linear(current_state, gate_up_proj).chunk(2, dim=-1)
                current_hidden_states = mod.act_fn(gate) * up
                current_hidden_states = F.linear(current_hidden_states, down_proj)
                current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
            return final_hidden_states
        return forward

    def _buffer(self, u):
        if u in self.cached:
            return self.cached[u]
        c, k = self.slot[u]
        return self.buffers[c][k]

    def _view(self, u):
        """The cupy view of u's buffer, made once: exporting a torch tensor through
        DLPack synchronises streams, which invalidates a CUDA-graph capture, so a
        captured step must only reuse views made by the eager passes before it."""
        key = u if u in self.cached else self.slot[u]
        if key not in self.views:
            self.views[key] = _cupy_u16(self._buffer(u))
        return self.views[key]

    def _decode(self, i, stream):
        u, mods, dec, n = self.units[i]
        if u in self.cached:
            return
        slot = self.slot[u]
        if stream is not None and slot in self.freed:
            stream.wait_event(self.freed[slot])  # previous user of this buffer is done
        with torch.cuda.stream(stream or torch.cuda.current_stream()):
            s = torch.cuda.current_stream()
            dec.decode(out=self._view(u), stream=cp.cuda.ExternalStream(s.cuda_stream))
            ev = torch.cuda.Event()
            ev.record(s)
        self.ready[u] = ev

    @staticmethod
    def _fuse(mod, fm, out_f, in_f):
        """One token: fused decode + matvec. More: F.linear on the bound weight."""
        def forward(x):
            if x.numel() == in_f:
                assert x.dtype == torch.bfloat16
                xc = x.contiguous()
                out = torch.empty(*x.shape[:-1], out_f, dtype=torch.bfloat16, device=x.device)
                s = torch.cuda.current_stream()
                fm(xc.data_ptr(), out.data_ptr(), stream=cp.cuda.ExternalStream(s.cuda_stream))
                return out
            return F.linear(x, mod.weight)
        mod.forward = forward

    def _bind(self, i):
        u, mods, dec, n = self.units[i]
        buf, off = self._buffer(u), 0
        for m, shape in mods:
            k = math.prod(shape)
            m.weight = buf[off:off + k].view(shape)
            off += k

    def _hook(self, i):
        def hook(module, args, kwargs):
            if self.fused and self.units[i][0] != "model.embed_tokens":
                x = args[0] if args else kwargs["hidden_states"]
                if x.numel() == x.shape[-1]:
                    return                      # one token: the fused matvecs need no decode
            u = self.units[i][0]
            cur = torch.cuda.current_stream()
            first = self.graph and i == 0
            if first:
                # A captured pass may not wait on events from outside it. Passes on
                # one stream (or replays of one graph) run one after the other, so
                # nothing from the previous pass is still pending.
                self.ready.clear()
                self.freed.clear()
                if self.pipeline:
                    fork = torch.cuda.Event()
                    fork.record(cur)
                    self.stream.wait_event(fork)
            # The unit that used this slot before us (two units back in its class)
            # has finished once everything already queued on this stream has run.
            prev = self.units[i - 1][0] if i else self.units[-1][0]
            if prev in self.slot and not first:  # cached units have no slot
                done = torch.cuda.Event()
                done.record(cur)
                self.freed[self.slot[prev]] = done
            if not self.pipeline:
                self._decode(i, None)
            elif u not in self.ready and u not in self.cached:
                self._decode(i, self.stream)     # first use: nobody prefetched it
            if u in self.ready:
                cur.wait_event(self.ready.pop(u))
            self._bind(i)
            if self.pipeline and not (self.graph and i == len(self.units) - 1):
                self._decode((i + 1) % len(self.units), self.stream)   # prefetch the next
        return hook

    def compressed_bytes(self):
        return cp.get_default_memory_pool().used_bytes()
