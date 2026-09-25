"""Run a Qwen3-style model with its weights compressed on the GPU and decompressed
on the fly, one unit (a layer's seven matrices, the embedding, the LM head) just
before it is used: the way a DFloat11 runtime works.

Two options on top, to measure what they buy:

- pipeline: decompress unit k+1 on a second CUDA stream while unit k computes,
  alternating two buffers per kind of unit. Events guarantee a buffer is never
  overwritten while its previous user may still be reading it.
- cache_gb: keep as many units as fit in this budget decompressed permanently.

Formats: "df11" (official kernel) and "idx8" (this repo's v2 kernel).

Mixture-of-experts models (Qwen3-MoE, compressed with arch/qwen3-moe.toml: one unit
per expert) decompress only the experts the router picks. Their cache_gb is an LRU
cache of decompressed experts, on top of the compressed ones. The expert forward is
transformers' "eager" one with the weights fetched per expert, so it computes
exactly what the eager BF16 model computes.
"""
from collections import OrderedDict

import math
from pathlib import Path

import cupy as cp
import torch.nn.functional as F
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from kernels import Df11Unit, Idx8Unit
from units import DF11_FIELDS, IDX8_FIELDS, Dir, idx8_index, load_unit, words_be

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
UNIT_SUFFIXES = set(DF11_FIELDS) | set(IDX8_FIELDS) | {"split_positions"}

_TORCH = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
          "I64": torch.int64, "U8": torch.uint8}


def _cupy_u16(t):
    """A torch tensor's memory as a cupy uint16 array (zero copy)."""
    return cp.from_dlpack(t.view(torch.int16)).view(cp.uint16)


class CompressedModel:
    def __init__(self, source, packed, fmt, pipeline=False, cache_gb=0.0, device="cuda"):
        self.fmt, self.pipeline = fmt, pipeline
        cfg = AutoConfig.from_pretrained(source)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
        d = Dir(packed)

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

        # Buffers created on the meta device (rotary tables) must be rebuilt.
        rot = model.model.rotary_emb
        model.model.rotary_emb = type(rot)(config=cfg, device=device)

        # Units, in the order a forward pass uses them. Experts are kept apart.
        fields = IDX8_FIELDS if fmt == "idx8" else DF11_FIELDS

        def decoder(u):
            t = load_unit(d, u, fields)
            return Idx8Unit(t, idx8_index(t), words_be(t["encoded_exponent"]), version=2) \
                if fmt == "idx8" else Df11Unit(t)
        self.moe = getattr(cfg, "num_experts", 0) > 0
        layer_unit = "model.layers.{}.self_attn" if self.moe else "model.layers.{}"
        order = ["model.embed_tokens"] + [layer_unit.format(i) for i in range(cfg.num_hidden_layers)] \
            + ["lm_head"]
        self.units = []                         # (name, [(module, shape)], decoder, n)
        for u in order:
            mods = self._modules(model, u)
            shapes = [tuple(m.weight.shape) for m in mods]
            for m in mods:
                del m.weight                    # it becomes a plain attribute, set per use
            dec = decoder(u)
            self.units.append((u, list(zip(mods, shapes)), dec, dec.n))
        done = [u for u, *_ in self.units]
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

        # Working buffers: two per size class (layers; embedding/LM head).
        big = max(n for u, *_, n in self.units if not u.startswith("model.layers."))
        layer = max((n for u, *_, n in self.units if u.startswith("model.layers.")), default=0)
        self.buffers = {"big": [torch.empty(big, dtype=torch.bfloat16, device=device) for _ in range(2)],
                        "layer": [torch.empty(layer, dtype=torch.bfloat16, device=device) for _ in range(2)]}
        self.slot = {}                          # unit -> (class, index)
        counts = {"big": 0, "layer": 0}
        for u, *_ in self.units:
            c = "layer" if u.startswith("model.layers.") else "big"
            self.slot[u] = (c, counts[c] % 2)
            counts[c] += 1

        lo, hi = torch.cuda.Stream.priority_range() if hasattr(torch.cuda.Stream, "priority_range") else (0, -1)
        self.stream = torch.cuda.Stream(device=device, priority=lo)          # decoding
        self.compute_stream = torch.cuda.Stream(device=device, priority=hi)  # the model
        self.ready = {}                         # unit -> event: decoded into its slot
        self.freed = {}                         # (class, index) -> event: last user done
        self.index = {u: i for i, (u, *_) in enumerate(self.units)}
        for i, (u, mods, dec, n) in enumerate(self.units):
            mods[0][0].register_forward_pre_hook(self._hook(i))
        self.model = model.eval()

    @staticmethod
    def _modules(model, unit):
        if unit == "lm_head":
            return [model.lm_head]
        if unit == "model.embed_tokens":
            return [model.model.embed_tokens]
        m = model.get_submodule(unit)
        return [m.get_submodule(a) for a in (ATTN if unit.endswith("self_attn") else ATTRS)]

    # --- mixture of experts -------------------------------------------------

    def _init_experts(self, model, cfg, decoder, cache_gb, device):
        E, H, I = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.expert_shapes = ((2 * I, H), (H, I))   # gate and up stacked, as transformers does
        self.experts = {}                           # (layer, expert) -> decoder
        for i in range(cfg.num_hidden_layers):
            mod = model.get_submodule(f"model.layers.{i}.mlp.experts")
            del mod.gate_up_proj, mod.down_proj
            mod.forward = self._experts_forward(i, mod)
            for e in range(E):
                self.experts[i, e] = decoder(f"model.layers.{i}.mlp.experts.{e}")
        n = 3 * I * H
        slots = max(2, int(cache_gb * 1e9 // (n * 2)))
        self.pool = torch.empty(slots, n, dtype=torch.bfloat16, device=device)
        self.lru = OrderedDict()                    # (layer, expert) -> slot, oldest first
        self.free_slots = list(range(slots))
        self.expert_stats = {"hits": 0, "misses": 0, "slots": slots}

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

    def _decode(self, i, stream):
        u, mods, dec, n = self.units[i]
        if u in self.cached:
            return
        slot = self.slot[u]
        if stream is not None and slot in self.freed:
            stream.wait_event(self.freed[slot])  # previous user of this buffer is done
        with torch.cuda.stream(stream or torch.cuda.current_stream()):
            s = torch.cuda.current_stream()
            dec.decode(out=_cupy_u16(self._buffer(u)), stream=cp.cuda.ExternalStream(s.cuda_stream))
            ev = torch.cuda.Event()
            ev.record(s)
        self.ready[u] = ev

    def _bind(self, i):
        u, mods, dec, n = self.units[i]
        buf, off = self._buffer(u), 0
        for m, shape in mods:
            k = math.prod(shape)
            m.weight = buf[off:off + k].view(shape)
            off += k

    def _hook(self, i):
        def hook(module, args):
            u = self.units[i][0]
            cur = torch.cuda.current_stream()
            # The unit that used this slot before us (two units back in its class)
            # has finished once everything already queued on this stream has run.
            prev = self.units[i - 1][0] if i else self.units[-1][0]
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
            if self.pipeline:
                self._decode((i + 1) % len(self.units), self.stream)   # prefetch the next
        return hook

    def compressed_bytes(self):
        return cp.get_default_memory_pool().used_bytes()
