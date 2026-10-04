"""A decoder for standard DFloat11 files (the official format; df11pack's default output) in
OpenCL: a port of ../../df11-kernels/cuda's version 2 (df11_kernels.py `df11_decode_fast2`,
commit 8fcf9be), adapted to Intel GPUs.

DF11 stores, per 64-bit window of the exponent bitstream, the bit offset of its first code
(`gaps`, 5 bits), and per group of 512 windows the index of its first output
(`output_positions`). One work-group decodes one group. The format fixes 512 windows per
group, more than the 256 work-items an HD Graphics 500 allows, so each of the T work-items
takes 512 / T consecutive windows. Two passes, as version 2: count the codes that start in
each window, an exclusive prefix sum over the work-group in local memory, then decode again
straight into a staging buffer at the right offset; the write-out stores four weights at a
time. The read one byte past `gaps` that the official kernel makes is guarded.

Variants (`VARIANTS`): df11p walks DF11's tables for every code (MULTI=0); df11m11 and
df11m12 decode up to three codes per lookup with 11- or 12-bit tables (df11_tables.multi_lut
and multi_lut_prefix, cut at the window's end), read from global memory (on this GPU, tables
copied to local memory limited occupancy: RESULTS.md section 4).
"""

import numpy as np
import pyopencl as cl

import df11_format as fmt
import df11_tables
from idx8_cl import COPY_SRC

WINDOWS_PER_GROUP = 512

DF11_SRC = r"""
#ifndef MULTI
#define MULTI 1
#endif
#ifndef BITS
#define BITS 11
#endif
#define WPG 512

// This window's 8 bytes (big-endian bits) and the 4 bytes after it, for the last code.
inline void load_window(__global const uchar *codes, long n_bytes, long b0, ulong *hi, uint *margin)
{
    ulong h = 0;
    uint m = 0;
    for (int j = 0; j < 12; ++j) {
        const uint v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
        if (j < 8) h |= (ulong)v << (56 - 8 * j); else m |= v << (24 - 8 * (j - 8));
    }
    *hi = h;
    *margin = m;
}

// Bit offset of window t's first code: 5 bits at bit 5 t of gaps (MSB first). The byte
// after the last is read as 0 (the official kernel reads it past the array).
inline int gap_of(__global const uchar *gaps, long n_gaps, long t)
{
    const long gi = t * 5 / 8;
    const uint lo = gi + 1 < n_gaps ? gaps[gi + 1] : 0u;
    const uint two = gi < n_gaps ? (((uint)gaps[gi] << 8) | lo) : 0u;
    return (int)((two >> (11 - (int)(t * 5 % 8))) & 0x1F);
}

// Decode the codes that start in [gap, 64) of the window; count them, and with `write`,
// store their symbols at stage[ex ...] (below n_out). Returns the count.
inline int window_pass(ulong hi, uint margin, int gap,
    __global const uint *mlut, __global const ushort *mcum,
    __global const uchar *luts, __global const uchar *lens,
    __local uchar *stage, int ex, int n_out, int write)
{
    ulong buf = hi << gap;
    int nb = 64 - gap, pos = gap, cnt = 0;
    int refilled = 0;
    while (pos < 64) {
        if (nb < 32 && !refilled) { buf |= (ulong)margin << (32 - nb); nb += 32; refilled = 1; }
#if MULTI
        const uint x = (uint)(buf >> (64 - BITS));
        const uint m = mlut[x];
        int k = (int)(m >> 28);
        if (k) {
            int l = (int)(m >> 24) & 15;
            if (pos + l > 64) {                         // keep only the codes that start inside
                const uint c = mcum[x];
                const int l1 = c & 15, l12 = (c >> 4) & 15;
                int kk = 1, step = l1;
                if (k >= 2 && pos + l1 < 64) { kk = 2; step = l12; }
                if (k >= 3 && pos + l12 < 64) { kk = 3; step = l; }
                k = kk;
                l = step;
            }
            if (write)
                for (int j = 0; j < 3; ++j)
                    if (j < k && ex + cnt + j < n_out) stage[ex + cnt + j] = (uchar)(m >> (8 * j));
            buf <<= l; nb -= l; pos += l; cnt += k;
            continue;
        }
#endif
        const uint w = (uint)(buf >> 32);
        int table = 0, sh = 24;
        uchar v = luts[(w >> 24) & 0xFF];
        while (v >= 240 && sh > 0) {
            table = 256 - v;
            sh -= 8;
            v = luts[table * 256 + ((w >> sh) & 0xFF)];
        }
        if (write && ex + cnt < n_out) stage[ex + cnt] = v;
        const int l = lens[v];
        buf <<= l; nb -= l; pos += l; ++cnt;
    }
    return cnt;
}

__kernel void df11_decode(
    __global const uchar *luts, int n_luts,
    __global const uchar *codes, long n_bytes,
    __global const uchar *sign_mantissa,
    __global const uint *position_offsets,
    __global const uchar *gaps, long n_gaps,
    __global ushort *outputs, long n_elements,
    __global const uint *mlut, __global const ushort *mcum,
    int stage_len,
    __local int *s_cnt, __local uchar *s_stage)
{
    const int T = get_local_size(0), tid = get_local_id(0), W = WPG / T;
    const long grp = get_group_id(0);
    __global const uchar *lens = luts + n_luts * 256 - 256;
    const long t0 = grp * WPG + (long)tid * W;          // this work-item's first window

    int cnt = 0;
    for (int j = 0; j < W; ++j) {
        const long t = t0 + j;
        if (t * 8 < n_bytes) {
            ulong hi; uint mg;
            load_window(codes, n_bytes, t * 8, &hi, &mg);
            cnt += window_pass(hi, mg, gap_of(gaps, n_gaps, t), mlut, mcum, luts, lens, s_stage, 0, 0, 0);
        }
    }

    // exclusive prefix sum of the counts over the work-group
    s_cnt[tid] = cnt;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 1; o < T; o <<= 1) {
        const int v = tid >= o ? s_cnt[tid - o] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        s_cnt[tid] += v;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int ex = s_cnt[tid] - cnt;

    const long first = position_offsets[grp];
    const long last = min((long)position_offsets[grp + 1], n_elements);
    const int n_out = (int)min((long)stage_len, max((long)0, last - first));
    for (int j = 0; j < W; ++j) {
        const long t = t0 + j;
        if (t * 8 < n_bytes) {
            ulong hi; uint mg;
            load_window(codes, n_bytes, t * 8, &hi, &mg);
            ex += window_pass(hi, mg, gap_of(gaps, n_gaps, t), mlut, mcum, luts, lens, s_stage, ex, n_out, 1);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // write-out: a scalar head up to a multiple of 4 outputs, then four per step
    const int head = min(n_out, (int)((4 - (first & 3)) & 3));
    if (tid < head) {
        const uint sm = sign_mantissa[first + tid];
        outputs[first + tid] = (ushort)(((sm & 0x80) << 8) | ((uint)s_stage[tid] << 7) | (sm & 0x7F));
    }
    for (int k = head + tid * 4; k < n_out; k += T * 4) {
        const long g = first + k;
        if (k + 4 <= n_out) {
            const uchar4 sm = vload4(0, sign_mantissa + g);
            ushort4 o;
            o.s0 = (ushort)(((uint)(sm.s0 & 0x80) << 8) | ((uint)s_stage[k] << 7) | (uint)(sm.s0 & 0x7F));
            o.s1 = (ushort)(((uint)(sm.s1 & 0x80) << 8) | ((uint)s_stage[k + 1] << 7) | (uint)(sm.s1 & 0x7F));
            o.s2 = (ushort)(((uint)(sm.s2 & 0x80) << 8) | ((uint)s_stage[k + 2] << 7) | (uint)(sm.s2 & 0x7F));
            o.s3 = (ushort)(((uint)(sm.s3 & 0x80) << 8) | ((uint)s_stage[k + 3] << 7) | (uint)(sm.s3 & 0x7F));
            vstore4(o, 0, outputs + g);
        } else {
            for (int j = 0; k + j < n_out; ++j) {
                const uint sm1 = sign_mantissa[g + j];
                outputs[g + j] = (ushort)(((sm1 & 0x80) << 8) | ((uint)s_stage[k + j] << 7) | (sm1 & 0x7F));
            }
        }
    }
}
"""

VARIANTS = {"df11p": (0, 11), "df11m11": (1, 11), "df11m12": (1, 12)}  # name -> (MULTI, BITS)


class Df11Decoder:
    """One variant of the DF11 decoder on one device; `threads` must divide 512. `source`
    replaces the kernel source (mutation tests)."""

    def __init__(self, dev, threads=128, variant="df11m11", source=None):
        if WINDOWS_PER_GROUP % threads or threads % 32:
            raise ValueError("threads must divide 512 and be a multiple of 32")
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {list(VARIANTS)}")
        self.dev, self.T, self.variant = dev, threads, variant
        self.multi, self.bits = VARIANTS[variant]
        self.ctx = cl.Context([dev])
        self.q = cl.CommandQueue(self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        prg = cl.Program(self.ctx, source or DF11_SRC).build(options=[f"-DMULTI={self.multi}", f"-DBITS={self.bits}"])
        self.k_decode = cl.Kernel(prg, "df11_decode")
        self.k_copy = cl.Kernel(cl.Program(self.ctx, COPY_SRC).build(), "copy_u16")

    def upload(self, t):
        mf = cl.mem_flags

        def buf(a):
            a = np.ascontiguousarray(a)
            if a.size == 0:
                a = np.zeros(1, a.dtype)
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)

        luts = np.ascontiguousarray(t["luts"])
        op = t["output_positions"].view("<u4")
        n = int(t["sign_mantissa"].size)
        if self.multi:
            mlut, mcum = df11_tables.multi_lut(luts, 3, self.bits), df11_tables.multi_lut_prefix(luts, self.bits)
        else:
            mlut, mcum = np.zeros(1, np.uint32), np.zeros(1, np.uint16)
        return {
            "luts": buf(luts),
            "n_luts": luts.size // 256,
            "codes": buf(t["encoded_exponent"]),
            "n_bytes": int(t["encoded_exponent"].size),
            "sm": buf(t["sign_mantissa"]),
            "op": buf(op.astype(np.uint32)),
            "gaps": buf(t["gaps"]),
            "n_gaps": int(t["gaps"].size),
            "n": n,
            "mlut": buf(mlut),
            "mcum": buf(mcum),
            "stage_len": int((op[1:].astype(np.int64) - op[:-1]).max()),
            "groups": int(op.size - 1),
            "out": cl.Buffer(self.ctx, mf.WRITE_ONLY, 2 * n),
        }

    def run(self, u):
        T, k = self.T, self.k_decode
        k.set_args(
            u["luts"],
            np.int32(u["n_luts"]),
            u["codes"],
            np.int64(u["n_bytes"]),
            u["sm"],
            u["op"],
            u["gaps"],
            np.int64(u["n_gaps"]),
            u["out"],
            np.int64(u["n"]),
            u["mlut"],
            u["mcum"],
            np.int32(u["stage_len"]),
            cl.LocalMemory(4 * T),
            cl.LocalMemory((u["stage_len"] + 3) // 4 * 4),
        )
        return cl.enqueue_nd_range_kernel(self.q, k, (u["groups"] * T,), (T,))

    def decode(self, t):
        u = self.upload(t)
        self.run(u).wait()
        out = np.empty(u["n"], np.uint16)
        cl.enqueue_copy(self.q, out, u["out"]).wait()
        return out

    def time_decode(self, u, reps):
        self.run(u).wait()
        ts = []
        for _ in range(reps):
            e = self.run(u)
            e.wait()
            ts.append((e.profile.end - e.profile.start) * 1e-9)
        return ts

    def time_copy(self, n, reps):
        mf = cl.mem_flags
        src = cl.Buffer(self.ctx, mf.READ_ONLY, 2 * n)
        dst = cl.Buffer(self.ctx, mf.WRITE_ONLY, 2 * n)
        k = self.k_copy
        k.set_args(src, dst, np.int64(n))
        size = (n + self.T - 1) // self.T * self.T
        cl.enqueue_nd_range_kernel(self.q, k, (size,), (self.T,)).wait()
        ts = []
        for _ in range(reps):
            e = cl.enqueue_nd_range_kernel(self.q, k, (size,), (self.T,))
            e.wait()
            ts.append((e.profile.end - e.profile.start) * 1e-9)
        return ts


def source_weights(src, d_dir, unit):
    return np.concatenate([src.read(n).view("<u2") for n in fmt.unit_weight_names(d_dir, unit)])
