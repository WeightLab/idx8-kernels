"""The idx8 decoder in OpenCL: ports of ../cuda's CUDA kernels (kernels.py, commit
780990c). One work-item per idx8 block of 64 weights; a block's start in the bitstream is
its superblock's base plus the lengths of the blocks before it in the superblock (32
blocks). CUDA computes that sum with warp shuffles; here it is a loop over a local-memory
array, so the kernels do not depend on the device's subgroup size.

- v1 (`KERNEL_SRC`): DF11's hierarchical 8-bit LUTs, one symbol per table walk; output
  staged in local memory, written one weight at a time.
- v3 / v4 (`FAST_SRC`, compiled with MS=0 / MS=3 / MS=4; TSPACE=0 / 1 / 2 keeps the tables
  in local / global / constant memory; NOWRITE=1 decodes without writing the weights, for
  timing the write-out; variants in `VARIANTS`): the bits in a 64-bit register,
  refilled a word at a time; v3 decodes a symbol with one lookup in a 4,096-entry table
  (idx8_format.fast_lut), v4 up to MS symbols per lookup (multi_lut); both walk DF11's
  tables only for codes longer than 12 bits. Each work-group loads the tables once and
  decodes several tiles of blocks in turn; output written four weights per store.
- PAIR=1 (v4s3p, v4s3gp): one refill check per two lookups instead of one per lookup (RESULTS.md section 11).
"""

import numpy as np
import pyopencl as cl

import idx8_format as fmt

KERNEL_SRC = r"""
// MSB-aligned 32-bit window at bit p; words[] hold the big-endian stream as native u32.
inline uint peek32(__global const uint *w, long p)
{
    long wi = p >> 5;
    int s = (int)(p & 31);
    uint hi = w[wi];
    if (s == 0) return hi;
    return (hi << s) | (w[wi + 1] >> (32 - s));
}

__kernel void decode_idx8(
    __global const uchar *luts, int n_luts,
    __global const uint *words,
    __global const uchar *sign_mantissa,
    __global const uchar *lengths,
    __global const uint *superblocks,
    __global const uint *esc_blocks,
    __global const uint *esc_lens, int n_esc,
    int minlen, int block, int n_blocks, long n_elements,
    __global ushort *out,
    __local uchar *s_lut, __local int *s_len, __local ushort *s_out)
{
    const int T = get_local_size(0), tid = get_local_id(0);
    const int lut_bytes = n_luts * 256;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];

    const int b = get_group_id(0) * T + tid;
    int len = 0;
    if (b < n_blocks) {
        uint code = lengths[b];
        if (code == 255u) {
            int lo = 0, hi = n_esc - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (esc_blocks[mid] < (uint)b) lo = mid + 1; else hi = mid;
            }
            len = (int)esc_lens[lo];
        } else {
            len = (int)code + minlen;
        }
    }
    s_len[tid] = len;
    barrier(CLK_LOCAL_MEM_FENCE);

    // exclusive prefix sum within this block's superblock (T is a multiple of 32)
    int before = 0;
    for (int k = tid & ~31; k < tid; ++k) before += s_len[k];

    __local const uchar *s_lens = s_lut + lut_bytes - 256;
    const int stride = block + 2;
    if (b < n_blocks) {
        long p = (long)superblocks[b >> 5] + (long)before;
        const long start = (long)b * block;
        const long end = min(start + (long)block, n_elements);
        for (long i = start; i < end; ++i) {
            const uint w = peek32(words, p);
            int table = 0, shift = 24;
            uchar v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            const uchar sm = sign_mantissa[i];
            s_out[tid * stride + (int)(i - start)] =
                (ushort)(((uint)(sm & 0x80) << 8) | ((uint)v << 7) | (uint)(sm & 0x7F));
            p += s_lens[v];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const long base = (long)get_group_id(0) * T * block;
    const int total = T * block;
    for (int k = tid; k < total; k += T) {
        const long g = base + k;
        if (g < n_elements) out[g] = s_out[(k / block) * stride + (k % block)];
    }
}
"""

FAST_SRC = r"""
#ifndef MS
#define MS 0
#endif
#if MS == 4
typedef ulong ME;
#else
typedef uint ME;
#endif
#if MS
#define TAB_T ME
#else
#define TAB_T ushort
#endif
#ifndef TSPACE
#define TSPACE 0                            // where the tables are read from: 0 local, 1 global, 2 constant
#endif
#if TSPACE == 2
#define TQ __constant
#else
#define TQ __global
#endif
#ifndef PAIR
#define PAIR 0                              // 1 (MS only): after a fast lookup, a second one without a refill check
#endif
#ifndef NOWRITE
#define NOWRITE 0                           // 1: decode only; out[b] = sum of block b's exponent symbols (mod 2^16)
#endif
#define BLOCK 64
#define STRIDE (BLOCK + (MS ? MS - 1 : 1))

__kernel void decode_idx8_fast(
    TQ const uchar *luts, int n_luts,
    __global const uint *words,
    __global const uchar *sign_mantissa,
    __global const uchar *lengths,
    __global const uint *superblocks,
    __global const uint *esc_blocks,
    __global const uint *esc_lens, int n_esc,
    int minlen, int n_blocks, long n_elements,
    TQ const TAB_T *tab,
    __global ushort *out,
    __local uchar *s_lut, __local TAB_T *s_tab, __local int *s_len, __local uchar *s_exp)
{
    const int T = get_local_size(0), tid = get_local_id(0);
    const int lut_bytes = n_luts * 256;
#if TSPACE == 0
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_tab[k] = tab[k];
#define LUTP s_lut
#define TABP s_tab
    __local const uchar *s_lens = s_lut + lut_bytes - 256;
#else
#define LUTP luts
#define TABP tab
    TQ const uchar *s_lens = luts + lut_bytes - 256;
#endif

    const long n_tiles = ((long)n_blocks + T - 1) / T;
    for (long tile = get_group_id(0); tile < n_tiles; tile += get_num_groups(0)) {
        const long first = tile * T;
        const long b = first + tid;
        int len = 0;
        if (b < n_blocks) {
            uint code = lengths[b];
            if (code == 255u) {
                int lo = 0, hi = n_esc - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (esc_blocks[mid] < (uint)b) lo = mid + 1; else hi = mid;
                }
                len = (int)esc_lens[lo];
            } else {
                len = (int)code + minlen;
            }
        }
        s_len[tid] = len;
        barrier(CLK_LOCAL_MEM_FENCE);       // tables loaded; lengths visible; previous tile written out

        int before = 0;
        for (int k = tid & ~31; k < tid; ++k) before += s_len[k];

        if (b < n_blocks) {
            const long p = (long)superblocks[b >> 5] + (long)before;
            const long start = b * BLOCK;
            const int cnt = (int)min((long)BLOCK, n_elements - start);
            long wi = p >> 5;
            const int sh = (int)(p & 31);
            ulong buf = (((ulong)words[wi] << 32) | words[wi + 1]) << sh;
            int nb = 64 - sh;
            wi += 2;
            uint acc = 0;
            for (int i = 0; i < cnt; ) {
                if (nb < 32) { buf |= (ulong)words[wi++] << (32 - nb); nb += 32; }
                uint e;
#if MS
                const ME m = TABP[(uint)(buf >> 52)];
                const int k = (int)(m >> (8 * MS + 4));
                if (k) {                    // bytes past the k-th are rewritten or unused
#if NOWRITE
                    for (int j = 0; j < MS; ++j)
                        if (j < k && i + j < cnt) acc += (uint)(m >> (8 * j)) & 0xFF;
#else
                    for (int j = 0; j < MS; ++j) s_exp[tid * STRIDE + i + j] = (uchar)(m >> (8 * j));
#endif
                    const int l = (int)(m >> (8 * MS)) & 15;
                    buf <<= l;
                    nb -= l;
                    i += k;
#if PAIR
                    // nb >= 32 - 12 = 20 here and a fast lookup reads 12 bits; a slow entry waits for the
                    // next iteration, which refills first (idx8-kernels/cuda H5_PAIR, results/hopper_v5/ANALYSIS.md)
                    if (i < cnt) {
                        const ME m2 = TABP[(uint)(buf >> 52)];
                        const int k2 = (int)(m2 >> (8 * MS + 4));
                        if (k2) {
#if NOWRITE
                            for (int j = 0; j < MS; ++j)
                                if (j < k2 && i + j < cnt) acc += (uint)(m2 >> (8 * j)) & 0xFF;
#else
                            for (int j = 0; j < MS; ++j) s_exp[tid * STRIDE + i + j] = (uchar)(m2 >> (8 * j));
#endif
                            const int l2 = (int)(m2 >> (8 * MS)) & 15;
                            buf <<= l2;
                            nb -= l2;
                            i += k2;
                        }
                    }
#endif
                    continue;
                }
                e = 0;
#else
                e = TABP[(uint)(buf >> 52)];
#endif
                uchar v; int l;
                if (e) { v = (uchar)(e & 0xFF); l = (int)(e >> 8); }
                else {
                    const uint w = (uint)(buf >> 32);
                    int table = 0, shift = 24;
                    v = LUTP[(w >> 24) & 0xFF];
                    while (v >= 240 && shift > 0) {
                        table = 256 - v;
                        shift -= 8;
                        v = LUTP[table * 256 + ((w >> shift) & 0xFF)];
                    }
                    l = s_lens[v];
                }
#if NOWRITE
                acc += v;
#else
                s_exp[tid * STRIDE + i] = v;
#endif
                buf <<= l;
                nb -= l;
                ++i;
            }
#if NOWRITE
            out[b] = (ushort)acc;
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);           // also keeps the next tile's lengths from overwriting this one's
#if !NOWRITE

        // write-out, four weights per step
        const long base = first * BLOCK;
        const int total = T * BLOCK;
        for (int k = tid * 4; k < total; k += T * 4) {
            const long g = base + k;
            if (g >= n_elements) break;
            __local const uchar *ex = s_exp + (k >> 6) * STRIDE + (k & 63);
            if (g + 4 <= n_elements) {
                const uchar4 sm = vload4(0, sign_mantissa + g);
                ushort4 o;
                o.s0 = (ushort)(((uint)(sm.s0 & 0x80) << 8) | ((uint)ex[0] << 7) | (uint)(sm.s0 & 0x7F));
                o.s1 = (ushort)(((uint)(sm.s1 & 0x80) << 8) | ((uint)ex[1] << 7) | (uint)(sm.s1 & 0x7F));
                o.s2 = (ushort)(((uint)(sm.s2 & 0x80) << 8) | ((uint)ex[2] << 7) | (uint)(sm.s2 & 0x7F));
                o.s3 = (ushort)(((uint)(sm.s3 & 0x80) << 8) | ((uint)ex[3] << 7) | (uint)(sm.s3 & 0x7F));
                vstore4(o, 0, out + g);
            } else {
                for (int j = 0; g + j < n_elements; ++j) {
                    const uint sm1 = sign_mantissa[g + j];
                    out[g + j] = (ushort)(((sm1 & 0x80) << 8) | ((uint)ex[j] << 7) | (sm1 & 0x7F));
                }
            }
        }
#endif
    }
}
"""

COPY_SRC = r"""
// Baseline: copy n BF16 values (read 2 bytes, write 2 bytes each).
__kernel void copy_u16(__global const ushort *src, __global ushort *dst, long n)
{
    long i = get_global_id(0);
    if (i < n) dst[i] = src[i];
}
"""

# name -> (MS, TSPACE, NOWRITE): MS None is the v1 kernel; TSPACE 0/1/2: tables in local/global/constant
# memory; NOWRITE 1: decode without writing the weights (output: one exponent sum per block; timing only)
VARIANTS = {
    "v1": (None, 0, 0),
    "v3": (0, 0, 0),
    "v4s3": (3, 0, 0),
    "v4s4": (4, 0, 0),
    "v3g": (0, 1, 0),
    "v3c": (0, 2, 0),
    "v4s3g": (3, 1, 0),
    "v4s4g": (4, 1, 0),
    "v4s3c": (3, 2, 0),
    "v3g_nw": (0, 1, 1),
    "v4s3g_nw": (3, 1, 1),
    # PAIR=1 (2026-10-19): the same kernels with one refill check per two lookups
    "v4s3p": (3, 0, 0),
    "v4s3gp": (3, 1, 0),
    "v4s3gp_nw": (3, 1, 1),
}
PAIR = {"v4s3p", "v4s3gp", "v4s3gp_nw"}


def device(platform_substring=None):
    """The first OpenCL device whose platform name contains `platform_substring`."""
    for p in cl.get_platforms():
        if platform_substring is None or platform_substring.lower() in p.name.lower():
            return p.get_devices()[0]
    raise RuntimeError(f"no OpenCL platform matching {platform_substring!r}: {[p.name for p in cl.get_platforms()]}")


def exponent_sums(bf16, block=64):
    """Ground truth for NOWRITE variants: per block, the sum of the BF16 exponents mod 2^16."""
    e = ((bf16 >> 7) & 0xFF).astype(np.int64)
    pad = -e.size % block
    return (np.concatenate([e, np.zeros(pad, np.int64)]).reshape(-1, block).sum(1) & 0xFFFF).astype(np.uint16)


class Decoder:
    """One variant of the decoder on one device. `source` replaces the variant's kernel
    source (mutation tests); `tiles` is the number of tiles a v3/v4 work-group decodes in
    turn (the tables are loaded once per work-group)."""

    def __init__(self, dev, threads=64, variant="v1", tiles=8, source=None):
        if threads % fmt.SUPERBLOCK:
            raise ValueError("threads must be a multiple of 32 (superblocks must not span work-groups)")
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {list(VARIANTS)}")
        self.dev, self.T, self.variant, self.tiles = dev, threads, variant, tiles
        self.ms, self.tspace, self.nowrite = VARIANTS[variant]
        self.ctx = cl.Context([dev])
        self.q = cl.CommandQueue(self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        if self.ms is None:
            prg = cl.Program(self.ctx, source or KERNEL_SRC).build()
            self.k_decode = cl.Kernel(prg, "decode_idx8")
        else:
            prg = cl.Program(self.ctx, source or FAST_SRC).build(
                options=[f"-DMS={self.ms}", f"-DTSPACE={self.tspace}", f"-DNOWRITE={self.nowrite}",
                         f"-DPAIR={int(variant in PAIR)}"]
            )
            self.k_decode = cl.Kernel(prg, "decode_idx8_fast")
        self.k_copy = cl.Kernel(cl.Program(self.ctx, COPY_SRC).build(), "copy_u16")

    def upload(self, t, n):
        """Device buffers for one unit (dict of df11pack fields) of n weights."""
        mf = cl.mem_flags
        ix = fmt.idx8_index(t)

        def buf(a):
            a = np.ascontiguousarray(a)
            if a.size == 0:
                a = np.zeros(1, a.dtype)  # OpenCL buffers cannot be empty
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)

        luts = np.ascontiguousarray(t["luts"])
        if self.ms is not None and ix["block"] != 64:
            raise ValueError(f"v3/v4 kernels are compiled for blocks of 64, not {ix['block']}")
        u = {
            "luts": buf(luts),
            "n_luts": luts.size // 256,
            "words": buf(fmt.words_be(t["encoded_exponent"]).astype(np.uint32)),
            "sm": buf(t["sign_mantissa"]),
            "lengths": buf(ix["lengths"]),
            "super": buf(ix["superblocks"].astype(np.uint32)),
            "esc_b": buf(ix["esc_blocks"].astype(np.uint32)),
            "esc_l": buf(ix["esc_lengths"].astype(np.uint32)),
            "n_esc": int(ix["esc_blocks"].size),
            "minlen": ix["minlen"],
            "block": ix["block"],
            "n_blocks": (n + ix["block"] - 1) // ix["block"],
            "n": n,
            "out": cl.Buffer(self.ctx, mf.WRITE_ONLY, 2 * (-(-n // ix["block"]) if self.nowrite else n)),
        }
        if self.ms == 0:
            u["tab"], u["tab_bytes"] = buf(fmt.fast_lut(luts)), 2 * 4096
        elif self.ms:
            m = fmt.multi_lut(luts, self.ms)
            u["tab"], u["tab_bytes"] = buf(m), m.itemsize * 4096
        return u

    def work_groups(self, n_blocks):
        """Work-groups launched for a unit of n_blocks idx8 blocks: one per tile of T blocks
        for v1; for v3/v4, the tiles divided among groups of `tiles` tiles each."""
        n_tiles = -(-n_blocks // self.T)
        return n_tiles if self.ms is None else max(1, -(-n_tiles // self.tiles))

    def run(self, u):
        """Launch the decoder once; returns the OpenCL event."""
        T, k = self.T, self.k_decode
        common = (
            u["luts"],
            np.int32(u["n_luts"]),
            u["words"],
            u["sm"],
            u["lengths"],
            u["super"],
            u["esc_b"],
            u["esc_l"],
            np.int32(u["n_esc"]),
            np.int32(u["minlen"]),
        )
        if self.ms is None:
            k.set_args(
                *common,
                np.int32(u["block"]),
                np.int32(u["n_blocks"]),
                np.int64(u["n"]),
                u["out"],
                cl.LocalMemory(u["n_luts"] * 256),
                cl.LocalMemory(4 * T),
                cl.LocalMemory(2 * T * (u["block"] + 2)),
            )
        else:
            stride = 64 + (self.ms - 1 if self.ms else 1)
            k.set_args(
                *common,
                np.int32(u["n_blocks"]),
                np.int64(u["n"]),
                u["tab"],
                u["out"],
                cl.LocalMemory(u["n_luts"] * 256 if self.tspace == 0 else 4),
                cl.LocalMemory(u["tab_bytes"] if self.tspace == 0 else 8),
                cl.LocalMemory(4 * T),
                cl.LocalMemory((T * stride + 3) // 4 * 4),
            )
        return cl.enqueue_nd_range_kernel(self.q, k, (self.work_groups(u["n_blocks"]) * T,), (T,))

    def decode(self, t, n):
        """Decode one unit; returns the BF16 bit patterns (u16, n), or for a NOWRITE variant one
        sum of exponent symbols per block (u16, mod 2^16)."""
        u = self.upload(t, n)
        self.run(u).wait()
        out = np.empty(u["n_blocks"] if self.nowrite else n, np.uint16)
        cl.enqueue_copy(self.q, out, u["out"]).wait()
        return out

    def time_decode(self, u, reps):
        """Kernel times in seconds (OpenCL profiling), after one warm-up launch."""
        self.run(u).wait()
        ts = []
        for _ in range(reps):
            e = self.run(u)
            e.wait()
            ts.append((e.profile.end - e.profile.start) * 1e-9)
        return ts

    def time_copy(self, n, reps):
        """Kernel times of copying n BF16 values (the uncompressed baseline)."""
        mf = cl.mem_flags
        src = cl.Buffer(self.ctx, mf.READ_ONLY, 2 * n)
        dst = cl.Buffer(self.ctx, mf.WRITE_ONLY, 2 * n)
        k = self.k_copy
        k.set_args(src, dst, np.int64(n))
        T = self.T
        size = (n + T - 1) // T * T
        cl.enqueue_nd_range_kernel(self.q, k, (size,), (T,)).wait()
        ts = []
        for _ in range(reps):
            e = cl.enqueue_nd_range_kernel(self.q, k, (size,), (T,))
            e.wait()
            ts.append((e.profile.end - e.profile.start) * 1e-9)
        return ts
