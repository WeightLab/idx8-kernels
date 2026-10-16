"""GPU kernels for the m3 format (m3.py): a full decode to BF16, and a fused decode +
matvec. Symbols are decoded as m3.decode_block does: a 12-bit table giving up to two
symbols, and the canonical code walked from length 13 for longer codes.

The fused kernel multiplies in the same order as kernels.fused_matvec2_idx8_v4, so
on the same weights and activations the two give the same bits."""
import math

import cupy as cp
import numpy as np

import m3
from kernels import _launch

SRC = r'''
// Shuffles within groups of 32 lanes: a CUDA warp, or half of an AMD wave64 (the
// width argument splits the wave; HIP's non-sync shuffles take no mask). Kernels
// here call such a group a warp: lane = tid & 31, warp = tid >> 5.
#if defined(__HIP__) || defined(__HIPCC_RTC__)
#define SHFL_UP32(v, o)   __shfl_up((v), (o), 32)
#define SHFL_DOWN32(v, o) __shfl_down((v), (o), 32)
#else
#define SHFL_UP32(v, o)   __shfl_up_sync(0xffffffffu, (v), (o))
#define SHFL_DOWN32(v, o) __shfl_down_sync(0xffffffffu, (v), (o))
#endif
typedef unsigned int u32;
typedef unsigned char u8;
typedef unsigned short u16;
typedef long long i64;
typedef unsigned long long u64;

struct Tables {                 // shared-memory copies of the decoding tables
    u32* fast; u32* first; u64* fc; u32* off; u16* syms;
};

__device__ __forceinline__ Tables load_tables(u8* smem, const u32* fast, const u32* first, const u64* fc,
                                              const u32* off, const u16* syms, int n_syms, int T, int tid)
{
    Tables t;
    t.fc = (u64*)smem;                       // 33 x 8
    t.fast = (u32*)(smem + 33 * 8);          // 4096 x 4
    t.first = t.fast + 4096;                 // 33 x 4
    t.off = t.first + 33;                    // 33 x 4
    t.syms = (u16*)(t.off + 33);             // n_syms x 2
    for (int k = tid; k < 4096; k += T) t.fast[k] = fast[k];
    for (int k = tid; k < 33; k += T) { t.first[k] = first[k]; t.fc[k] = fc[k]; t.off[k] = off[k]; }
    for (int k = tid; k < n_syms; k += T) t.syms[k] = syms[k];
    return t;
}
#define TABLE_BYTES(n_syms) (33 * 8 + 4096 * 4 + 33 * 4 * 2 + (((n_syms) * 2 + 15) & ~15))

// Block start: the superblock's base plus the lengths of the blocks before it in the warp.
__device__ __forceinline__ i64 block_start(i64 b, bool valid, const u8* lengths, const u32* superblocks,
                                           const u32* esc_blocks, const u32* esc_lens, int n_esc, int minlen)
{
    int len = 0;
    if (valid) {
        u32 code = lengths[b];
        if (code == 255u) {
            int lo = 0, hi = n_esc - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (esc_blocks[mid] < (u32)b) lo = mid + 1; else hi = mid;
            }
            len = (int)esc_lens[lo];
        } else {
            len = (int)code + minlen;
        }
    }
    int sum = len;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = SHFL_UP32(sum, o);
        if (lane >= o) sum += v;
    }
    return valid ? (i64)superblocks[b >> 5] + (i64)(sum - len) : 0;
}

// 64 symbols from bit p into row[0..64) (row[64] may be written too).
__device__ __forceinline__ void decode64(const u32* __restrict__ words, i64 p, const Tables& t, int max_len, u16* row)
{
    i64 wi = p >> 5;
    const int sh = (int)(p & 31);
    u64 buf = (((u64)words[wi] << 32) | words[wi + 1]) << sh;
    int nb = 64 - sh;
    wi += 2;
    for (int i = 0; i < 64; ) {
        if (nb < 32) { buf |= (u64)words[wi++] << (32 - nb); nb += 32; }
        const u32 e = t.fast[(u32)(buf >> 52)];
        const int k = (int)(e >> 26);
        if (k) {
            row[i] = (u16)(e & 0x7FF);
            row[i + 1] = (u16)((e >> 11) & 0x7FF);   // unused when k == 1: overwritten or past the end
            const int l = (int)(e >> 22) & 15;
            buf <<= l; nb -= l; i += k;
            continue;
        }
        const u32 w = (u32)(buf >> 32);
        int L = 13;
        u32 code = w >> 19;
        while (L < max_len && (u64)code >= t.fc[L]) { ++L; code = w >> (32 - L); }
        row[i++] = t.syms[t.off[L] + code - t.first[L]];
        buf <<= L; nb -= L;
    }
}

extern "C" __global__ void decode_m3(
    const u32* __restrict__ words, const u8* __restrict__ lengths, const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks, const u32* __restrict__ esc_lens, int n_esc, int minlen,
    int n_blocks, const u32* __restrict__ fast, const u32* __restrict__ first, const u64* __restrict__ fc,
    const u32* __restrict__ off, const u16* __restrict__ syms, int n_syms, int max_len,
    const u8* __restrict__ signs, const u8* __restrict__ nibbles, u16* __restrict__ out)
{
    constexpr int stride = 66;               // u16 per row: 64 + 1 spare, even
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x;
    const Tables t = load_tables(smem, fast, first, fc, off, syms, n_syms, T, tid);
    u16* s_row = (u16*)(smem + TABLE_BYTES(n_syms));
    const i64 b = (i64)blockIdx.x * T + tid;
    const bool valid = b < n_blocks;
    const i64 p = block_start(b, valid, lengths, superblocks, esc_blocks, esc_lens, n_esc, minlen);
    __syncthreads();
    if (valid) decode64(words, p, t, max_len, s_row + tid * stride);
    __syncthreads();
    const i64 base = (i64)blockIdx.x * T * 64;
    const i64 n = (i64)n_blocks * 64;
    for (int k = tid * 4; k < T * 64; k += T * 4) {       // four weights per step
        const i64 g = base + k;
        if (g >= n) break;
        const u16* r = s_row + (k >> 6) * stride + (k & 63);
        const u32 sb = signs[g >> 3];
        const u32 nb2 = *(const u16*)(nibbles + (g >> 1)); // 4 nibbles: byte 0 = g, g+1
        u64 o = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 sg = (sb >> (7 - ((int)(g & 7) + j))) & 1;
            const u32 lo = (nb2 >> (8 * (j >> 1) + ((j & 1) ? 0 : 4))) & 0xF;
            o |= (u64)((sg << 15) | ((u32)r[j] << 4) | lo) << (16 * j);
        }
        *(u64*)(out + g) = o;
    }
}

// y = W x for one matrix: blocks [b_first, b_first + b_count), rows of in_features (a
// multiple of 2048), BF16 out; the sums in fused_matvec2_idx8_v4's order.
extern "C" __global__ void fused_matvec_m3(
    const u32* __restrict__ words, const u8* __restrict__ lengths, const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks, const u32* __restrict__ esc_lens, int n_esc, int minlen,
    const u32* __restrict__ fast, const u32* __restrict__ first, const u64* __restrict__ fc,
    const u32* __restrict__ off, const u16* __restrict__ syms, int n_syms, int max_len,
    const u8* __restrict__ signs, const u8* __restrict__ nibbles,
    i64 b_first, i64 b_count, const u16* __restrict__ xin, int in_features,
    u16* __restrict__ out, int flip_sign)
{
    constexpr int stride = 68;               // u16 per row: 136 bytes, 8-byte aligned
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const Tables t = load_tables(smem, fast, first, fc, off, syms, n_syms, T, tid);
    u16* row = (u16*)(smem + TABLE_BYTES(n_syms)) + tid * stride;
    float* s_part = (float*)(smem + TABLE_BYTES(n_syms) + T * stride * 2);
    const i64 lb = (i64)blockIdx.x * T + tid;
    const i64 b = b_first + lb;
    const bool valid = lb < b_count;
    const i64 p = block_start(b, valid, lengths, superblocks, esc_blocks, esc_lens, n_esc, minlen);
    __syncthreads();
    float acc = 0.f;
    if (valid) {
        decode64(words, p, t, max_len, row);
        const i64 c0 = (lb * 64) % in_features;
        const u16* x = xin + c0;
        const u32 flip = flip_sign ? 1u : 0u;
        float acc2 = 0.f;
        #pragma unroll 2
        for (int k = 0; k < 64; k += 8) {
            const uint4 xv = *(const uint4*)(x + k);
            const i64 g = b * 64 + k;
            const u32 sb = signs[g >> 3];
            const u32 nb4 = *(const u32*)(nibbles + (g >> 1));
            const uint2 s01 = *(const uint2*)(row + k), s23 = *(const uint2*)(row + k + 4);
            const u32 sy[8] = {s01.x & 0xFFFF, s01.x >> 16, s01.y & 0xFFFF, s01.y >> 16,
                               s23.x & 0xFFFF, s23.x >> 16, s23.y & 0xFFFF, s23.y >> 16};
            const u32 xw[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const u32 sg = ((sb >> (7 - j)) & 1) ^ flip;
                const u32 lo = (nb4 >> (8 * (j >> 1) + ((j & 1) ? 0 : 4))) & 0xF;
                const float wv = __uint_as_float((sg << 31) | (sy[j] << 20) | (lo << 16));
                const float xf = __uint_as_float((j & 1) ? (xw[j >> 1] & 0xFFFF0000u) : (xw[j >> 1] << 16));
                if (j & 1) acc2 = fmaf(wv, xf, acc2); else acc = fmaf(wv, xf, acc);
            }
        }
        acc += acc2;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += SHFL_DOWN32(acc, o);
    if (lane == 0) s_part[warp] = acc;
    __syncthreads();
    const int spr = in_features >> 11;
    const int rows = (T >> 5) / spr;
    const i64 r = (i64)blockIdx.x * rows + tid;
    if (tid < rows && r * in_features < b_count * 64) {
        float y = 0.f;
        for (int j = 0; j < spr; ++j) y += s_part[tid * spr + j];
        const u32 f = __float_as_uint(y);
        out[r] = (u16)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
    }
}
'''

_mod, _fns = None, {}


def kernel(name):
    """One Function object per kernel: kernels._launch remembers the shared-memory
    opt-in by object."""
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=SRC, backend="nvrtc", options=("-std=c++14",))
    if name not in _fns:
        _fns[name] = _mod.get_function(name)
    return _fns[name]


def _table_bytes(n_syms):
    return 33 * 8 + 4096 * 4 + 33 * 4 * 2 + ((n_syms * 2 + 15) & ~15)


class M3Unit:
    """An m3 unit (m3.encode's dict) on the GPU."""

    def __init__(self, enc, threads=256):
        self.T = threads
        self.words = cp.asarray(enc["words"])
        self.lengths = cp.asarray(enc["lengths"])
        self.superblocks = cp.asarray(enc["superblocks"])
        esc = enc["esc_blocks"].size
        self.esc_blocks = cp.asarray(enc["esc_blocks"] if esc else np.zeros(1, np.uint32))
        self.esc_lens = cp.asarray(enc["esc_lengths"] if esc else np.zeros(1, np.uint32))
        self.n_esc, self.minlen = esc, enc["minlen"]
        self.signs, self.nibbles = cp.asarray(enc["signs"]), cp.asarray(enc["nibbles"])
        self.n, self.n_blocks = enc["n"], enc["n"] // m3.BLOCK
        st = m3.slow_tables(enc["code_len"])
        codes, first, offset, count, syms = m3.canonical(enc["code_len"])
        self.fast = cp.asarray(m3.fast_table(enc["code_len"]))
        self.first = cp.asarray(first[:33].astype(np.uint32))
        self.fc = cp.asarray((first[:33] + count[:33]).astype(np.uint64))
        self.off = cp.asarray(offset[:33].astype(np.uint32))
        self.syms = cp.asarray(st["syms"])
        self.n_syms, self.max_len = int(st["syms"].size), int(enc["code_len"].max())
        self._out = None

    def _common(self):
        return (self.words, self.lengths, self.superblocks, self.esc_blocks, self.esc_lens,
                np.int32(self.n_esc), np.int32(self.minlen))

    def _tables(self):
        return (self.fast, self.first, self.fc, self.off, self.syms, np.int32(self.n_syms), np.int32(self.max_len))

    def decode(self, out=None, stream=None):
        if out is None:
            if self._out is None:
                self._out = cp.empty(self.n, cp.uint16)
            out = self._out
        shared = _table_bytes(self.n_syms) + self.T * 66 * 2
        _launch(kernel("decode_m3"), (math.ceil(self.n_blocks / self.T),), (self.T,),
                self._common()[:5] + (np.int32(self.n_esc), np.int32(self.minlen), np.int32(self.n_blocks))
                + self._tables() + (self.signs, self.nibbles, out), shared, stream)
        return out


class FusedM3:
    """y = W x for one matrix of an m3 unit (fused_matvec_m3), as FusedMatvec2 does."""

    def __init__(self, unit, first_block, out_features, in_features):
        assert in_features % 2048 == 0 and first_block % 32 == 0
        self.u, self.b0, self.out_f, self.in_f = unit, first_block, out_features, in_features
        self.n_blocks = out_features * in_features // 64
        spr = in_features // 2048
        self.T = 32 * spr * max(1, 16 // spr)
        self.grid = (math.ceil(out_features / ((self.T // 32) // spr)),)
        self.shared = _table_bytes(unit.n_syms) + self.T * 68 * 2 + (self.T // 32) * 4

    def __call__(self, x_ptr, out_ptr, stream=None, flip_sign=False):
        u = self.u
        _launch(kernel("fused_matvec_m3"), self.grid, (self.T,),
                u._common() + u._tables() + (u.signs, u.nibbles, np.int64(self.b0), np.int64(self.n_blocks),
                                             np.uint64(x_ptr), np.int32(self.in_f), np.uint64(out_ptr),
                                             np.int32(1 if flip_sign else 0)), self.shared, stream)
