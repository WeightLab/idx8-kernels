"""GPU kernels for df11pack units: the idx8 decoders written here (v1-v4) and the official
DF11 kernel (`decode.ptx` from the `dfloat11` package) launched as its own hook launches it,
which write BF16 weights to global memory; and the fused decode + matvec kernels
(FusedMatvec2 variants 2-5, FusedMatvecAny, FusedMoE), which never write the weights."""
import math

import cupy as cp
import numpy as np

IDX8_SRC = r'''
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
typedef unsigned int   u32;
typedef unsigned char  u8;
typedef unsigned short u16;
typedef long long      i64;

// MSB-aligned 32-bit window at bit p; words[] are big-endian u32.
// From bf16-exponent-compression/gpu_kernels.py.
__device__ __forceinline__ u32 peek32(const u32* __restrict__ w, i64 p)
{
    i64 wi = p >> 5;
    int s = (int)(p & 31);
    u32 hi = w[wi];
    if (s == 0) return hi;
    return (hi << s) | (w[wi + 1] >> (32 - s));
}

// One thread per idx8 block of `block` weights. A block's start is its
// superblock's base plus the lengths of the blocks before it in the warp
// (an exclusive prefix sum over the lanes); code 255 means the length is in the
// escape table. Symbols are decoded with DF11's hierarchical 8-bit LUTs; output
// is staged in shared memory and written coalesced.
extern "C" __global__ void decode_idx8(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block, int n_blocks, i64 n_elements,
    u16* __restrict__ out)
{
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8*  s_lut = smem;
    u16* s_out = (u16*)(smem + ((lut_bytes + 15) & ~15));
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];

    const int b = blockIdx.x * T + tid;
    int len = 0;
    if (b < n_blocks) {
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();

    const u8* s_lens = s_lut + lut_bytes - 256;
    const int stride = block + 2;          // odd word stride: no bank conflicts
    if (b < n_blocks) {
        i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
        const i64 start = (i64)b * block;
        const i64 end = min(start + (i64)block, n_elements);
        for (i64 i = start; i < end; ++i) {
            const u32 w = peek32(words, p);
            int table = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            const u8 sm = sign_mantissa[i];
            s_out[tid * stride + (int)(i - start)] =
                (u16)(((u32)(sm & 0x80) << 8) | ((u32)v << 7) | (u32)(sm & 0x7F));
            p += s_lens[v];
        }
    }
    __syncthreads();

    const i64 base = (i64)blockIdx.x * T * block;
    const int total = T * block;
    for (int k = tid; k < total; k += T) {
        const i64 g = base + k;
        if (g < n_elements) out[g] = s_out[(k / block) * stride + (k % block)];
    }
}
// The v2/v3 kernels' body, for thread block `bx`, over blocks b0 .. n_blocks-1 (b0
// a multiple of 32, so warps stay aligned to superblocks). Element g goes to
// out_a[g - out0] below `split`, else to out_b[g - split].
// FAST (v3): each thread keeps its bits in a 64-bit register buffer, loading a
// word only when fewer than 32 bits are left, and decodes with `flut` (units.py
// fast_lut: 4096 entries of length << 8 | symbol) in one lookup, walking DF11's
// tables only for codes longer than 12 bits.
// MS (v4, 3 or 4; 0 = off): look up `mlut` (units.py multi_lut) instead of `flut`:
// up to MS symbols per 12-bit window, walking DF11's tables only when the window
// starts with a longer code. A lookup may run past the block's last symbol: the
// row has MS - 1 spare bytes for that, and the extra symbols are never read.
template <int MS> struct MEntry { typedef u32 T; };

// DIRECT: weights g .. g+3 from four exponent bytes (e4, byte j = weight g + j) and their
// sign/mantissa bytes, one 8-byte store (g is a multiple of 4, so is split).
__device__ __forceinline__ void idx8_put4(i64 g, u32 e4, const u8* __restrict__ sign_mantissa,
                                          u16* __restrict__ out_a, i64 split, u16* __restrict__ out_b, i64 out0)
{
    const u32 sm4 = *(const u32*)(sign_mantissa + g);
    unsigned long long o = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const u32 sm = (sm4 >> (8 * j)) & 0xFF;
        o |= (unsigned long long)(((sm & 0x80) << 8) | (((e4 >> (8 * j)) & 0xFF) << 7) | (sm & 0x7F)) << (16 * j);
    }
    if (g < split) *(unsigned long long*)(out_a + (g - out0)) = o;
    else           *(unsigned long long*)(out_b + (g - split)) = o;
}
template <> struct MEntry<4> { typedef unsigned long long T; };

// NOWRITE (measurement only, bench_parts.py): decode, but instead of staging the
// symbols and writing BF16, write each block's sum of exponent symbols (mod 2^16)
// to out_a[b]: the cost of decoding alone.
// GMLUT (v4 only, added 2026-11-26 for AMD's 64 KiB LDS): read mlut from global memory
// instead of copying it to shared memory (16 KiB less shared memory per thread block).
// DIRECT (v4 only, same reason): no exponent staging; each thread keeps up to 7 pending
// exponents in a register and writes its own block 4 weights at a time (no shared
// memory per thread, at the cost of uncoalesced 8-byte stores, 128 bytes apart per lane).
template <bool FAST, int MS, bool NOWRITE = false, bool GMLUT = false, bool DIRECT = false>
__device__ __forceinline__ void idx8_body(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block_arg, int n_blocks, i64 n_elements,
    u16* __restrict__ out_a, i64 split, u16* __restrict__ out_b, int bx0, int nbx,
    i64 b0, i64 out0, const u16* __restrict__ flut,
    const typename MEntry<MS>::T* __restrict__ mlut)
{
    typedef typename MEntry<MS>::T ME;
    constexpr int block = 64;               // idx8's block; checked on the host
    constexpr int stride = block + (MS ? MS - 1 : 1);   // bytes; spreads the banks
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u16* s_flut = (u16*)(smem + ((lut_bytes + 15) & ~15));
    const ME* s_mlut = GMLUT ? mlut : (const ME*)s_flut;   // v4 uses mlut in flut's place
    u8* s_exp = (u8*)s_flut + (MS && !GMLUT ? 4096 * sizeof(ME) : FAST && !MS ? 4096 * 2 : 0);
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    if (MS) {
        if (!GMLUT)
            for (int k = tid; k < 4096; k += T) ((ME*)s_flut)[k] = mlut[k];
    } else if (FAST)
        for (int k = tid; k < 4096; k += T) s_flut[k] = flut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    // Tiles of T idx8 blocks each; a thread block does nbx of them, so the tables
    // above are loaded once per nbx tiles.
    for (int bx = bx0; bx < bx0 + nbx; ++bx) {
        const i64 first = b0 + (i64)bx * T;
        if (first >= n_blocks) break;       // uniform across the thread block
        const i64 b = first + tid;
        int len = 0;
        if (b < n_blocks) {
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
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = SHFL_UP32(sum, off);
            if (lane >= off) sum += v;
        }
        __syncthreads();                    // tables loaded; previous tile written out

        if (b < n_blocks) {
            i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
            const i64 start = b * block;
            const int cnt = (int)min((i64)block, n_elements - start);
            if (FAST) {
                i64 wi = p >> 5;
                const int sh = (int)(p & 31);
                unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
                int nb = 64 - sh;
                wi += 2;
                u32 acc = 0;
                unsigned long long ebuf = 0;    // DIRECT: pending exponents, byte j = weight wpos + j
                int ne = 0, wpos = 0;
                for (int i = 0; i < cnt; ) {
                    if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
                    u32 e = 0;
                    if (MS) {
                        const ME m = s_mlut[(u32)(buf >> 52)];
                        const int k = (int)(m >> (8 * MS + 4));
                        if (k) {            // bytes past the k-th are rewritten or unused
                            #pragma unroll
                            for (int j = 0; j < MS; ++j)
                                if (DIRECT) {
                                    if (j < k && i + j < cnt) { ebuf |= ((m >> (8 * j)) & 0xFFull) << (8 * ne); ++ne; }
                                }
                                else if (!NOWRITE) s_exp[tid * stride + i + j] = (u8)(m >> (8 * j));
                                else if (j < k && i + j < cnt) acc += (u32)(m >> (8 * j)) & 0xFF;
                            if (DIRECT)
                                while (ne >= 4) {
                                    idx8_put4(start + wpos, (u32)ebuf, sign_mantissa, out_a, split, out_b, out0);
                                    ebuf >>= 32; ne -= 4; wpos += 4;
                                }
                            const int l = (int)(m >> (8 * MS)) & 15;
                            buf <<= l;
                            nb -= l;
                            i += k;
                            continue;
                        }
                    } else {
                        e = s_flut[(u32)(buf >> 52)];
                    }
                    u8 v; int l;
                    if (e) { v = (u8)(e & 0xFF); l = (int)(e >> 8); }
                    else {
                        const u32 w = (u32)(buf >> 32);
                        int table = 0, shift = 24;
                        v = s_lut[(w >> 24) & 0xFF];
                        while (v >= 240 && shift > 0) {
                            table = 256 - v;
                            shift -= 8;
                            v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
                        }
                        l = s_lens[v];
                    }
                    if (DIRECT) {
                        ebuf |= (unsigned long long)v << (8 * ne); ++ne;
                        if (ne >= 4) {
                            idx8_put4(start + wpos, (u32)ebuf, sign_mantissa, out_a, split, out_b, out0);
                            ebuf >>= 32; ne -= 4; wpos += 4;
                        }
                    }
                    else if (NOWRITE) acc += v; else s_exp[tid * stride + i] = v;
                    buf <<= l;
                    nb -= l;
                    ++i;
                }
                if (DIRECT)                     // a last block whose length is not a multiple of 4
                    for (int j = 0; j < ne; ++j) {
                        const i64 g = start + wpos + j;
                        const u32 sm = sign_mantissa[g];
                        const u16 o = (u16)(((sm & 0x80) << 8) | ((u32)((ebuf >> (8 * j)) & 0xFF) << 7) | (sm & 0x7F));
                        if (g < split) out_a[g - out0] = o; else out_b[g - split] = o;
                    }
                if (NOWRITE) out_a[b] = (u16)acc;
            } else {
                for (int i = 0; i < cnt; ++i) {
                    const u32 w = peek32(words, p);
                    int table = 0, shift = 24;
                    u8 v = s_lut[(w >> 24) & 0xFF];
                    while (v >= 240 && shift > 0) {
                        table = 256 - v;
                        shift -= 8;
                        v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
                    }
                    s_exp[tid * stride + i] = v;
                    p += s_lens[v];
                }
            }
        }
        __syncthreads();
        if (NOWRITE || DIRECT) continue;

        // Write-out, four weights per step: one u32 read of sign/mantissa bytes,
        // one u64 store (tiles, splits and rows are all multiples of 4 weights).
        const i64 base = first * block;
        const int total = T * block;
        for (int k = tid * 4; k < total; k += T * 4) {
            const i64 g = base + k;
            if (g >= n_elements) break;
            const u8* e = s_exp + (k >> 6) * stride + (k & 63);
            if (g + 4 <= n_elements) {
                const u32 sm4 = *(const u32*)(sign_mantissa + g);
                unsigned long long o = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u32 sm = (sm4 >> (8 * j)) & 0xFF;
                    o |= (unsigned long long)(((sm & 0x80) << 8) | ((u32)e[j] << 7) | (sm & 0x7F)) << (16 * j);
                }
                if (g < split) *(unsigned long long*)(out_a + (g - out0)) = o;
                else           *(unsigned long long*)(out_b + (g - split)) = o;
            } else {
                for (int j = 0; g + j < n_elements; ++j) {
                    const u32 sm = sign_mantissa[g + j];
                    const u16 v = (u16)(((sm & 0x80) << 8) | ((u32)e[j] << 7) | (sm & 0x7F));
                    if (g + j < split) out_a[g + j - out0] = v; else out_b[g + j - split] = v;
                }
            }
        }
    }
}

extern "C" __global__ void decode_idx8_v2(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block, int n_blocks, i64 n_elements,
    u16* __restrict__ out, int tiles)
{
    idx8_body<false, 0>(luts, n_luts, words, sign_mantissa, lengths, superblocks, esc_blocks,
                        esc_lens, n_esc, minlen, block, n_blocks, n_elements,
                        out, n_elements, out, blockIdx.x * tiles, tiles, 0, 0, 0, 0);
}

extern "C" __global__ void decode_idx8_v3(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block, int n_blocks, i64 n_elements,
    u16* __restrict__ out, const u16* __restrict__ flut, int tiles)
{
    idx8_body<true, 0>(luts, n_luts, words, sign_mantissa, lengths, superblocks, esc_blocks,
                       esc_lens, n_esc, minlen, block, n_blocks, n_elements,
                       out, n_elements, out, blockIdx.x * tiles, tiles, 0, 0, flut, 0);
}

// v4: v3 plus the multi-symbol table, MS = 3 (u32 entries) or 4 (u64).
#define DECODE_V4(MS)                                                                   \
extern "C" __global__ void decode_idx8_v4s##MS(                                         \
    const u8*  __restrict__ luts, int n_luts,                                           \
    const u32* __restrict__ words,                                                      \
    const u8*  __restrict__ sign_mantissa,                                              \
    const u8*  __restrict__ lengths,                                                    \
    const u32* __restrict__ superblocks,                                                \
    const u32* __restrict__ esc_blocks,                                                 \
    const u32* __restrict__ esc_lens, int n_esc,                                        \
    int minlen, int block, int n_blocks, i64 n_elements,                                \
    u16* __restrict__ out, const u16* __restrict__ flut /* unused */,                   \
    const MEntry<MS>::T* __restrict__ mlut, int tiles)                                  \
{                                                                                       \
    idx8_body<true, MS>(luts, n_luts, words, sign_mantissa, lengths, superblocks,       \
                        esc_blocks, esc_lens, n_esc, minlen, block, n_blocks, n_elements, \
                        out, n_elements, out, blockIdx.x * tiles, tiles, 0, 0, flut, mlut); \
}
DECODE_V4(3)
DECODE_V4(4)

// v4 with half the exponent stage (2026-11-26, AMD): each thread decodes its 64-weight block in two halves of 32 and the
// thread block writes each half out before decoding the next, so the stage is 32 + MS bytes per thread (v4: 64 + MS - 1).
// The bit reader's state carries over between the halves; a multi-symbol lookup that runs past position 32 leaves up to
// MS - 1 bytes beyond it, moved to the row's start for the second half. GMLUT as in idx8_body. Same output as v4.
template <int MS, bool GMLUT>
__device__ __forceinline__ void idx8_body_half(
    const u8*  __restrict__ luts, int n_luts, const u32* __restrict__ words, const u8* __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths, const u32* __restrict__ superblocks, const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc, int minlen, int n_blocks, i64 n_elements,
    u16* __restrict__ out, int bx0, int nbx, const typename MEntry<MS>::T* __restrict__ mlut)
{
    typedef typename MEntry<MS>::T ME;
    constexpr int block = 64, half = 32, stride = half + MS;   // odd for MS = 3: spreads the banks
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u8* s_tab = smem + ((lut_bytes + 15) & ~15);
    const ME* s_mlut = GMLUT ? mlut : (const ME*)s_tab;
    u8* s_exp = s_tab + (GMLUT ? 0 : 4096 * sizeof(ME));
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    if (!GMLUT)
        for (int k = tid; k < 4096; k += T) ((ME*)s_tab)[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;
    u8* row = s_exp + tid * stride;
    for (int bx = bx0; bx < bx0 + nbx; ++bx) {
        const i64 first = (i64)bx * T;
        if (first >= n_blocks) break;
        const i64 b = first + tid;
        int len = 0;
        if (b < n_blocks) {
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
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = SHFL_UP32(sum, off);
            if (lane >= off) sum += v;
        }
        __syncthreads();                    // tables loaded; previous tile written out
        unsigned long long buf = 0;
        int nb = 0, i = 0, cnt = 0;
        i64 wi = 0;
        if (b < n_blocks) {
            const i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
            cnt = (int)min((i64)block, n_elements - b * block);
            wi = p >> 5;
            const int sh = (int)(p & 31);
            buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
            nb = 64 - sh;
            wi += 2;
        }
        for (int h = 0; h < 2; ++h) {
            const int off = half * h, lim = min(cnt, off + half);
            while (i < lim) {
                if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
                const ME m = s_mlut[(u32)(buf >> 52)];
                const int k = (int)(m >> (8 * MS + 4));
                if (k) {
                    #pragma unroll
                    for (int j = 0; j < MS; ++j) row[i - off + j] = (u8)(m >> (8 * j));
                    const int l = (int)(m >> (8 * MS)) & 15;
                    buf <<= l; nb -= l; i += k;
                    continue;
                }
                const u32 w = (u32)(buf >> 32);
                int table = 0, shift = 24;
                u8 v = s_lut[(w >> 24) & 0xFF];
                while (v >= 240 && shift > 0) {
                    table = 256 - v;
                    shift -= 8;
                    v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
                }
                row[i - off] = v;
                const int l = s_lens[v];
                buf <<= l; nb -= l; ++i;
            }
            __syncthreads();
            for (int k = tid * 4; k < T * half; k += T * 4) {   // half h of every block of the tile, 4 weights a step
                const i64 bb = first + (k >> 5);
                const i64 g = bb * block + off + (k & 31);
                if (bb >= n_blocks || g >= n_elements) continue;
                const u8* e = s_exp + (k >> 5) * stride + (k & 31);
                if (g + 4 <= n_elements) {
                    const u32 sm4 = *(const u32*)(sign_mantissa + g);
                    unsigned long long o = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const u32 sm = (sm4 >> (8 * j)) & 0xFF;
                        o |= (unsigned long long)(((sm & 0x80) << 8) | ((u32)e[j] << 7) | (sm & 0x7F)) << (16 * j);
                    }
                    *(unsigned long long*)(out + g) = o;
                } else {
                    for (int j = 0; g + j < n_elements; ++j) {
                        const u32 sm = sign_mantissa[g + j];
                        out[g + j] = (u16)(((sm & 0x80) << 8) | ((u32)e[j] << 7) | (sm & 0x7F));
                    }
                }
            }
            __syncthreads();                // half written out: the row may be reused
            if (h == 0)
                for (int q = half; q < i; ++q) row[q - half] = row[q];   // at most MS - 1 bytes past position 32
        }
    }
}

#define DECODE_V4H(MS, SUF, G)                                                          \
extern "C" __global__ void decode_idx8_v4s##MS##SUF(                                    \
    const u8*  __restrict__ luts, int n_luts,                                           \
    const u32* __restrict__ words,                                                      \
    const u8*  __restrict__ sign_mantissa,                                              \
    const u8*  __restrict__ lengths,                                                    \
    const u32* __restrict__ superblocks,                                                \
    const u32* __restrict__ esc_blocks,                                                 \
    const u32* __restrict__ esc_lens, int n_esc,                                        \
    int minlen, int block, int n_blocks, i64 n_elements,                                \
    u16* __restrict__ out, const u16* __restrict__ flut /* unused */,                   \
    const MEntry<MS>::T* __restrict__ mlut, int tiles)                                  \
{                                                                                       \
    idx8_body_half<MS, G>(luts, n_luts, words, sign_mantissa, lengths, superblocks,     \
                          esc_blocks, esc_lens, n_esc, minlen, n_blocks, n_elements,    \
                          out, blockIdx.x * tiles, tiles, mlut);                        \
}
DECODE_V4H(3, _h, false)
DECODE_V4H(3, _gh, true)
DECODE_V4H(4, _h, false)
DECODE_V4H(4, _gh, true)

// v4 variants for small shared memory (2026-11-26, AMD): g = mlut in global memory,
// d = direct write without staging, gd = both. Same output as v4, bit for bit.
#define DECODE_V4X(MS, SUF, G, D)                                                       \
extern "C" __global__ void decode_idx8_v4s##MS##SUF(                                    \
    const u8*  __restrict__ luts, int n_luts,                                           \
    const u32* __restrict__ words,                                                      \
    const u8*  __restrict__ sign_mantissa,                                              \
    const u8*  __restrict__ lengths,                                                    \
    const u32* __restrict__ superblocks,                                                \
    const u32* __restrict__ esc_blocks,                                                 \
    const u32* __restrict__ esc_lens, int n_esc,                                        \
    int minlen, int block, int n_blocks, i64 n_elements,                                \
    u16* __restrict__ out, const u16* __restrict__ flut /* unused */,                   \
    const MEntry<MS>::T* __restrict__ mlut, int tiles)                                  \
{                                                                                       \
    idx8_body<true, MS, false, G, D>(luts, n_luts, words, sign_mantissa, lengths, superblocks, \
                        esc_blocks, esc_lens, n_esc, minlen, block, n_blocks, n_elements, \
                        out, n_elements, out, blockIdx.x * tiles, tiles, 0, 0, flut, mlut); \
}
DECODE_V4X(3, _g, true, false)
DECODE_V4X(3, _d, false, true)
DECODE_V4X(3, _gd, true, true)
DECODE_V4X(4, _g, true, false)
DECODE_V4X(4, _d, false, true)
DECODE_V4X(4, _gd, true, true)

// Decode only (NOWRITE above), v3 and v4 with 3 symbols; measurement only.
extern "C" __global__ void decode_idx8_v3_nowrite(
    const u8*  __restrict__ luts, int n_luts, const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa, const u8* __restrict__ lengths,
    const u32* __restrict__ superblocks, const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc, int minlen, int block, int n_blocks,
    i64 n_elements, u16* __restrict__ out, const u16* __restrict__ flut, int tiles)
{
    idx8_body<true, 0, true>(luts, n_luts, words, sign_mantissa, lengths, superblocks, esc_blocks,
                             esc_lens, n_esc, minlen, block, n_blocks, n_elements,
                             out, n_elements, out, blockIdx.x * tiles, tiles, 0, 0, flut, 0);
}
extern "C" __global__ void decode_idx8_v4s3_nowrite(
    const u8*  __restrict__ luts, int n_luts, const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa, const u8* __restrict__ lengths,
    const u32* __restrict__ superblocks, const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc, int minlen, int block, int n_blocks,
    i64 n_elements, u16* __restrict__ out, const u16* __restrict__ flut,
    const u32* __restrict__ mlut, int tiles)
{
    idx8_body<true, 3, true>(luts, n_luts, words, sign_mantissa, lengths, superblocks, esc_blocks,
                             esc_lens, n_esc, minlen, block, n_blocks, n_elements,
                             out, n_elements, out, blockIdx.x * tiles, tiles, 0, 0, flut, mlut);
}

// Several units in one launch, chosen on the GPU: blockIdx.y picks sel[y], a row
// of `table` (seven pointers, then n_luts, n_esc, minlen, n_blocks, n, the fast
// table's pointer, 0 for the v2 path, and v4's multi-symbol table pointer and MS,
// 0 and 0 without it). A table holds units of one kernel version only. Unit u writes its first `split` elements to out_a + u * stride_a and the
// rest to out_b + u * stride_b. `sel` can be a router's top-k output, so no host
// round trip is needed; a unit listed twice is written twice, with equal values.
extern "C" __global__ void decode_idx8_multi(
    const i64* __restrict__ table, const i64* __restrict__ sel, int block,
    u16* __restrict__ out_a, i64 stride_a, i64 split,
    u16* __restrict__ out_b, i64 stride_b, int tiles)
{
    const i64 u = sel[blockIdx.y];
    const i64* r = table + u * 15;
    const int n_blocks = (int)r[10];
    if ((i64)blockIdx.x * tiles * blockDim.x >= n_blocks) return;   // uniform per block
#define MULTI_BODY(FAST, MS, FL, ML)                                                     \
        idx8_body<FAST, MS>((const u8*)r[0], (int)r[7], (const u32*)r[1], (const u8*)r[2], \
                            (const u8*)r[3], (const u32*)r[4], (const u32*)r[5], (const u32*)r[6], \
                            (int)r[8], (int)r[9], block, n_blocks, r[11],                 \
                            out_a + u * stride_a, split, out_b + u * stride_b,            \
                            blockIdx.x * tiles, tiles, 0, 0, FL, ML)
    if (r[14] == 3)      MULTI_BODY(true, 3, 0, (const u32*)r[13]);
    else if (r[14] == 4) MULTI_BODY(true, 4, 0, (const unsigned long long*)r[13]);
    else if (r[12])      MULTI_BODY(true, 0, (const u16*)r[12], 0);
    else                 MULTI_BODY(false, 0, 0, 0);
}

// Rows of a matrix unit (an embedding): blockIdx.y decodes row ids[y], of
// row_blocks idx8 blocks (a multiple of 32), into out + y * row_blocks * block.
extern "C" __global__ void decode_idx8_rows(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block, const i64* __restrict__ ids, int row_blocks,
    u16* __restrict__ out, const u16* __restrict__ flut, const void* __restrict__ mlut, int ms)
{
    const i64 b0 = ids[blockIdx.y] * row_blocks;
    const i64 row = (i64)row_blocks * block;
#define ROWS_BODY(FAST, MS, FL, ML)                                                      \
        idx8_body<FAST, MS>(luts, n_luts, words, sign_mantissa, lengths, superblocks, esc_blocks, \
                            esc_lens, n_esc, minlen, block, (int)(b0 + row_blocks),        \
                            (b0 + row_blocks) * block, out + blockIdx.y * row, (i64)1 << 62, out, \
                            blockIdx.x, 1, b0, b0 * block, FL, ML)
    if (ms == 3)      ROWS_BODY(true, 3, 0, (const u32*)mlut);
    else if (ms == 4) ROWS_BODY(true, 4, 0, (const unsigned long long*)mlut);
    else if (flut)    ROWS_BODY(true, 0, flut, 0);
    else              ROWS_BODY(false, 0, 0, 0);
}
// Fused decode + matvec (prototype, bench_fused.py): y += W x for one token, with W
// an idx8 unit (v4 table, 3 symbols) that is never written out. One thread decodes
// one 64-weight block into its shared-memory row, as v4 does, then multiplies it
// with the matching 64 activations; a warp (one superblock: 2,048 weights, all in
// one row, since every in_features here is a multiple of 2,048) sums its lanes and
// lane 0 adds the result to y[row] with atomicAdd (fp32; the order of the 2-6 adds
// per row is not fixed). mats: per matrix, first superblock, in_features, the
// activations' address (BF16) and the row offset of its outputs in y.
extern "C" __global__ void fused_matvec_idx8_v4(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int n_blocks, const u32* __restrict__ mlut,
    const i64* __restrict__ mats, int n_mats, float* __restrict__ y, int flip_sign)
{
    constexpr int MS = 3, stride = 68;      // 4-byte rows (17 words: odd, no bank conflicts)
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u32* s_mlut = (u32*)(smem + ((lut_bytes + 15) & ~15));
    u8* s_exp = (u8*)s_mlut + 4096 * 4;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 b = (i64)blockIdx.x * T + tid;
    int len = 0;
    if (b < n_blocks) {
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();                        // tables loaded
    float acc = 0.f;
    if (b < n_blocks) {                     // every unit here is whole blocks
        i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
        i64 wi = p >> 5;
        const int sh = (int)(p & 31);
        unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
        int nb = 64 - sh;
        wi += 2;
        u8* row = s_exp + tid * stride;
        for (int i = 0; i < 64; ) {
            if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
            const u32 m = s_mlut[(u32)(buf >> 52)];
            const int k = (int)(m >> (8 * MS + 4));
            if (k) {
                #pragma unroll
                for (int j = 0; j < MS; ++j) row[i + j] = (u8)(m >> (8 * j));
                const int l = (int)(m >> (8 * MS)) & 15;
                buf <<= l; nb -= l; i += k;
                continue;
            }
            const u32 w = (u32)(buf >> 32);
            int table = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            row[i] = v;
            const int l = s_lens[v];
            buf <<= l; nb -= l; ++i;
        }
        // Which matrix, row and columns this block covers.
        const i64 sb = b >> 5;
        int mi = 0;
        while (mi + 1 < n_mats && mats[(mi + 1) * 4] <= sb) ++mi;
        const i64* mr = mats + mi * 4;
        const i64 local = (b - mr[0] * 32) * 64;
        const i64 in = mr[1];
        const i64 r = local / in, c0 = local % in;
        const unsigned short* x = (const unsigned short*)mr[2] + c0;
        // Four weights at a time: BF16 high bytes (sign, exponent >> 1) and low bytes
        // (exponent & 1, mantissa) built bytewise, then interleaved into two BF16 pairs.
        const u8* smb = sign_mantissa + b * 64;
        const u32 flip = flip_sign ? 0x80808080u : 0u;
        float acc2 = 0.f;
        #pragma unroll 2
        for (int k = 0; k < 64; k += 8) {
            const uint4 xv = *(const uint4*)(x + k);
            const uint2 sv = *(const uint2*)(smb + k);
            const uint2 ev = make_uint2(*(const u32*)(row + k), *(const u32*)(row + k + 4));  // rows: 4-byte aligned
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 sm4 = h ? sv.y : sv.x, e4 = h ? ev.y : ev.x;
                const u32 hi = ((sm4 & 0x80808080u) ^ flip) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const u32 lo = ((e4 << 7) & 0x80808080u) | (sm4 & 0x7F7F7F7Fu);
                const u32 w01 = __byte_perm(lo, hi, 0x5140), w23 = __byte_perm(lo, hi, 0x7362);
                const u32 x01 = h ? xv.z : xv.x, x23 = h ? xv.w : xv.y;
                acc  = fmaf(__uint_as_float(w01 << 16), __uint_as_float(x01 << 16), acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xFFFF0000u), __uint_as_float(x01 & 0xFFFF0000u), acc2);
                acc  = fmaf(__uint_as_float(w23 << 16), __uint_as_float(x23 << 16), acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xFFFF0000u), __uint_as_float(x23 & 0xFFFF0000u), acc2);
            }
        }
        acc += acc2;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += SHFL_DOWN32(acc, off);
        if (lane == 0) atomicAdd(y + mr[3] + r, acc);
    }
}
// Fused decode + matvec, v2 (runtime): y = W x for one matrix of a unit, blocks
// [b_first, b_first + b_count) (b_first a multiple of 32: matrices start on a
// superblock, as every matrix here is whole superblocks). Decoding and the
// per-thread product are as in fused_matvec_idx8_v4; then each CUDA block sums its
// rows in a fixed order and writes them as BF16 (round to nearest even), so the
// result is the same on every run. A CUDA block must hold whole rows: blockDim.x / 32
// a multiple of in_features / 2048 (checked on the host).
extern "C" __global__ void fused_matvec2_idx8_v4(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, const u32* __restrict__ mlut,
    i64 b_first, i64 b_count, const unsigned short* __restrict__ xin, int in_features,
    unsigned short* __restrict__ out, int flip_sign)
{
    constexpr int MS = 3, stride = 68;
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u32* s_mlut = (u32*)(smem + ((lut_bytes + 15) & ~15));
    u8* s_exp = (u8*)s_mlut + 4096 * 4;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* s_part = (float*)(s_exp + T * stride);          // T * stride is a multiple of 4
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 lb = (i64)blockIdx.x * T + tid;              // block index within the matrix
    const i64 b = b_first + lb;
    const bool valid = lb < b_count;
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();                        // tables loaded
    float acc = 0.f;
    if (valid) {
        i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
        i64 wi = p >> 5;
        const int sh = (int)(p & 31);
        unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
        int nb = 64 - sh;
        wi += 2;
        u8* row = s_exp + tid * stride;
        for (int i = 0; i < 64; ) {
            if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
            const u32 m = s_mlut[(u32)(buf >> 52)];
            const int k = (int)(m >> (8 * MS + 4));
            if (k) {
                #pragma unroll
                for (int j = 0; j < MS; ++j) row[i + j] = (u8)(m >> (8 * j));
                const int l = (int)(m >> (8 * MS)) & 15;
                buf <<= l; nb -= l; i += k;
                continue;
            }
            const u32 w = (u32)(buf >> 32);
            int table = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            row[i] = v;
            const int l = s_lens[v];
            buf <<= l; nb -= l; ++i;
        }
        const i64 c0 = (lb * 64) % in_features;
        const unsigned short* x = xin + c0;
        const u8* smb = sign_mantissa + b * 64;
        const u32 flip = flip_sign ? 0x80808080u : 0u;
        float acc2 = 0.f;
        #pragma unroll 2
        for (int k = 0; k < 64; k += 8) {
            const uint4 xv = *(const uint4*)(x + k);
            const uint2 sv = *(const uint2*)(smb + k);
            const uint2 ev = make_uint2(*(const u32*)(row + k), *(const u32*)(row + k + 4));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 sm4 = h ? sv.y : sv.x, e4 = h ? ev.y : ev.x;
                const u32 hi = ((sm4 & 0x80808080u) ^ flip) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const u32 lo = ((e4 << 7) & 0x80808080u) | (sm4 & 0x7F7F7F7Fu);
                const u32 w01 = __byte_perm(lo, hi, 0x5140), w23 = __byte_perm(lo, hi, 0x7362);
                const u32 x01 = h ? xv.z : xv.x, x23 = h ? xv.w : xv.y;
                acc  = fmaf(__uint_as_float(w01 << 16), __uint_as_float(x01 << 16), acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xFFFF0000u), __uint_as_float(x01 & 0xFFFF0000u), acc2);
                acc  = fmaf(__uint_as_float(w23 << 16), __uint_as_float(x23 << 16), acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xFFFF0000u), __uint_as_float(x23 & 0xFFFF0000u), acc2);
            }
        }
        acc += acc2;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += SHFL_DOWN32(acc, off);
    if (lane == 0) s_part[warp] = acc;
    __syncthreads();
    const int spr = in_features >> 11;                     // superblocks per row
    const int rows = (T >> 5) / spr;
    const i64 r = (i64)blockIdx.x * rows + tid;
    if (tid < rows && r * in_features < b_count * 64) {
        float y = 0.f;
        for (int j = 0; j < spr; ++j) y += s_part[tid * spr + j];
        // float -> BF16, round to nearest even (no NaN in these sums)
        const u32 f = __float_as_uint(y);
        out[r] = (unsigned short)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
    }
}
// Variant 4 (experiment, 2026-09-28): fused_matvec2_idx8_v4 with each thread's 64
// sign/mantissa bytes loaded into registers before the decode loop, so those reads overlap
// the decode instead of following it (the phase probe found the multiply, mostly these
// reads, the largest cost on an L40S). Same sums, same order, same bits.
extern "C" __global__ void fused_matvec4_idx8_v4(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, const u32* __restrict__ mlut,
    i64 b_first, i64 b_count, const unsigned short* __restrict__ xin, int in_features,
    unsigned short* __restrict__ out, int flip_sign)
{
    constexpr int MS = 3, stride = 68;
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u32* s_mlut = (u32*)(smem + ((lut_bytes + 15) & ~15));
    u8* s_exp = (u8*)s_mlut + 4096 * 4;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* s_part = (float*)(s_exp + T * stride);          // T * stride is a multiple of 4
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 lb = (i64)blockIdx.x * T + tid;              // block index within the matrix
    const i64 b = b_first + lb;
    const bool valid = lb < b_count;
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();                        // tables loaded
    float acc = 0.f;
    uint2 svp[8];                                      // sign/mantissa bytes, loaded before the decode
    if (valid) {
        const u8* smp = sign_mantissa + b * 64;
        #pragma unroll
        for (int q = 0; q < 8; ++q) svp[q] = *(const uint2*)(smp + 8 * q);
    }
    if (valid) {
        i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
        i64 wi = p >> 5;
        const int sh = (int)(p & 31);
        unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
        int nb = 64 - sh;
        wi += 2;
        u8* row = s_exp + tid * stride;
        for (int i = 0; i < 64; ) {
            if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
            const u32 m = s_mlut[(u32)(buf >> 52)];
            const int k = (int)(m >> (8 * MS + 4));
            if (k) {
                #pragma unroll
                for (int j = 0; j < MS; ++j) row[i + j] = (u8)(m >> (8 * j));
                const int l = (int)(m >> (8 * MS)) & 15;
                buf <<= l; nb -= l; i += k;
                continue;
            }
            const u32 w = (u32)(buf >> 32);
            int table = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            row[i] = v;
            const int l = s_lens[v];
            buf <<= l; nb -= l; ++i;
        }
        const i64 c0 = (lb * 64) % in_features;
        const unsigned short* x = xin + c0;
        const u32 flip = flip_sign ? 0x80808080u : 0u;
        float acc2 = 0.f;
        #pragma unroll
        for (int k = 0; k < 64; k += 8) {
            const uint4 xv = *(const uint4*)(x + k);
            const uint2 sv = svp[k >> 3];
            const uint2 ev = make_uint2(*(const u32*)(row + k), *(const u32*)(row + k + 4));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 sm4 = h ? sv.y : sv.x, e4 = h ? ev.y : ev.x;
                const u32 hi = ((sm4 & 0x80808080u) ^ flip) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const u32 lo = ((e4 << 7) & 0x80808080u) | (sm4 & 0x7F7F7F7Fu);
                const u32 w01 = __byte_perm(lo, hi, 0x5140), w23 = __byte_perm(lo, hi, 0x7362);
                const u32 x01 = h ? xv.z : xv.x, x23 = h ? xv.w : xv.y;
                acc  = fmaf(__uint_as_float(w01 << 16), __uint_as_float(x01 << 16), acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xFFFF0000u), __uint_as_float(x01 & 0xFFFF0000u), acc2);
                acc  = fmaf(__uint_as_float(w23 << 16), __uint_as_float(x23 << 16), acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xFFFF0000u), __uint_as_float(x23 & 0xFFFF0000u), acc2);
            }
        }
        acc += acc2;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += SHFL_DOWN32(acc, off);
    if (lane == 0) s_part[warp] = acc;
    __syncthreads();
    const int spr = in_features >> 11;                     // superblocks per row
    const int rows = (T >> 5) / spr;
    const i64 r = (i64)blockIdx.x * rows + tid;
    if (tid < rows && r * in_features < b_count * 64) {
        float y = 0.f;
        for (int j = 0; j < spr; ++j) y += s_part[tid * spr + j];
        // float -> BF16, round to nearest even (no NaN in these sums)
        const u32 f = __float_as_uint(y);
        out[r] = (unsigned short)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
    }
}
// (Built for AMD too since 2026-10-19, for a bit-identity check on an AMD GPU; there the L1 prefetch is left out and
// the launch bounds give only the block size, since HIP's second argument means something else.)
// Variant 5 (2026-10-18; written for Hopper, valid on any GPU with 512-thread blocks): fused_matvec4_idx8_v4's
// decode and multiply, copied unchanged (same sums, same order, same bits), in a persistent loop over tiles.
// What changes, from the Nsight Compute samples of variant 4 on an H200 (results/ncu_h200_run2):
//  - the tables (shared-memory copy of the LUTs) are loaded once per CUDA block, not once per tile;
//  - the next tile's `lengths` code and superblock base are loaded at the start of the current tile, and its
//    bitstream lines are prefetched into L1 before the multiply, so the dependent global loads that start a
//    tile in variant 4 (lengths -> prefix -> words, the largest stall in the samples) are no longer exposed;
//  - launch bounds (H5_MINB) allow 4 resident blocks per SM when the registers fit.
// Compile-time knobs (-D): H5_PREFETCH (0 or 1), H5_MINB (resident blocks per SM the compiler must allow),
// H5_PAIR (2026-10-19, 0 or 1): 1 = after a fast lookup, a second one without a refill check, and the refill through a
// word pointer (results/hopper_v5/ANALYSIS.md: the refill block ran in 93% of loop iterations of variant 4, because
// a warp runs it when any lane needs it). The decoded symbols, and so the outputs, are the same for every knob.
// n_tiles = ceil(out_features / rows); the host chooses the grid: n_tiles (one tile per CUDA block, as variant 4)
// or fewer blocks (persistent). The shared-memory array s_part is double-buffered by tile parity so one barrier
// per tile is enough.
#ifndef H5_PREFETCH
#define H5_PREFETCH 1
#endif
#ifndef H5_MINB
#define H5_MINB 3
#endif
#ifndef H5_PAIR
#define H5_PAIR 0
#endif
#if defined(__HIP__) || defined(__HIPCC_RTC__)
#define H5_BOUNDS __launch_bounds__(512)
#else
#define H5_BOUNDS __launch_bounds__(512, H5_MINB)
#endif
extern "C" __global__ void H5_BOUNDS fused_matvec5_idx8_v4(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, const u32* __restrict__ mlut,
    i64 b_first, i64 b_count, const unsigned short* __restrict__ xin, int in_features,
    unsigned short* __restrict__ out, int flip_sign, int n_tiles)
{
    constexpr int MS = 3, stride = 68;
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u32* s_mlut = (u32*)(smem + ((lut_bytes + 15) & ~15));
    u8* s_exp = (u8*)s_mlut + 4096 * 4;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* s_part_base = (float*)(s_exp + T * stride);     // T * stride is a multiple of 4; two buffers of T/32 floats
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;
    const int spr = in_features >> 11;                     // superblocks per row
    const int rows = (T >> 5) / spr;

    int tile = blockIdx.x;
    // front end of this CUDA block's first tile (overlaps the table load, as in variant 4)
    i64 lb = (i64)tile * T + tid;                          // block index within the matrix
    bool valid = tile < n_tiles && lb < b_count;
    u32 code = 0, sbv = 0;
    if (valid) { code = lengths[b_first + lb]; sbv = superblocks[(b_first + lb) >> 5]; }
    __syncthreads();                        // tables loaded
    for (int it = 0; tile < n_tiles; tile += gridDim.x, ++it) {
        const i64 b = b_first + lb;
        // the next tile's front end: loads only, consumed at the end of this tile
        const int tile2 = tile + gridDim.x;
        const i64 lb2 = (i64)tile2 * T + tid;
        const bool valid2 = tile2 < n_tiles && lb2 < b_count;
        u32 code2 = 0, sbv2 = 0;
        if (valid2) { code2 = lengths[b_first + lb2]; sbv2 = superblocks[(b_first + lb2) >> 5]; }
        float* s_part = s_part_base + (it & 1) * (T >> 5);
        int len = 0;
        if (valid) {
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
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = SHFL_UP32(sum, off);
            if (lane >= off) sum += v;
        }
        float acc = 0.f;
        uint2 svp[8];                                      // sign/mantissa bytes, loaded before the decode
        if (valid) {
            const u8* smp = sign_mantissa + b * 64;
            #pragma unroll
            for (int q = 0; q < 8; ++q) svp[q] = *(const uint2*)(smp + 8 * q);
        }
        if (valid) {
        i64 p = (i64)sbv + (i64)(sum - len);
        i64 wi = p >> 5;
        const int sh = (int)(p & 31);
        unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
        int nb = 64 - sh;
        wi += 2;
        u8* row = s_exp + tid * stride;
#if H5_PAIR
        const u32* wp = words + wi;                    // next word to load: a pointer increment per refill
#endif
        for (int i = 0; i < 64; ) {
#if H5_PAIR
            if (nb < 32) { buf |= (unsigned long long)(*wp++) << (32 - nb); nb += 32; }
#else
            if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
#endif
            const u32 m = s_mlut[(u32)(buf >> 52)];
            const int k = (int)(m >> (8 * MS + 4));
            if (k) {
                #pragma unroll
                for (int j = 0; j < MS; ++j) row[i + j] = (u8)(m >> (8 * j));
                const int l = (int)(m >> (8 * MS)) & 15;
                buf <<= l; nb -= l; i += k;
#if H5_PAIR
                // second lookup without a refill check: nb >= 32 - 12 = 20 here and a fast lookup reads 12 bits;
                // a slow (k == 0) entry is left for the next iteration, which refills first
                if (i < 64) {
                    const u32 m2 = s_mlut[(u32)(buf >> 52)];
                    const int k2 = (int)(m2 >> (8 * MS + 4));
                    if (k2) {
                        #pragma unroll
                        for (int j = 0; j < MS; ++j) row[i + j] = (u8)(m2 >> (8 * j));
                        const int l2 = (int)(m2 >> (8 * MS)) & 15;
                        buf <<= l2; nb -= l2; i += k2;
                    }
                }
#endif
                continue;
            }
            const u32 w = (u32)(buf >> 32);
            int table = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            row[i] = v;
            const int l = s_lens[v];
            buf <<= l; nb -= l; ++i;
        }
#if H5_PREFETCH && !(defined(__HIP__) || defined(__HIPCC_RTC__))
        if (valid2 && lane < 6)                 // the next tile's bitstream for this warp's superblock: ~5.4 lines of 128 bytes
            asm volatile("prefetch.L1 [%0];" :: "l"(words + (i64)(sbv2 >> 5) + 32 * lane));
#endif
        const i64 c0 = (lb * 64) % in_features;
        const unsigned short* x = xin + c0;
        const u32 flip = flip_sign ? 0x80808080u : 0u;
        float acc2 = 0.f;
        #pragma unroll
        for (int k = 0; k < 64; k += 8) {
            const uint4 xv = *(const uint4*)(x + k);
            const uint2 sv = svp[k >> 3];
            const uint2 ev = make_uint2(*(const u32*)(row + k), *(const u32*)(row + k + 4));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 sm4 = h ? sv.y : sv.x, e4 = h ? ev.y : ev.x;
                const u32 hi = ((sm4 & 0x80808080u) ^ flip) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const u32 lo = ((e4 << 7) & 0x80808080u) | (sm4 & 0x7F7F7F7Fu);
                const u32 w01 = __byte_perm(lo, hi, 0x5140), w23 = __byte_perm(lo, hi, 0x7362);
                const u32 x01 = h ? xv.z : xv.x, x23 = h ? xv.w : xv.y;
                acc  = fmaf(__uint_as_float(w01 << 16), __uint_as_float(x01 << 16), acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xFFFF0000u), __uint_as_float(x01 & 0xFFFF0000u), acc2);
                acc  = fmaf(__uint_as_float(w23 << 16), __uint_as_float(x23 << 16), acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xFFFF0000u), __uint_as_float(x23 & 0xFFFF0000u), acc2);
            }
        }
        acc += acc2;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += SHFL_DOWN32(acc, off);
        if (lane == 0) s_part[warp] = acc;
        __syncthreads();
        const i64 r = (i64)tile * rows + tid;
        if (tid < rows && r * in_features < b_count * 64) {
            float y = 0.f;
            for (int j = 0; j < spr; ++j) y += s_part[tid * spr + j];
            // float -> BF16, round to nearest even (no NaN in these sums)
            const u32 f = __float_as_uint(y);
            out[r] = (unsigned short)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
        }
        valid = valid2; lb = lb2; code = code2; sbv = sbv2;
    }
}
// Probe (timing only, not used by the runtime): fused_matvec2_idx8_v4 with phases that can
// be switched off, and clock64() stamps taken by thread 0 of each CUDA block at the phase
// boundaries (stamps[6 * block + k]: 0 start, 1 tables loaded, 2 index and prefix done,
// 3 decode done, 4 multiply done, 5 rows written). Two barriers are added (after the
// tables, after the decode) so the stamps bound the whole block's phase.
// mode 0: all phases; 1: load the tables and stop; 2: no decode (the exponent row is
// filled with a constant; the bitstream is not read); 3: no multiply (no x or sign reads).
extern "C" __global__ void fused_matvec2_probe_idx8_v4(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, const u32* __restrict__ mlut,
    i64 b_first, i64 b_count, const unsigned short* __restrict__ xin, int in_features,
    unsigned short* __restrict__ out, int mode, long long* __restrict__ stamps)
{
    constexpr int MS = 3, stride = 68;
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u32* s_mlut = (u32*)(smem + ((lut_bytes + 15) & ~15));
    u8* s_exp = (u8*)s_mlut + 4096 * 4;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* s_part = (float*)(s_exp + T * stride);
    long long* st = stamps + 6 * (i64)blockIdx.x;
    if (tid == 0) st[0] = clock64();
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;
    __syncthreads();
    if (tid == 0) st[1] = clock64();
    if (mode == 1) return;

    const i64 lb = (i64)blockIdx.x * T + tid;
    const i64 b = b_first + lb;
    const bool valid = lb < b_count;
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();
    if (tid == 0) st[2] = clock64();
    float acc = 0.f;
    u8* row = s_exp + tid * stride;
    if (valid) {
        if (mode == 2) {
            for (int i = 0; i < 64; ++i) row[i] = 127;
        } else {
            i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
            i64 wi = p >> 5;
            const int sh = (int)(p & 31);
            unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
            int nb = 64 - sh;
            wi += 2;
            for (int i = 0; i < 64; ) {
                if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
                const u32 m = s_mlut[(u32)(buf >> 52)];
                const int k = (int)(m >> (8 * MS + 4));
                if (k) {
                    #pragma unroll
                    for (int j = 0; j < MS; ++j) row[i + j] = (u8)(m >> (8 * j));
                    const int l = (int)(m >> (8 * MS)) & 15;
                    buf <<= l; nb -= l; i += k;
                    continue;
                }
                const u32 w = (u32)(buf >> 32);
                int table = 0, shift = 24;
                u8 v = s_lut[(w >> 24) & 0xFF];
                while (v >= 240 && shift > 0) {
                    table = 256 - v;
                    shift -= 8;
                    v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
                }
                row[i] = v;
                const int l = s_lens[v];
                buf <<= l; nb -= l; ++i;
            }
        }
    }
    __syncthreads();
    if (tid == 0) st[3] = clock64();
    if (valid && mode != 3) {
        const i64 c0 = (lb * 64) % in_features;
        const unsigned short* x = xin + c0;
        const u8* smb = sign_mantissa + b * 64;
        float acc2 = 0.f;
        #pragma unroll 2
        for (int k = 0; k < 64; k += 8) {
            const uint4 xv = *(const uint4*)(x + k);
            const uint2 sv = *(const uint2*)(smb + k);
            const uint2 ev = make_uint2(*(const u32*)(row + k), *(const u32*)(row + k + 4));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 sm4 = h ? sv.y : sv.x, e4 = h ? ev.y : ev.x;
                const u32 hi = (sm4 & 0x80808080u) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const u32 lo = ((e4 << 7) & 0x80808080u) | (sm4 & 0x7F7F7F7Fu);
                const u32 w01 = __byte_perm(lo, hi, 0x5140), w23 = __byte_perm(lo, hi, 0x7362);
                const u32 x01 = h ? xv.z : xv.x, x23 = h ? xv.w : xv.y;
                acc  = fmaf(__uint_as_float(w01 << 16), __uint_as_float(x01 << 16), acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xFFFF0000u), __uint_as_float(x01 & 0xFFFF0000u), acc2);
                acc  = fmaf(__uint_as_float(w23 << 16), __uint_as_float(x23 << 16), acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xFFFF0000u), __uint_as_float(x23 & 0xFFFF0000u), acc2);
            }
        }
        acc += acc2;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += SHFL_DOWN32(acc, off);
    if (lane == 0) s_part[warp] = acc;
    __syncthreads();
    if (tid == 0) st[4] = clock64();
    const int spr = in_features >> 11;
    const int rows = (T >> 5) / spr;
    const i64 r = (i64)blockIdx.x * rows + tid;
    if (tid < rows && r * in_features < b_count * 64) {
        float y = 0.f;
        for (int j = 0; j < spr; ++j) y += s_part[tid * spr + j];
        const u32 f = __float_as_uint(y);
        out[r] = (unsigned short)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
    }
    if (tid == 0) st[5] = clock64();
}
// v3 of the fused kernel: as v2, but decodes and multiplies in chunks of 8 weights,
// so a thread stages 20 bytes instead of 68 (more CUDA blocks per SM).
extern "C" __global__ void fused_matvec3_idx8_v4(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, const u32* __restrict__ mlut,
    i64 b_first, i64 b_count, const unsigned short* __restrict__ xin, int in_features,
    unsigned short* __restrict__ out, int flip_sign)
{
    constexpr int MS = 3, stride = 20;      // 20-byte rows: 8 symbols + up to 2 carried + room
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u32* s_mlut = (u32*)(smem + ((lut_bytes + 15) & ~15));
    u8* s_exp = (u8*)s_mlut + 4096 * 4;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* s_part = (float*)(s_exp + T * stride);          // T * stride is a multiple of 4
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 lb = (i64)blockIdx.x * T + tid;              // block index within the matrix
    const i64 b = b_first + lb;
    const bool valid = lb < b_count;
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();                        // tables loaded
    float acc = 0.f;
    if (valid) {
        i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
        i64 wi = p >> 5;
        const int sh = (int)(p & 31);
        unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
        int nb = 64 - sh;
        wi += 2;
        u8* row = s_exp + tid * stride;
        const i64 c0 = (lb * 64) % in_features;
        const unsigned short* x = xin + c0;
        const u8* smb = sign_mantissa + b * 64;
        const u32 flip = flip_sign ? 0x80808080u : 0u;
        float acc2 = 0.f;
        int have = 0;                       // decoded symbols waiting in row[0..have)
        for (int k = 0; k < 64; k += 8) {
            while (have < 8) {              // decode until a chunk of 8 is ready (at most 10)
                if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
                const u32 m = s_mlut[(u32)(buf >> 52)];
                const int kk = (int)(m >> (8 * MS + 4));
                if (kk) {
                    #pragma unroll
                    for (int j = 0; j < MS; ++j) row[have + j] = (u8)(m >> (8 * j));
                    const int l = (int)(m >> (8 * MS)) & 15;
                    buf <<= l; nb -= l; have += kk;
                    continue;
                }
                const u32 w = (u32)(buf >> 32);
                int table = 0, shift = 24;
                u8 v = s_lut[(w >> 24) & 0xFF];
                while (v >= 240 && shift > 0) {
                    table = 256 - v;
                    shift -= 8;
                    v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
                }
                row[have++] = v;
                const int l = s_lens[v];
                buf <<= l; nb -= l;
            }
            const uint4 xv = *(const uint4*)(x + k);
            const uint2 sv = *(const uint2*)(smb + k);
            const uint2 ev = make_uint2(*(const u32*)(row), *(const u32*)(row + 4));
            *(u32*)row = *(const u32*)(row + 8);   // carry symbols 8..have-1 (at most 2) to the front
            have -= 8;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 sm4 = h ? sv.y : sv.x, e4 = h ? ev.y : ev.x;
                const u32 hi = ((sm4 & 0x80808080u) ^ flip) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const u32 lo = ((e4 << 7) & 0x80808080u) | (sm4 & 0x7F7F7F7Fu);
                const u32 w01 = __byte_perm(lo, hi, 0x5140), w23 = __byte_perm(lo, hi, 0x7362);
                const u32 x01 = h ? xv.z : xv.x, x23 = h ? xv.w : xv.y;
                acc  = fmaf(__uint_as_float(w01 << 16), __uint_as_float(x01 << 16), acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xFFFF0000u), __uint_as_float(x01 & 0xFFFF0000u), acc2);
                acc  = fmaf(__uint_as_float(w23 << 16), __uint_as_float(x23 << 16), acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xFFFF0000u), __uint_as_float(x23 & 0xFFFF0000u), acc2);
            }
        }
        acc += acc2;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += SHFL_DOWN32(acc, off);
    if (lane == 0) s_part[warp] = acc;
    __syncthreads();
    const int spr = in_features >> 11;                     // superblocks per row
    const int rows = (T >> 5) / spr;
    const i64 r = (i64)blockIdx.x * rows + tid;
    if (tid < rows && r * in_features < b_count * 64) {
        float y = 0.f;
        for (int j = 0; j < spr; ++j) y += s_part[tid * spr + j];
        // float -> BF16, round to nearest even (no NaN in these sums)
        const u32 f = __float_as_uint(y);
        out[r] = (unsigned short)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
    }
}
// Fused decode + matvec for mixture-of-experts steps (one token): blockIdx.y picks
// unit sel[y] from `table` (Idx8Multi's rows: v4 units, 3 symbols), and computes
// out + y * out_stride = W x_y for the matrix at blocks [b_first, b_first + b_count)
// of that unit, x_y = x + y * x_stride. Rows may be any multiple of 64 weights: each
// thread keeps its own block's sum, and a row's blocks (bpr = in_features / 64 of
// them, whole inside a CUDA block: blockDim.x a multiple of bpr and of 32) are added
// in a fixed order. BF16 out, the same on every run.
extern "C" __global__ void fused_moe_idx8_v4(
    const i64* __restrict__ table, const i64* __restrict__ sel,
    i64 b_first, i64 b_count, int in_features,
    const unsigned short* __restrict__ x0, i64 x_stride,
    unsigned short* __restrict__ out0, i64 out_stride, int passes)
{
    constexpr int MS = 3, stride = 68;
    const i64* r = table + sel[blockIdx.y] * 15;
    const u8*  luts = (const u8*)r[0];
    const u32* words = (const u32*)r[1];
    const u8*  sign_mantissa = (const u8*)r[2];
    const u8*  lengths = (const u8*)r[3];
    const u32* superblocks = (const u32*)r[4];
    const u32* esc_blocks = (const u32*)r[5];
    const u32* esc_lens = (const u32*)r[6];
    const int n_luts = (int)r[7], n_esc = (int)r[8], minlen = (int)r[9];
    const u32* mlut = (const u32*)r[13];
    const unsigned short* xin = x0 + blockIdx.y * x_stride;
    unsigned short* out = out0 + blockIdx.y * out_stride;

    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u32* s_mlut = (u32*)(smem + ((lut_bytes + 15) & ~15));
    u8* s_exp = (u8*)s_mlut + 4096 * 4;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    float* s_part = (float*)(s_exp + T * stride);          // T * passes partial sums
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    for (int k = tid; k < 4096; k += T) s_mlut[k] = mlut[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    // Rows longer than one CUDA block can hold (T * passes blocks of 64 weights, whole rows):
    // the block's threads cover them in `passes` rounds of T; each round is whole warps.
    for (int pass = 0; pass < passes; ++pass) {
    const i64 lb = ((i64)blockIdx.x * passes + pass) * T + tid;
    const i64 b = b_first + lb;
    const bool valid = lb < b_count;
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();
    float acc = 0.f;
    if (valid) {
        i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
        i64 wi = p >> 5;
        const int sh = (int)(p & 31);
        unsigned long long buf = (((unsigned long long)words[wi] << 32) | words[wi + 1]) << sh;
        int nb = 64 - sh;
        wi += 2;
        u8* row = s_exp + tid * stride;
        for (int i = 0; i < 64; ) {
            if (nb < 32) { buf |= (unsigned long long)words[wi++] << (32 - nb); nb += 32; }
            const u32 m = s_mlut[(u32)(buf >> 52)];
            const int kk = (int)(m >> (8 * MS + 4));
            if (kk) {
                #pragma unroll
                for (int j = 0; j < MS; ++j) row[i + j] = (u8)(m >> (8 * j));
                const int l = (int)(m >> (8 * MS)) & 15;
                buf <<= l; nb -= l; i += kk;
                continue;
            }
            const u32 w = (u32)(buf >> 32);
            int table_i = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table_i = 256 - v;
                shift -= 8;
                v = s_lut[table_i * 256 + ((w >> shift) & 0xFF)];
            }
            row[i] = v;
            const int l = s_lens[v];
            buf <<= l; nb -= l; ++i;
        }
        const i64 c0 = (lb * 64) % in_features;
        const unsigned short* x = xin + c0;
        const u8* smb = sign_mantissa + b * 64;
        float acc2 = 0.f;
        #pragma unroll 2
        for (int k = 0; k < 64; k += 8) {
            const uint4 xv = *(const uint4*)(x + k);
            const uint2 sv = *(const uint2*)(smb + k);
            const uint2 ev = make_uint2(*(const u32*)(row + k), *(const u32*)(row + k + 4));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 sm4 = h ? sv.y : sv.x, e4 = h ? ev.y : ev.x;
                const u32 hi = (sm4 & 0x80808080u) | ((e4 >> 1) & 0x7F7F7F7Fu);
                const u32 lo = ((e4 << 7) & 0x80808080u) | (sm4 & 0x7F7F7F7Fu);
                const u32 w01 = __byte_perm(lo, hi, 0x5140), w23 = __byte_perm(lo, hi, 0x7362);
                const u32 x01 = h ? xv.z : xv.x, x23 = h ? xv.w : xv.y;
                acc  = fmaf(__uint_as_float(w01 << 16), __uint_as_float(x01 << 16), acc);
                acc2 = fmaf(__uint_as_float(w01 & 0xFFFF0000u), __uint_as_float(x01 & 0xFFFF0000u), acc2);
                acc  = fmaf(__uint_as_float(w23 << 16), __uint_as_float(x23 << 16), acc);
                acc2 = fmaf(__uint_as_float(w23 & 0xFFFF0000u), __uint_as_float(x23 & 0xFFFF0000u), acc2);
            }
        }
        acc += acc2;
    }
    s_part[pass * T + tid] = acc;
    }
    __syncthreads();
    const int bpr = in_features >> 6;                      // blocks per row
    const int rows = T * passes / bpr;
    const i64 rr = (i64)blockIdx.x * rows + tid;
    if (tid < rows && rr * bpr < b_count) {
        float y = 0.f;
        for (int j = 0; j < bpr; ++j) y += s_part[tid * bpr + j];
        const u32 f = __float_as_uint(y);
        out[rr] = (unsigned short)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
    }
}
// m4: idx8 + 4-bit mantissa. Decode as v2; the write-out reads a sign bitmap
// (bit 7-(g&7) of signs[g>>3]) and 4-bit nibbles (high half of nibbles[g>>1]
// for even g) instead of one sign/mantissa byte per weight.
extern "C" __global__ void decode_idx8_m4(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ signs,
    const u8*  __restrict__ nibbles,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block, int n_blocks, i64 n_elements,
    u16* __restrict__ out)
{
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u8* s_exp = smem + ((lut_bytes + 15) & ~15);
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];

    const int b = blockIdx.x * T + tid;
    int len = 0;
    if (b < n_blocks) {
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
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v = SHFL_UP32(sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();

    const u8* s_lens = s_lut + lut_bytes - 256;
    const int stride = block + 1;
    if (b < n_blocks) {
        i64 p = (i64)superblocks[b >> 5] + (i64)(sum - len);
        const i64 start = (i64)b * block;
        const int cnt = (int)min((i64)block, n_elements - start);
        for (int i = 0; i < cnt; ++i) {
            const u32 w = peek32(words, p);
            int table = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            s_exp[tid * stride + i] = v;
            p += s_lens[v];
        }
    }
    __syncthreads();

    const i64 base = (i64)blockIdx.x * T * block;
    const int total = T * block;
    for (int k = tid; k < total; k += T) {
        const i64 g = base + k;
        if (g < n_elements) {
            const u32 sgn = (signs[g >> 3] >> (7 - (int)(g & 7))) & 1u;
            const u8 nb = nibbles[g >> 1];
            const u32 q = (g & 1) ? (nb & 0x0F) : (nb >> 4);
            const u8 e = s_exp[(k / block) * stride + (k % block)];
            out[g] = (u16)((sgn << 15) | ((u32)e << 7) | (q << 3));
        }
    }
}
'''

_kernels = {}


def idx8_kernel(name="decode_idx8"):
    if name not in _kernels:
        _kernels[name] = cp.RawKernel(IDX8_SRC, name, backend="nvrtc")
    return _kernels[name]


def idx8_kernel5(prefetch=1, minb=3, pair=0, carveout=100):
    """fused_matvec5_idx8_v4 compiled with its knobs (-DH5_PREFETCH, -DH5_MINB, -DH5_PAIR); one module per combination.
    carveout: the preferred shared-memory split in percent (100: as in the hopper_v5 run), or None for the driver's
    default (results/hopper_v5/ANALYSIS.md: 100 left less L1 for the bitstream and bought no occupancy)."""
    key = ("fused_matvec5_idx8_v4", int(prefetch), int(minb), int(pair), carveout)
    if key not in _kernels:
        k = cp.RawKernel(IDX8_SRC, key[0], backend="nvrtc",
                         options=(f"-DH5_PREFETCH={int(prefetch)}", f"-DH5_MINB={int(minb)}", f"-DH5_PAIR={int(pair)}"))
        if carveout is not None:
            try:
                k.preferred_shared_memory_carveout = int(carveout)
            except Exception:                           # an older CuPy without the attribute: the driver's default split
                pass
        _kernels[key] = k
    return _kernels[key]


def _target(unit, out):
    """Where to decode: the caller's buffer (any CUDA array of >= n uint16, e.g. a
    torch tensor via DLPack), or the unit's own, allocated on first use only."""
    if out is not None:
        return out
    if unit._out is None:
        unit._out = cp.empty(unit.n, cp.uint16)
    return unit._out


_max_shared = {}


def _launch(fn, grid, block, args, shared, stream):
    if shared > 48 * 1024 and _max_shared.get(id(fn), 0) < shared:
        if cp.cuda.runtime.is_hip:                  # AMD: no opt-in; a fixed limit per work-group
            limit = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["sharedMemPerBlock"]
            if shared > limit:
                raise ValueError(f"{shared} bytes of shared memory, over this GPU's {limit}: use fewer threads")
        else:
            fn.max_dynamic_shared_size_bytes = shared   # opt in above the 48 KB default
        _max_shared[id(fn)] = shared
    if stream is None:
        fn(grid, block, args, shared_mem=shared)
    else:
        with stream:
            fn(grid, block, args, shared_mem=shared)


class Idx8Unit:
    """An idx8 unit resident on the GPU, ready to decode.

    version 1: output staged as BF16, sign/mantissa read per thread (strided).
    version 2: exponents staged as bytes; sign/mantissa read and combined in the
    coalesced write-out, the way the official DF11 kernel does it.
    version 3: as 2, decoding from a register bit buffer with units.fast_lut.
    version 4: as 3, with units.multi_lut in place of fast_lut: up to `syms` (3 or 4)
    symbols per lookup."""

    def __init__(self, t, ix, words, version=1, threads=256, tiles=1, syms=3, v4x=""):
        self.version, self.THREADS, self.tiles = version, threads, tiles
        self.syms = syms if version == 4 else 0
        assert v4x in ("", "g", "d", "gd", "h", "gh") and (not v4x or version == 4), \
            "v4x is '', g, d, gd, h or gh, for version 4"
        self.v4x = v4x
        self.n_luts = t["luts"].size // 256
        self.luts = cp.asarray(t["luts"])
        self.words = cp.asarray(words)
        self.sm = cp.asarray(t["sign_mantissa"])
        self.lengths = cp.asarray(ix["lengths"])
        self.superblocks = cp.asarray(ix["superblocks"])
        esc = ix["esc_blocks"].size
        self.esc_blocks = cp.asarray(ix["esc_blocks"] if esc else np.zeros(1, np.uint32))
        self.esc_lens = cp.asarray(ix["esc_lengths"] if esc else np.zeros(1, np.uint32))
        self.n_esc = esc
        self.minlen, self.block = ix["minlen"], ix["block"]
        self.n_blocks = ix["lengths"].size
        self.n = t["sign_mantissa"].size
        self._out = None
        assert version == 1 or self.block == 64, "kernels v2/v3 are built for 64-weight blocks"
        self.grid = (math.ceil(self.n_blocks / (self.THREADS * (tiles if version >= 2 else 1))),)
        stage = (self.block + 2) * 2 if version == 1 else self.block + (syms - 1 if version == 4 else 1)
        self.shared = ((self.n_luts * 256 + 15) & ~15) + self.THREADS * stage
        self.flut = self.mlut = None
        if version == 3:
            from units import fast_lut
            self.flut = cp.asarray(fast_lut(t["luts"]))
            self.shared += 4096 * 2
        if version == 4:
            from units import multi_lut
            assert syms in (3, 4)
            self.mlut = cp.asarray(multi_lut(t["luts"], syms))
            self.shared += self.mlut.nbytes
        self.shared_rows = self.shared              # decode_idx8_rows always stages and keeps mlut in shared memory
        if "g" in v4x:
            self.shared -= self.mlut.nbytes
        if "d" in v4x:
            self.shared -= self.THREADS * stage
        if "h" in v4x:                              # half stage: 32 + syms bytes per thread
            self.shared -= self.THREADS * (stage - (32 + syms))
        self.name = {1: "decode_idx8", 2: "decode_idx8_v2", 3: "decode_idx8_v3",
                     4: f"decode_idx8_v4s{syms}" + (f"_{v4x}" if v4x else "")}[version]

    def decode_only(self, out):
        """Measurement only: decode without writing BF16; out[b] gets block b's sum
        of exponent symbols mod 2^16 (v3, or v4 with 3 symbols)."""
        assert self.version == 3 or (self.version == 4 and self.syms == 3)
        name, self.name = self.name, ("decode_idx8_v3_nowrite" if self.version == 3
                                      else "decode_idx8_v4s3_nowrite")
        try:
            return self.decode(out=out)
        finally:
            self.name = name

    def decode_rows(self, ids, n_ids, row_len, out, stream=None):
        """Decode rows ids[0..n_ids) (device int64 address) of a [rows, row_len]
        unit into out (device address), row after row."""
        rb = row_len // self.block
        assert rb * self.block == row_len and rb % 32 == 0 and self.version >= 2
        _launch(idx8_kernel("decode_idx8_rows"), (math.ceil(rb / self.THREADS), n_ids), (self.THREADS,),
                (self.luts, np.int32(self.n_luts), self.words, self.sm, self.lengths,
                 self.superblocks, self.esc_blocks, self.esc_lens, np.int32(self.n_esc),
                 np.int32(self.minlen), np.int32(self.block), np.uint64(ids), np.int32(rb),
                 np.uint64(out), self._flut_arg(), self._mlut_arg(), np.int32(self.syms)),
                self.shared_rows, stream)

    def _flut_arg(self):
        return self.flut if self.flut is not None else np.uint64(0)

    def _mlut_arg(self):
        return self.mlut if self.mlut is not None else np.uint64(0)

    def decode(self, out=None, stream=None):
        o = _target(self, out)
        args = (self.luts, np.int32(self.n_luts), self.words, self.sm, self.lengths,
                self.superblocks, self.esc_blocks, self.esc_lens, np.int32(self.n_esc),
                np.int32(self.minlen), np.int32(self.block), np.int32(self.n_blocks),
                np.int64(self.n), o)
        if self.version >= 3:
            args += (self._flut_arg(),)
        if self.version == 4:
            args += (self.mlut,)
        if self.version >= 2:
            args += (np.int32(self.tiles),)
        _launch(idx8_kernel(self.name), self.grid, (self.THREADS,), args, self.shared, stream)
        return o


class Idx8Multi:
    """Decode several idx8 units of equal size in one launch (decode_idx8_multi),
    the units picked by a device array of indices."""
    THREADS = 256

    def __init__(self, units, tiles=1):
        self.tiles = tiles
        assert len({u.n_blocks for u in units}) == 1 and len({u.block for u in units}) == 1
        assert len({u.version for u in units}) == 1 and len({u.syms for u in units}) == 1
        rows = [[u.luts.data.ptr, u.words.data.ptr, u.sm.data.ptr, u.lengths.data.ptr,
                 u.superblocks.data.ptr, u.esc_blocks.data.ptr, u.esc_lens.data.ptr,
                 u.n_luts, u.n_esc, u.minlen, u.n_blocks, u.n,
                 u.flut.data.ptr if u.flut is not None else 0,
                 u.mlut.data.ptr if u.mlut is not None else 0, u.syms] for u in units]
        self.units = units                      # keeps the pointed-to arrays alive
        self.table = cp.asarray(np.array(rows, dtype=np.int64))
        self.block, self.n, self.n_blocks = units[0].block, units[0].n, units[0].n_blocks
        self.shared = max(u.shared for u in units)
        self.THREADS = units[0].THREADS
        assert all(u.THREADS == self.THREADS for u in units)

    def decode(self, sel_ptr, n_sel, out_a, stride_a, split, out_b, stride_b, stream=None):
        """sel_ptr: device address of n_sel int64 unit indices; outputs as addresses.
        The write-out works four weights at a time, so split and both strides must be
        multiples of 4."""
        assert split % 4 == 0 and stride_a % 4 == 0 and stride_b % 4 == 0
        grid = (math.ceil(self.n_blocks / (self.THREADS * self.tiles)), n_sel)
        _launch(idx8_kernel("decode_idx8_multi"), grid, (self.THREADS,),
                (self.table, np.uint64(sel_ptr), np.int32(self.block), np.uint64(out_a),
                 np.int64(stride_a), np.int64(split), np.uint64(out_b), np.int64(stride_b),
                 np.int32(self.tiles)),
                self.shared, stream)


class FusedMatvec:
    """Prototype: y = W x for an idx8 unit decoded inside the matvec
    (fused_matvec_idx8_v4). shapes: the unit's matrices [(out, in)] in order;
    every in must be a multiple of 2,048 and every matrix whole superblocks."""

    def __init__(self, unit, shapes, threads=256):
        assert unit.version == 4 and unit.syms == 3 and unit.n % (32 * 64) == 0
        self.u, self.T, self.shapes = unit, threads, shapes
        first, rows = 0, 0
        self.meta = []
        for o, i in shapes:
            assert i % 2048 == 0 and (o * i) % 2048 == 0
            self.meta.append([first, i, 0, rows])
            first += o * i // 2048
            rows += o
        assert first * 2048 == unit.n
        self.rows = rows
        self.shared = ((unit.n_luts * 256 + 15) & ~15) + 4096 * 4 + threads * 68

    def bind(self, xs):
        """xs: device addresses of each matrix's BF16 activations."""
        self.meta_dev = cp.asarray(np.array([[f, i, x, r] for (f, i, _, r), x in zip(self.meta, xs)], np.int64))

    def __call__(self, y, flip_sign=False):
        """y += W x into y, float32 [rows], zeroed by the caller. flip_sign (tests
        only) flips every weight's sign, a deliberately wrong decode."""
        meta, u = self.meta_dev, self.u
        _launch(idx8_kernel("fused_matvec_idx8_v4"), (math.ceil(u.n_blocks / self.T),), (self.T,),
                (u.luts, np.int32(u.n_luts), u.words, u.sm, u.lengths, u.superblocks, u.esc_blocks,
                 u.esc_lens, np.int32(u.n_esc), np.int32(u.minlen), np.int32(u.n_blocks), u.mlut,
                 meta, np.int32(len(self.meta)), y, np.int32(1 if flip_sign else 0)), self.shared, None)


class FusedMatvec2:
    """y = W x for one matrix of an idx8 unit (v4, 3 symbols), decoded inside the
    matvec (fused_matvec2_idx8_v4); BF16 out, the same on every run.
    first_block: the matrix's first idx8 block in the unit.
    variant 5 (2026-10-18): the variant 4 arithmetic in a persistent loop with prefetch (see the kernel's comment);
    persistent=False gives one tile per CUDA block; prefetch, minb and pair are its compile-time knobs, carveout the
    preferred shared-memory split (None: the driver's default); see idx8_kernel5."""

    def __init__(self, unit, first_block, out_features, in_features, variant=2, persistent=True, prefetch=1, minb=3,
                 pair=0, carveout=100):
        assert unit.version == 4 and unit.syms == 3 and variant in (2, 3, 4, 5)
        stage = 20 if variant == 3 else 68
        assert in_features % 2048 == 0 and first_block % 32 == 0
        self.u, self.b0 = unit, first_block
        self.out_f, self.in_f = out_features, in_features
        self.n_blocks = out_features * in_features // 64
        spr = in_features // 2048
        self.T = 32 * spr * max(1, 16 // spr)       # whole rows per CUDA block: 512 threads for 1, 2, 4, 8, 16
        assert self.T <= 1024, "rows too long for one CUDA block"   # superblocks per row, fewer otherwise
        if variant == 5 and self.T > 512:
            variant = 4                             # variant 5 is built for blocks of at most 512 threads
        rows = (self.T // 32) // spr
        self.variant, self.knobs = variant, (prefetch, minb, pair, carveout)
        self.name = f"fused_matvec{variant}_idx8_v4"
        self.n_tiles = math.ceil(out_features / rows)
        self.grid = (self.n_tiles,)
        part = (self.T // 32) * 4 * (2 if variant == 5 else 1)   # variant 5 double-buffers the row partial sums
        if variant == 5 and persistent:
            # getDeviceProperties, not Device().attributes: on HIP (cupy 14.2) the latter gave 1 for the MI300X's 304 CUs,
            # and the persistent grid ran on minb thread blocks (results/mi300x2, 2026-11-26).
            sms = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"]
            self.grid = (min(self.n_tiles, sms * minb),)
        self.shared = ((unit.n_luts * 256 + 15) & ~15) + 4096 * 4 + self.T * stage + part

    def __call__(self, x_ptr, out_ptr, stream=None, flip_sign=False):
        """x_ptr: device address of in_features BF16 activations; out_ptr: of
        out_features BF16 outputs. flip_sign (tests only): a deliberately wrong decode."""
        u = self.u
        args = (u.luts, np.int32(u.n_luts), u.words, u.sm, u.lengths, u.superblocks, u.esc_blocks,
                u.esc_lens, np.int32(u.n_esc), np.int32(u.minlen), u.mlut,
                np.int64(self.b0), np.int64(self.n_blocks), np.uint64(x_ptr), np.int32(self.in_f),
                np.uint64(out_ptr), np.int32(1 if flip_sign else 0))
        if self.variant == 5:
            _launch(idx8_kernel5(*self.knobs), self.grid, (self.T,), args + (np.int32(self.n_tiles),), self.shared, stream)
            return
        _launch(idx8_kernel(self.name), self.grid, (self.T,), args, self.shared, stream)


class FusedMoE:
    """out[y] = W_sel[y] x[y] for one matrix of each selected expert (fused_moe_idx8_v4),
    the experts picked on the GPU (e.g. the router's top-k), with no host round trip.
    multi: an Idx8Multi of the layer's expert units (v4, 3 symbols); the matrix is
    blocks [first_block, first_block + out * in / 64) of every unit. A CUDA block holds
    whole rows: lcm(in / 64, 32) blocks of 64 weights, in several passes of T threads
    when that is over 1,024 (Phi-4's down_proj: 1,120 in 5 passes of 224)."""

    def __init__(self, multi, first_block, out_features, in_features):
        assert all(u.version == 4 and u.syms == 3 for u in multi.units)
        assert in_features % 64 == 0 and first_block % 32 == 0
        self.m, self.b0 = multi, first_block
        self.out_f, self.in_f = out_features, in_features
        self.n_blocks = out_features * in_features // 64
        bpr = in_features // 64
        base = bpr * 32 // math.gcd(bpr, 32)            # lcm(bpr, 32): whole rows and warps
        if base <= 1024:
            self.T, self.passes = base * max(1, 512 // base), 1
        else:                                           # e.g. Phi-4 down_proj: 280 blocks per row, base 1,120
            warps = base // 32                          # rounds of T threads: T whole warps, T <= 1024
            self.passes = next(p for p in range(2, warps + 1) if warps % p == 0 and base // p <= 1024)
            self.T = base // self.passes
        group = self.T * self.passes                    # blocks of 64 weights per CUDA block
        self.grid_x = math.ceil(out_features / (group // bpr))
        n_luts = max(u.n_luts for u in multi.units)
        self.shared = ((n_luts * 256 + 15) & ~15) + 4096 * 4 + self.T * 68 + group * 4

    def __call__(self, sel_ptr, n_sel, x_ptr, x_stride, out_ptr, out_stride, stream=None):
        """Addresses: sel (n_sel int64 unit indices), x (BF16, x_stride elements between
        experts' inputs; 0 to share one), out (BF16, out_stride between outputs)."""
        _launch(idx8_kernel("fused_moe_idx8_v4"), (self.grid_x, n_sel), (self.T,),
                (self.m.table, np.uint64(sel_ptr), np.int64(self.b0), np.int64(self.n_blocks),
                 np.int32(self.in_f), np.uint64(x_ptr), np.int64(x_stride), np.uint64(out_ptr),
                 np.int64(out_stride), np.int32(self.passes)), self.shared, stream)


class FusedMatvecAny:
    """y = W x for one matrix of one idx8 unit whose in_features is a multiple of 64 (the
    width FusedMatvec2 needs is a multiple of 2048): fused_moe_idx8_v4 with that unit
    alone selected. Rows are summed in a fixed order, BF16 out, as FusedMatvec2.
    flip_sign (tests only): a deliberately wrong product (x read 8 elements late, which
    keeps the kernel's 16-byte loads of x aligned; x needs 8 readable elements past its end)."""

    def __init__(self, unit, first_block, out_features, in_features):
        self.multi = Idx8Multi([unit])
        self.fm = FusedMoE(self.multi, first_block, out_features, in_features)
        self.sel = cp.zeros(1, cp.int64)
        self.out_f, self.in_f, self.T = out_features, in_features, self.fm.T

    def __call__(self, x_ptr, out_ptr, stream=None, flip_sign=False):
        self.fm(self.sel.data.ptr, 1, int(x_ptr) + (16 if flip_sign else 0), 0, out_ptr, self.out_f, stream=stream)


class Idx8M4Unit(Idx8Unit):
    """idx8 + 4-bit mantissa: the exponent part of an idx8 unit, with the raw
    part replaced by a sign bitmap and 4-bit nibbles (m4.py)."""

    def __init__(self, t, ix, words, signs, nibbles, threads=256):
        super().__init__(t, ix, words, version=2, threads=threads)
        self.sm = None
        self.signs, self.nibbles = cp.asarray(signs), cp.asarray(nibbles)
        self.name = "decode_idx8_m4"

    def decode(self, out=None, stream=None):
        o = _target(self, out)
        _launch(idx8_kernel(self.name), self.grid, (self.THREADS,),
                (self.luts, np.int32(self.n_luts), self.words, self.signs,
                 self.nibbles, self.lengths, self.superblocks, self.esc_blocks,
                 self.esc_lens, np.int32(self.n_esc), np.int32(self.minlen),
                 np.int32(self.block), np.int32(self.n_blocks),
                 np.int64(self.n), o), self.shared, stream)
        return o


class Df11Unit:
    """A DF11 unit resident on the GPU, decoded by the official kernel with the
    official launch configuration (dfloat11 0.5.0, get_hook)."""
    THREADS, BYTES_PER_THREAD = 512, 8
    _decode = None

    def __init__(self, t):
        if cp.cuda.runtime.is_hip:
            raise RuntimeError("the official DF11 kernel is NVIDIA PTX (decode.ptx): no AMD build")
        if Df11Unit._decode is None:
            # Locate the file without importing the package: importing
            # dfloat11 pulls in torch and transformers, which are not needed.
            import importlib.util, os
            spec = importlib.util.find_spec("dfloat11")
            ptx = os.path.join(os.path.dirname(spec.origin), "decode.ptx")
            Df11Unit._decode = cp.RawModule(path=ptx).get_function("decode")
        op = t["output_positions"].view("<u4")
        self.n_luts = t["luts"].size // 256
        self.luts = cp.asarray(t["luts"])
        self.enc = cp.asarray(t["encoded_exponent"])
        self.sm = cp.asarray(t["sign_mantissa"])
        self.op = cp.asarray(t["output_positions"])
        self.gaps = cp.asarray(t["gaps"])
        self.n = t["sign_mantissa"].size
        self.n_bytes = t["encoded_exponent"].size
        self._out = None
        self.grid = (math.ceil(self.n_bytes / (self.THREADS * self.BYTES_PER_THREAD)),)
        self.shared = self.THREADS * 4 + 4 + int((op[1:].astype(np.int64) - op[:-1]).max()) * 2

    def decode(self, out=None, stream=None):
        o = _target(self, out)
        _launch(Df11Unit._decode, self.grid, (self.THREADS,),
                (self.luts, self.enc, self.sm, self.op, self.gaps, o,
                 np.uint32(self.n_luts), np.uint32(self.n_bytes), np.uint32(self.n)),
                self.shared, stream)
        return o


def time_kernel(fn, repeat=20, warmup=3):
    """(median, minimum) kernel time in milliseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    cp.cuda.Device().synchronize()
    times = []
    for _ in range(repeat):
        a, b = cp.cuda.Event(), cp.cuda.Event()
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(cp.cuda.get_elapsed_time(a, b))
    return float(np.median(times)), float(np.min(times))
