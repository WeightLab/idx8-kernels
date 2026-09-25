"""GPU decoders for df11pack units: the idx8 kernel written here, and the official
DF11 kernel (`decode.ptx` from the `dfloat11` package) launched as its own hook
launches it. Both write BF16 weights to global memory."""
import math

import cupy as cp
import numpy as np

IDX8_SRC = r'''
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
        int v = __shfl_up_sync(0xffffffffu, sum, off);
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
extern "C" __global__ void decode_idx8_v2(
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
        int v = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= off) sum += v;
    }
    __syncthreads();

    const u8* s_lens = s_lut + lut_bytes - 256;
    const int stride = block + 1;           // bytes; odd stride spreads the banks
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
            const u8 sm = sign_mantissa[g];                // coalesced
            const u8 e = s_exp[(k / block) * stride + (k % block)];
            out[g] = (u16)(((u32)(sm & 0x80) << 8) | ((u32)e << 7) | (u32)(sm & 0x7F));
        }
    }
}
// v3: idx8 + 4-bit mantissa. Decode as v2; the write-out reads a sign bitmap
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
        int v = __shfl_up_sync(0xffffffffu, sum, off);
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


def _target(unit, out):
    """Where to decode: the caller's buffer (any CUDA array of >= n uint16, e.g. a
    torch tensor via DLPack), or the unit's own, allocated on first use only."""
    if out is not None:
        return out
    if unit._out is None:
        unit._out = cp.empty(unit.n, cp.uint16)
    return unit._out


def _launch(fn, grid, block, args, shared, stream):
    if stream is None:
        fn(grid, block, args, shared_mem=shared)
    else:
        with stream:
            fn(grid, block, args, shared_mem=shared)


class Idx8Unit:
    """An idx8 unit resident on the GPU, ready to decode.

    version 1: output staged as BF16, sign/mantissa read per thread (strided).
    version 2: exponents staged as bytes; sign/mantissa read and combined in the
    coalesced write-out, the way the official DF11 kernel does it."""

    def __init__(self, t, ix, words, version=1, threads=256):
        self.version, self.THREADS = version, threads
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
        self.grid = (math.ceil(self.n_blocks / self.THREADS),)
        stage = (self.block + 2) * 2 if version == 1 else (self.block + 1)
        self.shared = ((self.n_luts * 256 + 15) & ~15) + self.THREADS * stage
        self.name = "decode_idx8" if version == 1 else "decode_idx8_v2"

    def decode(self, out=None, stream=None):
        o = _target(self, out)
        _launch(idx8_kernel(self.name), self.grid, (self.THREADS,),
                (self.luts, np.int32(self.n_luts), self.words, self.sm, self.lengths,
                 self.superblocks, self.esc_blocks, self.esc_lens, np.int32(self.n_esc),
                 np.int32(self.minlen), np.int32(self.block), np.int32(self.n_blocks),
                 np.int64(self.n), o), self.shared, stream)
        return o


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
    """Median kernel time in milliseconds, measured with CUDA events."""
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
