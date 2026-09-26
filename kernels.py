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
// The v2 kernel's body, for thread block `bx`, over blocks b0 .. n_blocks-1 (b0 a
// multiple of 32, so warps stay aligned to superblocks). Element g goes to
// out_a[g - out0] below `split`, else to out_b[g - split].
__device__ __forceinline__ void idx8_v2_body(
    const u8*  __restrict__ luts, int n_luts,
    const u32* __restrict__ words,
    const u8*  __restrict__ sign_mantissa,
    const u8*  __restrict__ lengths,
    const u32* __restrict__ superblocks,
    const u32* __restrict__ esc_blocks,
    const u32* __restrict__ esc_lens, int n_esc,
    int minlen, int block, int n_blocks, i64 n_elements,
    u16* __restrict__ out_a, i64 split, u16* __restrict__ out_b, int bx,
    i64 b0, i64 out0)
{
    extern __shared__ u8 smem[];
    const int lut_bytes = n_luts * 256;
    u8* s_lut = smem;
    u8* s_exp = smem + ((lut_bytes + 15) & ~15);
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];

    const i64 b = b0 + (i64)bx * T + tid;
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

    const i64 base = (b0 + (i64)bx * T) * block;
    const int total = T * block;
    for (int k = tid; k < total; k += T) {
        const i64 g = base + k;
        if (g < n_elements) {
            const u8 sm = sign_mantissa[g];                // coalesced
            const u8 e = s_exp[(k / block) * stride + (k % block)];
            const u16 v = (u16)(((u32)(sm & 0x80) << 8) | ((u32)e << 7) | (u32)(sm & 0x7F));
            if (g < split) out_a[g - out0] = v; else out_b[g - split] = v;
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
    u16* __restrict__ out)
{
    idx8_v2_body(luts, n_luts, words, sign_mantissa, lengths, superblocks, esc_blocks,
                 esc_lens, n_esc, minlen, block, n_blocks, n_elements,
                 out, n_elements, out, blockIdx.x, 0, 0);
}

// Several units in one launch, chosen on the GPU: blockIdx.y picks sel[y], a row
// of `table` (MULTI_FIELDS: seven pointers, then n_luts, n_esc, minlen, n_blocks,
// n). Unit u writes its first `split` elements to out_a + u * stride_a and the
// rest to out_b + u * stride_b. `sel` can be a router's top-k output, so no host
// round trip is needed; a unit listed twice is written twice, with equal values.
extern "C" __global__ void decode_idx8_multi(
    const i64* __restrict__ table, const i64* __restrict__ sel, int block,
    u16* __restrict__ out_a, i64 stride_a, i64 split,
    u16* __restrict__ out_b, i64 stride_b)
{
    const i64 u = sel[blockIdx.y];
    const i64* r = table + u * 12;
    const int n_blocks = (int)r[10];
    if ((i64)blockIdx.x * blockDim.x >= n_blocks) return;   // uniform per block
    idx8_v2_body((const u8*)r[0], (int)r[7], (const u32*)r[1], (const u8*)r[2],
                 (const u8*)r[3], (const u32*)r[4], (const u32*)r[5], (const u32*)r[6],
                 (int)r[8], (int)r[9], block, n_blocks, r[11],
                 out_a + u * stride_a, split, out_b + u * stride_b, blockIdx.x, 0, 0);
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
    u16* __restrict__ out)
{
    const i64 b0 = ids[blockIdx.y] * row_blocks;
    const i64 row = (i64)row_blocks * block;
    idx8_v2_body(luts, n_luts, words, sign_mantissa, lengths, superblocks, esc_blocks,
                 esc_lens, n_esc, minlen, block, (int)(b0 + row_blocks), (b0 + row_blocks) * block,
                 out + blockIdx.y * row, (i64)1 << 62, out, blockIdx.x, b0, b0 * block);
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

    def decode_rows(self, ids, n_ids, row_len, out, stream=None):
        """Decode rows ids[0..n_ids) (device int64 address) of a [rows, row_len]
        unit into out (device address), row after row."""
        rb = row_len // self.block
        assert rb * self.block == row_len and rb % 32 == 0 and self.version == 2
        _launch(idx8_kernel("decode_idx8_rows"), (math.ceil(rb / self.THREADS), n_ids), (self.THREADS,),
                (self.luts, np.int32(self.n_luts), self.words, self.sm, self.lengths,
                 self.superblocks, self.esc_blocks, self.esc_lens, np.int32(self.n_esc),
                 np.int32(self.minlen), np.int32(self.block), np.uint64(ids), np.int32(rb),
                 np.uint64(out)), self.shared, stream)

    def decode(self, out=None, stream=None):
        o = _target(self, out)
        _launch(idx8_kernel(self.name), self.grid, (self.THREADS,),
                (self.luts, np.int32(self.n_luts), self.words, self.sm, self.lengths,
                 self.superblocks, self.esc_blocks, self.esc_lens, np.int32(self.n_esc),
                 np.int32(self.minlen), np.int32(self.block), np.int32(self.n_blocks),
                 np.int64(self.n), o), self.shared, stream)
        return o


class Idx8Multi:
    """Decode several idx8 units of equal size in one launch (decode_idx8_multi),
    the units picked by a device array of indices."""
    THREADS = 256

    def __init__(self, units):
        assert len({u.n_blocks for u in units}) == 1 and len({u.block for u in units}) == 1
        rows = [[u.luts.data.ptr, u.words.data.ptr, u.sm.data.ptr, u.lengths.data.ptr,
                 u.superblocks.data.ptr, u.esc_blocks.data.ptr, u.esc_lens.data.ptr,
                 u.n_luts, u.n_esc, u.minlen, u.n_blocks, u.n] for u in units]
        self.units = units                      # keeps the pointed-to arrays alive
        self.table = cp.asarray(np.array(rows, dtype=np.int64))
        self.block, self.n, self.n_blocks = units[0].block, units[0].n, units[0].n_blocks
        self.shared = ((max(u.n_luts for u in units) * 256 + 15) & ~15) + self.THREADS * (self.block + 1)

    def decode(self, sel_ptr, n_sel, out_a, stride_a, split, out_b, stride_b, stream=None):
        """sel_ptr: device address of n_sel int64 unit indices; outputs as addresses."""
        grid = (math.ceil(self.n_blocks / self.THREADS), n_sel)
        _launch(idx8_kernel("decode_idx8_multi"), grid, (self.THREADS,),
                (self.table, np.uint64(sel_ptr), np.int32(self.block), np.uint64(out_a),
                 np.int64(stride_a), np.int64(split), np.uint64(out_b), np.int64(stride_b)),
                self.shared, stream)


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
