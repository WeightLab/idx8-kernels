"""The idx8 decoder in OpenCL: a port of ../idx8-decode's v1 CUDA kernel (kernels.py
`decode_idx8`, commit 780990c). One work-item per idx8 block of `block` weights; a block's
start in the bitstream is its superblock's base plus the lengths of the blocks before it
in the superblock (32 blocks). CUDA computes that sum with warp shuffles; here it is a
loop over a local-memory array, so the kernel does not depend on the device's subgroup
size. Symbols are decoded with DF11's hierarchical 8-bit LUTs; output is staged in local
memory and written coalesced, as in the CUDA kernel.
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

// Baseline: copy n BF16 values (read 2 bytes, write 2 bytes each).
__kernel void copy_u16(__global const ushort *src, __global ushort *dst, long n)
{
    long i = get_global_id(0);
    if (i < n) dst[i] = src[i];
}
"""


def device(platform_substring=None):
    """The first OpenCL device whose platform name contains `platform_substring`."""
    for p in cl.get_platforms():
        if platform_substring is None or platform_substring.lower() in p.name.lower():
            return p.get_devices()[0]
    raise RuntimeError(f"no OpenCL platform matching {platform_substring!r}: {[p.name for p in cl.get_platforms()]}")


class Decoder:
    def __init__(self, dev, threads=64, source=KERNEL_SRC):
        if threads % fmt.SUPERBLOCK:
            raise ValueError("threads must be a multiple of 32 (superblocks must not span work-groups)")
        self.dev, self.T = dev, threads
        self.ctx = cl.Context([dev])
        self.q = cl.CommandQueue(self.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.prg = cl.Program(self.ctx, source).build()
        self.k_decode = cl.Kernel(self.prg, "decode_idx8")
        self.k_copy = cl.Kernel(self.prg, "copy_u16")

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
        n_blocks = (n + ix["block"] - 1) // ix["block"]
        return {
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
            "n_blocks": n_blocks,
            "n": n,
            "out": cl.Buffer(self.ctx, mf.WRITE_ONLY, 2 * n),
        }

    def run(self, u):
        """Launch the decoder once; returns the OpenCL event."""
        T = self.T
        groups = (u["n_blocks"] + T - 1) // T
        k = self.k_decode
        k.set_args(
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
            np.int32(u["block"]),
            np.int32(u["n_blocks"]),
            np.int64(u["n"]),
            u["out"],
            cl.LocalMemory(u["n_luts"] * 256),
            cl.LocalMemory(4 * T),
            cl.LocalMemory(2 * T * (u["block"] + 2)),
        )
        return cl.enqueue_nd_range_kernel(self.q, k, (groups * T,), (T,))

    def decode(self, t, n):
        """Decode one unit; returns the BF16 bit patterns (u16, n)."""
        u = self.upload(t, n)
        self.run(u).wait()
        out = np.empty(n, np.uint16)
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
