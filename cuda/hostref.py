"""BF16 helpers on the host (numpy), for the fused-kernel benches when torch cannot run
on the GPU (no ROCm torch build for gfx90c, for example): the float64 reference y = W x
is then computed on the CPU from the source weights. BF16 values are uint16 bit patterns.
"""
import numpy as np


def bf16_to_f64(bits):
    """uint16 BF16 bit patterns -> float64 (exact)."""
    return (np.asarray(bits, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f64_to_bf16(x):
    """float64 -> BF16 bit patterns, rounded to nearest, ties to even, in one rounding.

    float64 -> float32 rounds to odd (truncate toward zero, then set the last bit if
    anything was lost), so the second rounding, float32 -> BF16 to nearest even, gives
    the correctly rounded result: float32 keeps 16 bits more than BF16. Finite inputs
    within the float32 range only."""
    x = np.asarray(x, np.float64)
    f = x.astype(np.float32)
    f = np.where(np.abs(f.astype(np.float64)) > np.abs(x), np.nextafter(f, np.float32(0)), f)
    b = f.view(np.uint32) | (f.astype(np.float64) != x).astype(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def random_bf16(rng, n):
    """n standard normal values rounded to BF16, as bit patterns."""
    return f64_to_bf16(rng.standard_normal(n))
