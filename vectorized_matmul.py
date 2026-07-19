"""
Step B: Vectorized baseline.
Same matmul, but using NumPy's @ operator, which dispatches to a
BLAS library (optimized C/Fortran, often multi-threaded and SIMD-aware).
"""
import time
import numpy as np


if __name__ == "__main__":
    N = 1000  # can go much bigger than the serial version — this is fast
    rng = np.random.default_rng(0)
    a = rng.random((N, N))
    b = rng.random((N, N))

    start = time.perf_counter()
    c = a @ b
    elapsed = time.perf_counter() - start
    print(f"Vectorized (BLAS) matmul ({N}x{N}): {elapsed:.4f} s")

    # Rough FLOP count for an NxN @ NxN matmul: 2*N^3
    flops = 2 * N**3
    gflops_per_sec = flops / elapsed / 1e9
    print(f"Achieved: {gflops_per_sec:.2f} GFLOP/s")
