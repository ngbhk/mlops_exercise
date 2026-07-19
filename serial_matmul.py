"""
Step A: Serial baseline.
Multiplies two large matrices the naive way (no numpy vectorization
inside the loop) so we have a true "slow" baseline to compare against.
"""
import time
import numpy as np


def serial_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n, k = a.shape
    k2, m = b.shape
    assert k == k2
    c = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            s = 0.0
            for x in range(k):
                s += a[i, x] * b[x, j]
            c[i, j] = s
    return c


if __name__ == "__main__":
    N = 100  # keep small — the triple-nested Python loop is O(N^3)
    rng = np.random.default_rng(0)
    a = rng.random((N, N))
    b = rng.random((N, N))

    start = time.perf_counter()
    c = serial_matmul(a, b)
    elapsed = time.perf_counter() - start
    print(f"Serial matmul ({N}x{N}): {elapsed:.4f} s")
