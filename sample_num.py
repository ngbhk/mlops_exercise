import numpy as np
a = np.random.rand(1000, 1000)
b = np.random.rand(1000, 1000)
c = a @ b # matrix multiply — runs in optimised C/BLAS
row_means = a.mean(axis=1)
mask = a > 0.5 # boolean indexing, no Python loop
a[mask] = 0.0
# Vectorise instead of looping. This 100x+ difference is the whole
# reason Module 1 cares about cache and SIMD.
slow = [x*x for x in range(10_000_000)] # avoid
fast = np.arange(10_000_000) ** 2 # prefer