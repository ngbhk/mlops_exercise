"""
Step C: MPI-parallelized version.

Each rank computes a slice of the rows of the result matrix, then we
gather the timing. This mirrors the real pattern in distributed training:
partition work across ranks, each rank does local compute, then a
collective operation combines results (here we use Allreduce just to
demonstrate the primitive — in a real row-split matmul you'd use Gather,
but Allreduce is what you'll use constantly for gradient averaging later
in the program, so this exercise deliberately gives you both patterns).

Run with:
    mpirun -n 1 python mpi_matmul.py
    mpirun -n 2 python mpi_matmul.py
    mpirun -n 4 python mpi_matmul.py
"""
import time
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

N = 1000

rng = np.random.default_rng(0)
# Every rank generates the same matrices deterministically (seed=0)
# so results are directly comparable across rank counts.
a_full = rng.random((N, N))
b = rng.random((N, N))

# Split rows of `a` across ranks
rows_per_rank = N // size
start_row = rank * rows_per_rank
end_row = N if rank == size - 1 else start_row + rows_per_rank
a_slice = a_full[start_row:end_row]

comm.Barrier()
start = time.perf_counter()

c_slice = a_slice @ b  # local, vectorized compute on this rank's rows

# Allreduce here just demonstrates the collective primitive: every rank
# contributes local timing info and gets back the max across ranks,
# so we report the true wall-clock time of the slowest rank.
local_elapsed = time.perf_counter() - start
max_elapsed = comm.allreduce(local_elapsed, op=MPI.MAX)

if rank == 0:
    flops = 2 * N**3
    gflops_per_sec = flops / max_elapsed / 1e9
    print(f"[ranks={size}] matmul time: {max_elapsed:.4f} s  "
          f"({gflops_per_sec:.2f} GFLOP/s)")
    # Append to a shared results file so the plotting script can read it
    with open("scaling_results.csv", "a") as f:
        f.write(f"{size},{max_elapsed}\n")
