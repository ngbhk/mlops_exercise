"""
Step D: Plot the scaling study.

Reads scaling_results.csv (written by mpi_matmul.py across several
mpirun -n <k> runs) and plots measured speedup vs the ideal linear
speedup line, so you can see where Amdahl's law / communication
overhead makes it diverge.

Run this AFTER running:
    rm -f scaling_results.csv
    mpirun -n 1 python mpi_matmul.py
    mpirun -n 2 python mpi_matmul.py
    mpirun -n 4 python mpi_matmul.py
    python plot_scaling.py
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

times = {}
with open("scaling_results.csv") as f:
    for row in csv.reader(f):
        n, t = int(row[0]), float(row[1])
        times[n] = t

ranks = sorted(times.keys())
base_time = times[ranks[0]]  # time at n=1 rank is the baseline
measured_speedup = [base_time / times[n] for n in ranks]
ideal_speedup = [n for n in ranks]

plt.figure(figsize=(7, 5))
plt.plot(ranks, ideal_speedup, "--", label="Ideal (linear) speedup", color="gray")
plt.plot(ranks, measured_speedup, "o-", label="Measured speedup", color="C0")
plt.xlabel("Number of MPI ranks")
plt.ylabel("Speedup vs 1 rank")
plt.title("Scaling study: matmul speedup vs rank count")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("scaling_plot.png", dpi=150)
print("Saved scaling_plot.png")

for n, s in zip(ranks, measured_speedup):
    gap = n - s
    print(f"ranks={n}: measured speedup={s:.2f}x, ideal={n}x, gap={gap:.2f}")

print(
    "\nIf measured speedup falls increasingly short of ideal as ranks "
    "grow, that's Amdahl's law + communication/sync overhead in action -- "
    "the serial fraction (row-splitting setup, the Allreduce itself, "
    "process startup) caps how much you gain from more ranks."
)
