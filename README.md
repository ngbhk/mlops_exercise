# Profile, Parallelize, Containerize — Scaling Study

Small exercise: take a matmul workload from serial → vectorized →
MPI-parallel, measure a scaling study, and containerize it. This is the
"deliverable shape" the IIT Bombay AI Engineering & MLOps pre-work guide
flags as the pattern for later modules.

## Setup

```bash
conda create -n mlops python=3.11
conda activate mlops
# On macOS: brew install open-mpi
# On Ubuntu: sudo apt install libopenmpi-dev openmpi-bin
pip install -r requirements.txt
```

## Run it

```bash
# 1. Serial baseline (deliberately tiny N — it's O(N^3) in pure Python)
python serial_matmul.py

# 2. Vectorized (BLAS) baseline
python vectorized_matmul.py

# 3. MPI scaling study
rm -f scaling_results.csv
mpirun -n 1 python mpi_matmul.py
mpirun -n 2 python mpi_matmul.py
mpirun -n 4 python mpi_matmul.py

# 4. Plot the scaling curve
python plot_scaling.py

# 5. Containerize
docker build -t my-mlops-exercise .
docker run --rm my-mlops-exercise
docker run --rm my-mlops-exercise mpirun -n 4 --allow-run-as-root python mpi_matmul.py
```

## What to look for

- **serial vs vectorized**: expect a large gap (10x-100x+ depending on
  matrix size) — this is the memory-bound / interpreter-overhead story
  from the pre-work's hardware section (A3).
- **MPI scaling curve**: plotted against the ideal linear-speedup line.
  Expect it to fall short as rank count grows — that gap is Amdahl's
  law plus communication/synchronization overhead (the `Allreduce`,
  process startup, row-splitting).
- **containerization**: the image should reproduce identical results on
  any machine with Docker + `--gpus all` (if using GPU-enabled base
  images later in the program).

## Results (fill in after running on your machine)

| Ranks | Time (s) | Speedup | Ideal |
|-------|----------|---------|-------|
| 1     |          | 1.0x    | 1x    |
| 2     |          |         | 2x    |
| 4     |          |         | 4x    |

**Explanation of the gap from ideal:** _(write 2-3 sentences here once
you have real numbers — this is the README the pre-work guide asks for)_
