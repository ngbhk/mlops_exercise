FROM python:3.11-slim

# MPI runtime + build tools needed to compile mpi4py against it
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libopenmpi-dev \
    openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: run the vectorized single-process benchmark.
# Override at `docker run` time to run MPI variants, e.g.:
#   docker run --rm my-mlops-exercise mpirun -n 4 --allow-run-as-root python mpi_matmul.py
CMD ["python", "vectorized_matmul.py"]
