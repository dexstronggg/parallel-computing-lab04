"""Launch independent local MPI jobs sequentially to avoid CPU contention."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processes", nargs="+", type=int,
                        default=[1, 2, 4, 8, 16, 32, 64])
    args = parser.parse_args()
    out = Path("report/raw")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", I_MPI_WAIT_MODE="1", I_MPI_PIN="0",
               I_MPI_FABRICS="shm")
    for p in args.processes:
        if p not in (1, 2, 4, 8, 16, 32, 64):
            parser.error("Use a process count from 1, 2, 4, 8, 16, 32, 64")
        subprocess.run(["mpiexec", "-n", str(p), sys.executable, "-m",
                        "scripts.measure", str(out / f"p{p}.csv")],
                       check=True, env=env)


if __name__ == "__main__":
    main()
