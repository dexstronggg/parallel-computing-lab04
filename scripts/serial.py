"""Single-thread baselines on the same generated arrays."""

import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from kernels.lab01.sequential import sequential_mat_vec_mult
from .measure import CASES, matrices


def main():
    comm = MPI.COMM_SELF
    rows = []
    for case, (m, n, seed) in CASES.items():
        a, x, b = matrices(comm, m, n, seed)
        modes = {"loops_ax": lambda: sequential_mat_vec_mult(a, x),
                 "numpy_ax": lambda: a @ x, "numpy_atx": lambda: a.T @ b,
                 "numpy_dot": lambda: b @ b}
        for mode, operation in modes.items():
            expected = operation() if mode != "loops_ax" else b
            for trial in range(4):
                start = MPI.Wtime()
                answer = operation()
                seconds = MPI.Wtime() - start
                np.testing.assert_allclose(answer, expected,
                                           rtol=1e-10, atol=1e-9)
                if trial:
                    rows.append((case, mode, trial, seconds))
    path = Path("report/serial.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("case", "method", "trial", "seconds"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
