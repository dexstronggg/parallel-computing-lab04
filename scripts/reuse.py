"""Compare eight Ax products with a fixed matrix and different vectors."""

import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from kernels.lab01.parallel_scatterv import multiply
from kernels.lab02.operations import row_layout
from .measure import CASES, matrices, timed_call


def distributed_batch(comm, a, vectors):
    root = comm.rank == 0
    m, n, batch = comm.bcast((*a.shape, len(vectors)) if root else None)
    counts, offsets = row_layout(m, comm.size)
    block = np.empty((counts[comm.rank], n))
    source = [a, counts*n, offsets*n, MPI.DOUBLE] if root else None
    comm.Scatterv(source, block)
    answers = []
    for j in range(batch):
        x = vectors[j] if root else np.empty(n)
        comm.Bcast(x)
        answer = np.empty(m) if root else None
        target = [answer, counts, offsets, MPI.DOUBLE] if root else None
        comm.Gatherv(block @ x, target)
        answers.append(answer)
    return answers


def main():
    comm = MPI.COMM_WORLD
    if comm.size != 4:
        raise SystemExit("This comparison uses four MPI ranks")
    rows = []
    for case, (m, n, seed) in CASES.items():
        a, _, _ = matrices(comm, m, n, seed)
        vectors = [None]*8
        if comm.rank == 0:
            vectors = np.random.default_rng(seed + 20).normal(size=(8, n))
            expected = [a @ v for v in vectors]
        modes = [
            ("repeat", lambda: [multiply(comm, a, v) for v in vectors]),
            ("reuse", lambda: distributed_batch(comm, a, vectors)),
        ]
        for trial in range(4):
            for mode, operation in modes[::1 if trial % 2 == 0 else -1]:
                result, elapsed = timed_call(comm, operation)
                valid = True
                if comm.rank == 0:
                    error = np.linalg.norm(np.subtract(result, expected))
                    relative = error / np.linalg.norm(expected)
                    valid = relative < 1e-12
                    if trial:
                        rows.append((case, mode, trial, 8, elapsed, relative))
                if not comm.bcast(valid):
                    raise AssertionError(f"Batch mismatch in {mode}")
    if comm.rank == 0:
        path = Path("report/reuse.csv")
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("case", "mode", "trial", "batch", "seconds",
                             "rel_error"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
