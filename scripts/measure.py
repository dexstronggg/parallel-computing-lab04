"""MPI worker: one process count per invocation; write one CSV on rank zero."""

import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from mpi4py import MPI

from kernels.lab01.parallel_send_recv import multiply as send_ax
from kernels.lab01.parallel_scatterv import multiply as scatter_ax
from kernels.lab02.operations import dot_square, transpose_product
from kernels.lab03.problem import scatter_rows
from kernels.lab03.solver import solve
from .variants import packed_ax, split_atx

CASES = {"A": (20000, 200, 4101), "B": (8000, 500, 4102),
         "C": (2000, 1000, 4103)}


class Profile:
    def __init__(self, comm):
        self.comm = comm
        self.times = defaultdict(float)
        self.calls = defaultdict(int)

    def __getattr__(self, name):
        method = getattr(self.comm, name)
        if name not in ("Allgatherv", "Reduce_scatter", "Allreduce"):
            return method

        def timed(*args, **kwargs):
            label = name + ("_scalar" if np.size(args[0]) == 1 else "_vector")
            start = MPI.Wtime()
            result = method(*args, **kwargs)
            self.times[label] += MPI.Wtime() - start
            self.calls[label] += 1
            return result
        return timed


def matrices(comm, m, n, seed):
    if comm.rank:
        return None, None, None
    rng = np.random.default_rng(seed)
    a = rng.integers(-5, 6, (m, n), dtype=np.int8).astype(np.float64)
    x = np.random.default_rng(seed + 100).normal(size=n)
    return a, x, a @ x


def timed_call(comm, operation):
    comm.Barrier()
    start = MPI.Wtime()
    answer = operation()
    elapsed = MPI.Wtime() - start
    return answer, comm.reduce(elapsed, op=MPI.MAX)


def measure_case(comm, case, m, n, seed, rows, weak=False):
    a, x, b = matrices(comm, m, n, seed)
    root = comm.rank == 0
    local_a, local_b = scatter_rows(comm, a, b)
    expected_atx = a.T @ b if root else None
    expected_dot = b @ b if root else None
    epsilon = comm.bcast(1e-8 * np.linalg.norm(expected_atx) if root else None)
    methods = {
        "ax_send": (lambda: send_ax(comm, a, x), b),
        "ax_scatter": (lambda: scatter_ax(comm, a, x), b),
        "dot_reduce": (lambda: dot_square(comm, b), expected_dot),
        "dot_allreduce": (lambda: dot_square(comm, b, True), expected_dot),
        "atx": (lambda: transpose_product(comm, a, b), expected_atx),
    }
    if comm.size == 4:
        methods.update({
            "ax_int8": (lambda: packed_ax(comm, a, x), b),
            "atx_split": (lambda: split_atx(comm, a, b), expected_atx),
        })
    names = ([] if weak else list(methods)) + ["full", "replicated"]
    for trial in range(4):
        shift = trial % len(names)
        for name in names[shift:] + names[:shift]:
            steps = 0
            if name in ("full", "replicated"):
                result = solve(comm, local_a, local_b, name,
                               epsilon=0 if weak else epsilon,
                               max_steps=12 if weak else n)
                answer, seconds, steps = result.x, result.seconds, result.steps
                expected = x
            else:
                operation, expected = methods[name]
                answer, seconds = timed_call(comm, operation)
            if root:
                error = np.linalg.norm(answer - expected) / np.linalg.norm(
                    expected)
                valid = np.isfinite(error) and error < (1e-2 if weak else 1e-6)
                if weak:
                    valid = valid and steps == 12
                if trial:
                    rows.append(("weak" if weak else "strong", case, m, n,
                                 comm.size, name, trial, seconds,
                                 steps, error))
            if not comm.bcast(valid if root else None):
                raise AssertionError(f"{case}/{name}: incorrect result")

    if comm.size == 4 and not weak:
        for name in ("full", "replicated"):
            for trial in range(1, 4):
                profile = Profile(comm)
                solve(profile, local_a, local_b, name, epsilon=epsilon)
                for label in sorted(profile.times):
                    t = comm.reduce(profile.times[label], op=MPI.MAX)
                    if root:
                        rows.append(("profile", case, m, n, comm.size,
                                     name + "/" + label, trial, t,
                                     profile.calls[label], ""))
        source = np.ones(n)
        target = np.empty_like(source)
        for trial in range(4):
            comm.Barrier()
            start = MPI.Wtime()
            for _ in range(100):
                comm.Allreduce(source, target, op=MPI.SUM)
            elapsed = (MPI.Wtime() - start) / 100
            maximum = comm.reduce(elapsed, op=MPI.MAX)
            if not np.all(target == comm.size):
                raise AssertionError("Incorrect vector Allreduce")
            if root and trial:
                rows.append(("micro", case, m, n, comm.size, "allreduce",
                             trial, maximum, 100, 0))


def main():
    comm = MPI.COMM_WORLD
    rows = []
    for case, (m, n, seed) in CASES.items():
        measure_case(comm, case, m, n, seed, rows)
        if comm.rank == 0:
            print(f"p={comm.size}: {case} completed", flush=True)
    if comm.size <= 16:
        measure_case(comm, "W", 512*comm.size, 128, 4110, rows, weak=True)
    if comm.rank == 0:
        path = Path(sys.argv[1])
        temp = path.with_suffix(".part")
        with temp.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("experiment", "case", "M", "N", "p", "method",
                             "trial", "seconds", "steps_or_calls",
                             "rel_error"))
            writer.writerows(rows)
        temp.replace(path)


if __name__ == "__main__":
    main()
