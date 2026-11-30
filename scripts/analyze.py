"""Validate all MPI series; derive metrics, Amdahl fits and figures."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from .measure import CASES

OUT = Path("report")
COUNTS = [1, 2, 4, 8, 16, 32, 64]
CG = {"full": "CG 3-1", "replicated": "CG 3-2"}
OPS = {"ax_send": "Ax · Send/Recv", "ax_scatter": "Ax · Scatterv",
       "atx": "Aᵀx · Reduce", "dot_reduce": "dot · Reduce",
       "dot_allreduce": "dot · Allreduce"}


def save(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    groups = defaultdict(list)
    for p in COUNTS:
        with (OUT / "raw" / f"p{p}.csv").open(newline="") as handle:
            for r in csv.DictReader(handle):
                assert int(r["p"]) == p and float(r["seconds"]) > 0
                groups[r["experiment"], r["case"], r["method"], p].append(r)
    summary = {}
    for key, values in groups.items():
        experiment, case, method, p = key
        assert sorted(int(r["trial"]) for r in values) == [1, 2, 3]
        times = [float(r["seconds"]) for r in values]
        steps = {int(r["steps_or_calls"]) for r in values}
        assert len(steps) == 1
        errs = [float(r["rel_error"]) for r in values if r["rel_error"]]
        row = dict(experiment=experiment, case=case, method=method, p=p,
                   M=values[0]["M"], N=values[0]["N"],
                   median_ms=1000*median(times),
                   min_ms=1000*min(times), max_ms=1000*max(times),
                   steps_or_calls=steps.pop(), max_rel_error=max(errs) if errs
                   else "", speedup="", efficiency="")
        if experiment in ("strong", "weak") and method in dict(CG, **OPS):
            base = groups[experiment, case, method, 1]
            ratio = median(float(r["seconds"]) for r in base) / median(times)
            if experiment == "strong":
                row["speedup"] = ratio
            row["efficiency"] = ratio / p if experiment == "strong" else ratio
        summary[key] = row
    for case in CASES:
        for method in dict(CG, **OPS):
            selected = [summary["strong", case, method, p] for p in COUNTS]
            assert len({r["steps_or_calls"] for r in selected}) == 1
    for v in CG:
        assert all(summary["weak", "W", v, p]["steps_or_calls"] == 12
                   for p in COUNTS[:5])
    save("metrics.csv", list(summary.values()))
    return summary


def fit_amdahl(summary):
    fits = []
    for case in CASES:
        for version in CG:
            v = [summary["strong", case, version, p] for p in COUNTS]
            train = np.array([2., 4.])
            z = 1 - 1/train
            target = np.array([r["median_ms"] / v[0]["median_ms"]
                               for r in v[1:3]]) - 1/train
            raw_f = float(z @ target / (z @ z))
            f = float(np.clip(raw_f, 0, 1))
            for r in v:
                p = r["p"]
                fits.append(dict(case=case, version=version, p=p, f=f,
                                 unconstrained_f=raw_f,
                                 predicted=1/(f + (1-f)/p),
                                 measured=r["speedup"]))
    save("amdahl.csv", fits)


def strong_figure(summary, methods, filename):
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    for i, case in enumerate(CASES):
        for j, (metric, title) in enumerate(
                [("median_ms", "Время, мс"), ("speedup", "Ускорение, раз"),
                 ("efficiency", "Эффективность, доля")]):
            ax = axes[i, j]
            for name, label in methods.items():
                values = [summary["strong", case, name, p][metric]
                          for p in COUNTS]
                ax.plot(COUNTS, values, marker=".", label=label)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(COUNTS, labels=COUNTS)
            ax.set_title(f"{case} · {title}")
            if i == 2:
                ax.set_xlabel("Число процессов")
            ax.grid(alpha=0.22, which="both")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(methods))
    fig.savefig(OUT / filename, dpi=150)
    plt.close(fig)


def weak_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for name, label in CG.items():
        data = [summary["weak", "W", name, p] for p in COUNTS[:5]]
        for ax, key, title in zip(axes, ("median_ms", "efficiency"),
                                  ("Время, мс", "Слабая эффективность, доля")):
            ax.plot(COUNTS[:5], [r[key] for r in data], marker="o",
                    label=label)
            ax.set(xlabel="Число процессов", ylabel=title)
            ax.set_xscale("log", base=2)
            ax.set_xticks(COUNTS[:5], labels=COUNTS[:5])
            ax.grid(alpha=0.25)
            ax.legend()
    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.savefig(OUT / "weak.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data = summarize()
    fit_amdahl(data)
    strong_figure(data, CG, "strong-cg.png")
    strong_figure(data, OPS, "strong-operations.png")
    weak_figure(data)
