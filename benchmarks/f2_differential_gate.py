"""F2 gate: DE-style differential crossover vs the shipped default.

A/Bs `RealCrossover::Differential { f }` (opt-in, via `CrossoverMethod.differential`)
against the default BLX-0.5 + polynomial + 0.01 configuration on the standard
suite, using the D3 sweep protocol (benchmarks/operator_sweep.py: identical
numpy fitness functions, bounds +/-5.12, population 100, 20k-evaluation cap,
seeds 0..8, medians reported).

Gate (spec art_fDLBDqLP): 10-D and 30-D Rosenbrock median must improve >= 2x
vs the default with the differential arm selected; sphere/ackley must not
regress. Not run in CI.

Usage: python benchmarks/f2_differential_gate.py --out benchmarks/results/f2_differential_gate.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time

from operator_sweep import BOUNDS, DIMS, GENS, POP, SEEDS, ackley, rosenbrock, sphere

PROBLEMS = {"sphere": sphere, "rosenbrock": rosenbrock, "ackley": ackley}

# Default (shipped) config plus a small F sweep for the differential arm.
CONFIGS = {
    "default-blx": None,  # no crossover_method override -> engine default
    "de-f0.5": 0.5,
    "de-f0.8": 0.8,
    "de-f1.0": 1.0,
}


def run_one(fn, dim, seed, f):
    """One ParGA run on the default single-population Rust path."""
    import parga

    overrides = {}
    if f is not None:
        overrides["crossover_method"] = parga.CrossoverMethod.differential(f)
    t0 = time.perf_counter()
    res = parga.GA(
        lambda x: -fn(x),  # GA maximizes; the problems are stated as minimization
        genome_length=dim,
        population_size=POP,
        generations=GENS,
        bounds=BOUNDS,
        crossover_rate=0.8,
        elitism=2,
        tournament_size=3,
        seed=seed,
        parallel=False,
        **overrides,
    ).run()
    return -res.best_fitness, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/results/f2_differential_gate.csv")
    args = parser.parse_args()

    rows = []
    for problem_name, fn in PROBLEMS.items():
        for dim in DIMS:
            for config_name, f in CONFIGS.items():
                values = []
                for seed in SEEDS:
                    value, _elapsed = run_one(fn, dim, seed, f)
                    values.append(value)
                rows.append(
                    {
                        "problem": problem_name,
                        "dim": dim,
                        "config": config_name,
                        "median": statistics.median(values),
                        "min": min(values),
                        "max": max(values),
                    }
                )
                print(
                    f"{problem_name:10s} {dim:>2d}-D {config_name:12s} "
                    f"median {rows[-1]['median']:.6g}  max {rows[-1]['max']:.6g}"
                )

    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["problem", "dim", "config", "median", "min", "max"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
