"""F3 gate: coordinate-wise pattern-search polish vs the shipped default.

A/Bs the upgraded `local_search` (Hooke-Jeeves-style coordinate-wise pattern
search with step halving) at `local_search_iters` in {0, 50, 200} against the
default BLX-0.5 + polynomial + 0.01 configuration (`local_search_iters=0` is
byte-identical to the shipped default), on the standard suite using the D3
sweep protocol (benchmarks/operator_sweep.py: identical numpy fitness
functions, bounds +/-5.12, population 100, seeds 0..8, medians reported).
The 20k-evaluation cap is held constant across arms: a polished run reduces
generations so that population + polish evaluations stay within the same
budget (polish evals are charged through the same fitness callable).

Gate (spec art_fDLBDqLP): Rosenbrock median must improve >= 2x at some swept
`local_search_iters` value vs the 0 arm, with sphere/ackley/rastrigin not
regressing. Not run in CI.

Usage:
    python benchmarks/f3_pattern_search_gate.py
    # [--out benchmarks/results/f3_pattern_search_gate.csv]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

from operator_sweep import BOUNDS, DIMS, GENS, POP, SEEDS, ackley, rastrigin, rosenbrock, sphere

import parga

PROBLEMS = {
    "sphere": sphere,
    "rastrigin": rastrigin,
    "rosenbrock": rosenbrock,
    "ackley": ackley,
}

# Polish budgets swept per the spec's F3 acceptance gate.
CONFIGS = {
    "polish-0": 0,
    "polish-50": 50,
    "polish-200": 200,
}

# Shared evaluation budget: POP initial + gens x (POP + polish) evals. Polish
# evaluations count against the budget (locked decision), so a polished run
# trades generations for polish instead of spending extra evaluations.
EVAL_BUDGET = POP + GENS * POP  # 20,000


def gens_for(iters):
    """Generations that keep total evals at the shared budget."""
    return (EVAL_BUDGET - POP) // (POP + iters)


def run_one(fn, dim, seed, iters):
    """One ParGA run on the default single-population Rust path."""
    t0 = time.perf_counter()
    res = parga.GA(
        lambda x: -fn(x),  # GA maximizes; the problems are stated as minimization
        genome_length=dim,
        population_size=POP,
        generations=gens_for(iters),
        bounds=BOUNDS,
        crossover_rate=0.8,
        elitism=2,
        tournament_size=3,
        seed=seed,
        parallel=False,
        local_search_iters=iters or None,
    ).run()
    return -res.best_fitness, time.perf_counter() - t0


def main():
    """Run the A/B sweep and write the results CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/results/f3_pattern_search_gate.csv")
    args = parser.parse_args()

    rows = []
    for problem_name, fn in PROBLEMS.items():
        for dim in DIMS:
            for config_name, iters in CONFIGS.items():
                values = []
                for seed in SEEDS:
                    value, _elapsed = run_one(fn, dim, seed, iters)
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

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["problem", "dim", "config", "median", "min", "max"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
