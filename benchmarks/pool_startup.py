"""D3 pool-startup comparison: cold lazy startup vs warm reuse vs pre-D2.

Expensive-run shape from the spec: ~2 ms per evaluation, ~1k evaluations
(population 100 x 10 generations), 10 workers. Reports wall-clock medians:

- cold: every run constructs its own pool (D2 lazy startup path)
- warm: consecutive runs with reuse_pool=True (opt-in warm pool)
- pre-D2 baseline comes from running this script with the pre-D2 build
  (eager pool at the top of run()); see benchmarks/results/.

Not run in CI.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

POP = 100
GENS = 9  # 100 initial + 9 x 100 offspring = 1_000 evaluations
WORKERS = 10
EVAL_MS = 2.0
SEEDS = list(range(5))


def expensive(x):
    """~2 ms per evaluation: busy-wait keeps workers' CPU time real."""
    target = time.perf_counter() + EVAL_MS / 1000.0
    acc = float(np.sum(x * x))
    while time.perf_counter() < target:
        acc += 1e-9
    return acc


def timed_run(mode: str, seed: int) -> float:
    """One full run in the given pool mode; returns wall-clock seconds."""
    from parga.parallel import ParallelGA

    kwargs = {}
    if mode == "warm":
        kwargs["reuse_pool"] = True
    t0 = time.perf_counter()
    ga = ParallelGA(
        fitness_fn=expensive,
        genome_length=10,
        generations=GENS,
        population_size=POP,
        n_workers=WORKERS,
        seed=seed,
        **kwargs,
    )
    ga.run()
    return time.perf_counter() - t0


def main():
    """Time cold and warm pool modes over the seed sweep and print medians."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="cold,warm")
    args = parser.parse_args()

    print(
        f"pool-startup comparison: pop={POP} gens={GENS} (~{POP * (GENS + 1)} evals), "
        f"{EVAL_MS} ms/eval, {WORKERS} workers"
    )
    for mode in args.modes.split(","):
        samples = [timed_run(mode, seed) for seed in SEEDS]
        print(
            f"{mode:>5}: median {statistics.median(samples):.3f}s "
            f"(min {min(samples):.3f}, max {max(samples):.3f}, {len(samples)} runs)"
        )


if __name__ == "__main__":
    main()
