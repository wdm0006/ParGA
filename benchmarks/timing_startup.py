"""D3 startup timing recipe: GA(...) construction time vs configured generations.

Spec (art_TaML64zD) D3: construction time must be flat in `generations`
(<= 2x slope from 100 to 100000) or a real O(generations) source must be
identified. Protocol: trivial fitness (cheap, importable), fixed bounds,
seeded, median of repeats, Python 3.13, Linux x86_64.
"""

import statistics
import time

from parga import GA


def trivial(x):
    """Trivial fitness: minimum at x=0; cost dominated by engine overhead."""
    return float(x[0] * x[0])


def main():
    """Sweep GA construction time over generation counts and print medians."""
    gens_list = [100, 1_000, 10_000, 100_000]
    repeats = 25
    print(f"{'generations':>12} {'construct_ms (median)':>22} {'max_ms':>9}")
    results = {}
    for gens in gens_list:
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            ga = GA(
                fitness_fn=trivial,
                genome_length=2,
                bounds=(-10.0, 10.0),
                generations=gens,
                population_size=100,
                seed=42,
                parallel=False,
            )
            samples.append((time.perf_counter() - t0) * 1e3)
        results[gens] = samples
        print(f"{gens:>12} {statistics.median(samples):>22.3f} {max(samples):>9.3f}")

    slope = statistics.median(results[100_000]) / max(statistics.median(results[100]), 1e-9)
    print(f"\nmedian(100k)/median(100) construction-time ratio: {slope:.2f} (flat if <= 2)")

    # Full-run check with early stopping, to show evolved-loop time scales
    # while construction does not (the 46us/gen conflation hypothesis).
    for gens in [100, 1_000, 10_000]:
        t0 = time.perf_counter()
        ga = GA(
            fitness_fn=trivial,
            genome_length=2,
            bounds=(-10.0, 10.0),
            generations=gens,
            population_size=100,
            seed=42,
            parallel=False,
        )
        t_construct = time.perf_counter() - t0
        t0 = time.perf_counter()
        ga.run()
        t_run = time.perf_counter() - t0
        print(
            f"generations={gens:>6}: construct={t_construct*1e6:>9.1f}us "
            f"run={t_run*1e3:>9.3f}ms -> {t_run*1e3/max(gens,1)*1000:.2f}us/gen evolved"
        )


if __name__ == "__main__":
    main()
