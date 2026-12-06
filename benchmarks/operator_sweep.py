"""D3 operator sweep: pin ParGA's real-valued defaults from evidence.

Sweeps crossover x mutation x mutation_rate candidate configurations for
ParGA's Rust path on the standard suite (sphere / rastrigin / rosenbrock /
ackley at 10-D and 30-D), and runs the default configurations of DEAP,
pymoo, PyGAD and SciPy DE on the same problems under an identical budget.

Protocol (matches will's M4 table): identical numpy fitness functions,
bounds +/-5.12, population 100, 20k-evaluation cap (= 100 + 199 x 100
evaluations per run), seeds 0..8, medians reported. Not run in CI.

Usage: python benchmarks/operator_sweep.py --out benchmarks/results/sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np

BOUNDS = (-5.12, 5.12)
POP = 100
GENS = 199  # 100 initial + 199 x 100 offspring = 20_000 evaluations
SEEDS = list(range(9))
DIMS = (10, 30)
CXPB = 0.8


def sphere(x):
    """Sphere: sum of squares."""
    return float(np.sum(x * x))


def rastrigin(x):
    """Rastrigin: highly multimodal with a regular grid of minima."""
    return float(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))


def rosenbrock(x):
    """Rosenbrock: banana-valley, minimum inside a curved ravine."""
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def ackley(x):
    """Ackley: multimodal with one global minimum at the origin."""
    n = len(x)
    return float(
        -20 * np.exp(-0.2 * np.sqrt(np.sum(x * x) / n))
        - np.exp(np.sum(np.cos(2 * np.pi * x)) / n)
        + 20
        + np.e
    )


PROBLEMS = {
    "sphere": sphere,
    "rastrigin": rastrigin,
    "rosenbrock": rosenbrock,
    "ackley": ackley,
}


def _parga_run(fn, dim, seed, **overrides):
    """One ParGA run on the default single-population Rust path."""
    import parga

    t0 = time.perf_counter()
    res = parga.GA(
        lambda x: -fn(x),  # GA maximizes; the problems are stated as minimization
        genome_length=dim,
        population_size=POP,
        generations=GENS,
        bounds=BOUNDS,
        crossover_rate=CXPB,
        elitism=2,
        tournament_size=3,
        seed=seed,
        parallel=False,
        **overrides,
    ).run()
    return -res.best_fitness, time.perf_counter() - t0


def _parga_config(crossover: str, mutation: str, rate: str, dim: int):
    import parga

    cross = {
        "sbx": parga.CrossoverMethod.simulated_binary(20.0),
        "blx": parga.CrossoverMethod.blend(0.5),
    }[crossover]
    mut = {
        "poly": parga.MutationMethod.polynomial(20.0),
        "spread": parga.MutationMethod.spread_gaussian(1.0),
    }[mutation]
    rate_value = 0.01 if rate == "0.01" else 1.0 / dim
    return {"crossover_method": cross, "mutation_method": mut, "mutation_rate": rate_value}


def run_parga(fn, dim, seed, crossover, mutation, rate, repair=None):
    """One ParGA run with an explicit candidate operator configuration."""
    overrides = _parga_config(crossover, mutation, rate, dim)
    if repair is not None:
        overrides["duplicate_repair"] = repair
    return _parga_run(fn, dim, seed, **overrides)


def run_pymoo(fn, dim, seed):
    """One pymoo run with library-default operators."""
    from pymoo.algorithms.soo.nonconvex.ga import GA as PYMOO_GA
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize

    class P(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=dim, n_obj=1, xl=BOUNDS[0], xu=BOUNDS[1])

        def _evaluate(self, x, out, *_args, **_kwargs):
            out["F"] = fn(x)

    t0 = time.perf_counter()
    res = minimize(
        P(),
        PYMOO_GA(pop_size=POP),  # library-default operators
        termination=("n_gen", GENS),
        seed=seed,
        verbose=False,
    )
    return float(res.F[0]), time.perf_counter() - t0


def run_deap(fn, dim, seed):
    """One DEAP run with the standard eaSimple recipe (DEAP ships no defaults)."""
    import random

    from deap import algorithms, base, creator, tools

    if not hasattr(creator, "FitMinD3"):
        creator.create("FitMinD3", base.Fitness, weights=(-1.0,))
        creator.create("IndD3", list, fitness=creator.FitMinD3)
    random.seed(seed)
    np.random.seed(seed)
    tb = base.Toolbox()
    tb.register("attr", random.uniform, *BOUNDS)
    tb.register("individual", tools.initRepeat, creator.IndD3, tb.attr, n=dim)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", lambda ind: (fn(np.asarray(ind)),))
    tb.register("mate", tools.cxBlend, alpha=0.5)
    tb.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.1, indpb=1.0 / dim)
    tb.register("select", tools.selTournament, tournsize=3)
    hof = tools.HallOfFame(1)
    t0 = time.perf_counter()
    algorithms.eaSimple(
        tb.population(n=POP), tb, cxpb=CXPB, mutpb=1.0, ngen=GENS, halloffame=hof, verbose=False
    )
    return hof[0].fitness.values[0], time.perf_counter() - t0


def run_pygad(fn, dim, seed):
    """One PyGAD run at library-default operator settings."""
    import pygad

    ga = pygad.GA(
        num_generations=GENS,
        num_parents_mating=POP // 2,
        sol_per_pop=POP,
        num_genes=dim,
        gene_type=float,
        init_range_low=BOUNDS[0],
        init_range_high=BOUNDS[1],
        parent_selection_type="sss",
        keep_elitism=1,
        crossover_type="single_point",
        mutation_type="random",
        mutation_percent_genes=10,
        mutation_by_replacement=True,
        gene_space={"low": BOUNDS[0], "high": BOUNDS[1]},
        fitness_func=lambda _ga, ind, _idx: -fn(np.asarray(ind)),
        suppress_warnings=True,
        random_seed=seed,
    )
    t0 = time.perf_counter()
    ga.run()
    best_solution = ga.best_solution() if callable(ga.best_solution) else ga.best_solution
    return -best_solution[1], time.perf_counter() - t0


def run_scipy_de(fn, dim, seed):
    """One SciPy DE run, stopping at the shared evaluation budget."""
    from scipy.optimize import differential_evolution

    evals = 0
    best_seen = np.inf

    class BudgetReachedError(Exception):
        pass

    def counting(x):
        nonlocal evals, best_seen
        value = fn(x)
        best_seen = min(best_seen, value)
        evals += 1
        return value

    def callback(*_args, **_kw):
        if evals >= POP * (GENS + 1):
            raise BudgetReachedError

    t0 = time.perf_counter()
    try:
        res = differential_evolution(
            counting,
            bounds=(BOUNDS,) * dim,
            popsize=POP // dim or 1,
            maxiter=GENS,
            seed=seed,
            polish=False,
            updating="deferred",
            tol=0.0,
            callback=callback,
        )
        best = float(res.fun)
    except BudgetReachedError:
        best = best_seen
    return best, time.perf_counter() - t0


def run_parga_default(fn, dim, seed):
    """Shipped-default ParGA (no explicit operators) -- exercises the pins."""
    return _parga_run(fn, dim, seed)


def _run_operator_sweep(rows: list[dict], t_start: float, competitors: bool = False) -> None:
    """Sweep ParGA operator configs (and optionally library competitors)."""
    configs = [
        (cross, mut, rate)
        for cross in ("sbx", "blx")
        for mut in ("poly", "spread")
        for rate in ("0.01", "1/n")
    ]

    for name, fn in PROBLEMS.items():
        for dim in DIMS:
            for seed in SEEDS:
                for cross, mut, rate in configs:
                    best, seconds = run_parga(fn, dim, seed, cross, mut, rate)
                    rows.append(
                        {
                            "library": "parga",
                            "config": f"{cross}+{mut}+rate={rate}",
                            "function": name,
                            "dim": dim,
                            "seed": seed,
                            "best": best,
                            "seconds": f"{seconds:.4f}",
                        }
                    )
                if competitors:
                    for library, runner in (
                        ("parga", run_parga_default),
                        ("pymoo", run_pymoo),
                        ("deap", run_deap),
                        ("pygad", run_pygad),
                        ("scipy_de", run_scipy_de),
                    ):
                        best, seconds = runner(fn, dim, seed)
                        rows.append(
                            {
                                "library": library,
                                "config": "default",
                                "function": name,
                                "dim": dim,
                                "seed": seed,
                                "best": best,
                                "seconds": f"{seconds:.4f}",
                            }
                        )
        print(f"[{name}] done at {time.perf_counter() - t_start:.0f}s", flush=True)


def _run_repair_sweep(rows: list[dict], t_start: float) -> None:
    """F1 A/B: shipped-default operators x duplicate-repair arms."""
    repair_arms = (None, "exact", 1e-9, 1e-6)
    for name, fn in PROBLEMS.items():
        for dim in DIMS:
            for seed in SEEDS:
                for repair in repair_arms:
                    best, seconds = run_parga(fn, dim, seed, "blx", "poly", "0.01", repair=repair)
                    label = "off" if repair is None else str(repair)
                    rows.append(
                        {
                            "library": "parga",
                            "config": f"blx+poly+0.01+repair={label}",
                            "function": name,
                            "dim": dim,
                            "seed": seed,
                            "best": best,
                            "seconds": f"{seconds:.4f}",
                        }
                    )
        print(f"[{name}] done at {time.perf_counter() - t_start:.0f}s", flush=True)


def main():
    """Run the sweep (and optionally the competitors), write CSV, print medians."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/results/sweep.csv")
    parser.add_argument(
        "--competitors", action="store_true", help="also run library-default competitors"
    )
    parser.add_argument(
        "--repair-sweep",
        action="store_true",
        help=(
            "A/B the shipped default config (blx+poly+0.01) against the "
            "duplicate-repair arms {off, exact, 1e-9, 1e-6} (spec F1); "
            "--out defaults to benchmarks/results/repair_sweep.csv"
        ),
    )
    args = parser.parse_args()
    if args.repair_sweep and args.out == "benchmarks/results/sweep.csv":
        args.out = "benchmarks/results/repair_sweep.csv"

    out_path = Path(__file__).resolve().parent.parent / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    t_start = time.perf_counter()
    if args.repair_sweep:
        _run_repair_sweep(rows, t_start)
    else:
        _run_operator_sweep(rows, t_start, competitors=args.competitors)

    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["library", "config", "function", "dim", "seed", "best", "seconds"],
        )
        writer.writeheader()
        writer.writerows(rows)

    # Medians: best ParGA config per function/dim vs each competitor default.
    print(f"\nwrote {len(rows)} rows to {out_path}\n")
    for dim in DIMS:
        print(f"--- {dim}-D median best (over {len(SEEDS)} seeds) ---")
        for name in PROBLEMS:
            subset = [r for r in rows if r["function"] == name and r["dim"] == dim]
            med = {}
            for r in subset:
                key = f"{r['library']}:{r['config']}"
                med.setdefault(key, []).append(r["best"])
            ordered = sorted((statistics.median(v), k) for k, v in med.items())
            for value, key in ordered:
                print(f"{key:>40} {value:>12.6g}")
            print()


if __name__ == "__main__":
    main()
