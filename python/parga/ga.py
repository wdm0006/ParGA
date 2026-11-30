"""Unified Genetic Algorithm interface.

This module provides a single `GA` class that automatically selects
the optimal execution strategy based on fitness function cost and
available hardware.

Example:
    >>> from parga import GA
    >>> import numpy as np
    >>>
    >>> def fitness(genes):
    ...     return -np.sum(genes**2)
    >>>
    >>> # Just use GA - it figures out the best approach
    >>> result = GA(fitness, genome_length=10).run()
    >>> print(f"Best: {result.best_fitness}")
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import time
import warnings
from numbers import Real
from typing import Callable

import numpy as np

from parga._parga import (
    CrossoverMethod,
    MigrationTopology,
    MutationMethod,
    SelectionMethod,
    is_free_threaded,
    set_num_threads,
)
from parga._parga import (
    GeneticAlgorithm as RustGA,
)
from parga._parga import (
    IslandModel as RustIslandModel,
)
from parga.parallel import ParallelGA, ParallelIslandModel

from ._validation import (
    validate_ga_config,
    validate_initial_population,
    validate_island_config,
)

#: Constructor options that only the Rust execution paths honor, mapped to the
#: strategies that actually apply them. The operator overrides reach every
#: strategy, so they are not listed. ``restart_on_stagnation``,
#: ``local_search_iters`` and ``random_immigrants`` are single-population
#: ``GaConfig`` settings that the low-level ``IslandModel`` binding does not
#: accept — only the ``rust`` strategy applies them.
#:
#: ``early_stopping`` and ``mutation_rate_end`` are absent because every
#: strategy applies them rather than dropping them.
OPTION_SUPPORTED_STRATEGIES = {
    "restart_on_stagnation": ("rust", "parallel"),
    "local_search_iters": ("rust",),
    "random_immigrants": ("rust", "parallel"),
    "duplicate_repair": ("rust", "parallel"),
    "migration_topology": ("rust_island", "parallel_island"),
}

#: Names of the options in :data:`OPTION_SUPPORTED_STRATEGIES`. None of them
#: reach the process-pool strategies.
RUST_ONLY_OPTIONS = tuple(OPTION_SUPPORTED_STRATEGIES)


class GAResult:
    """Unified result from genetic algorithm optimization."""

    def __init__(
        self,
        best_genes: np.ndarray,
        best_fitness: float,
        generations: int,
        fitness_history: list[float],
        strategy: str,
        final_population: np.ndarray | None = None,
    ):
        self._best_genes = best_genes
        self._final_population = (
            None
            if final_population is None
            else np.array(final_population, dtype=np.float64, copy=True)
        )
        self.best_fitness = best_fitness
        self.generations = generations
        self.fitness_history = fitness_history
        self.strategy = strategy

    def best_genes(self) -> np.ndarray:
        """Return the best genome found."""
        if isinstance(self._best_genes, np.ndarray):
            return self._best_genes.copy()
        return np.array(self._best_genes)

    def final_population(self) -> np.ndarray | None:
        """Return the final population captured with ``capture_population=True``.

        Returns:
            A new float64 array of shape ``(effective_population_size,
            genome_length)``, one candidate per row, or ``None`` when capture
            was not enabled. With islands the rows are flattened in island
            order, so the row count is ``islands * (population_size //
            islands)``. Every call returns an independent copy, so editing it
            never affects the result or later calls. Capturing holds one
            extra population-sized float64 copy in memory per result.
        """
        if self._final_population is None:
            return None
        return self._final_population.copy()

    def __repr__(self) -> str:
        """Return string representation of result."""
        return (
            f"GAResult(best_fitness={self.best_fitness:.6f}, "
            f"generations={self.generations}, strategy='{self.strategy}')"
        )


class GA:
    """Unified Genetic Algorithm that auto-selects the optimal strategy.

    This class automatically determines whether to use:
    - Single-threaded Rust execution (for cheap fitness functions)
    - Parallel process pool (for expensive fitness functions)
    - Island model (for better exploration of complex landscapes)

    The decision is based on:
    1. Measured fitness function execution time
    2. Available CPU cores
    3. User hints (parallel, islands parameters)

    Args:
        fitness_fn: Function that takes a numpy array and returns a float.
                   Higher values are better (maximization). The value must be
                   finite; NaN and +/-inf are rejected with a RuntimeError.
        genome_length: Number of genes in each individual.
        population_size: Total population size (default: 100).
        generations: Number of generations to evolve (default: 100).
        bounds: Tuple of (lower, upper) bounds for all genes, or
               tuple of (lower_list, upper_list) for per-gene bounds.
        parallel: Force parallel execution. If None (default), auto-detect
                 based on fitness function cost.
        islands: Number of islands for island model. If > 1, uses island
                model with migration. Default is 1 (no islands).
        migration_topology: Which islands may send migrants to which, as a
                :class:`MigrationTopology`. Both island strategies apply it;
                leave it as ``None`` to take the default (ring).
                The choice is not cosmetic: on the standard multimodal
                benchmarks a fully connected topology reaches a better optimum
                than a ring at the same budget, because a ring slows how fast a
                good solution can reach the islands that have not found it.
        n_workers: Number of worker processes for parallel execution.
                  Default is number of CPU cores.
        initial_population: Optional 2-D float array of known-good candidates
                (a warm start) with ``genome_length`` columns and at most
                ``population_size`` rows. The rows replace the first random
                individuals; the rest stay random, so a seeded run remains
                reproducible, and ``None`` leaves the run unchanged. Genes
                outside ``bounds`` are clamped. With ``islands > 1`` rows are
                dealt round-robin across islands and counted against the
                total (``islands * (population_size // islands)``). Applied by
                every strategy; the seeds count toward generation 0, so
                ``fitness_history[0]`` is at least the best seed's fitness.
                Wrong shape, non-finite values or too many rows raise
                ``ValueError``.
        mutation_rate: Probability of mutation per gene (default: 0.01).
        crossover_rate: Probability of crossover (default: 0.8).
        duplicate_repair: Opt-in offspring duplicate repair, mirroring
                pymoo's ``eliminate_duplicates=True``. ``None`` (default) and
                ``"off"`` disable it; ``"exact"`` collides on exact gene
                equality; a positive float collides on genes quantized to
                that tolerance. After crossover/mutation and before
                evaluation, an offspring colliding with any member of the
                next population is replaced with a fresh in-bounds random
                genome — so the repair never costs a fitness evaluation and
                acts as continuous diversity injection on converged
                populations. Applied by the ``rust`` and ``parallel``
                strategies; ``islands > 1`` drops it (with a warning from
                ``run()``).
        seed: Random seed for reproducibility.
        verbose: Print strategy selection info (default: False).
        callback: Optional ``callback(generation, best_fitness, best_genes)``
                invoked once after each evolved generation on every strategy,
                with ``generation`` counting from 1, the best fitness so far
                and a copy of the best genes. Return ``True`` to stop the
                run; ``GAResult.generations`` is then the generation at which
                it stopped and ``len(fitness_history) == generations + 1``.
                Any other return value (including ``None``) continues.
                Exceptions raised by the callback propagate to the caller of
                ``run()``. On ``rust_island`` and ``parallel_island`` it fires
                after that generation's migration, and ``best_fitness`` is the
                global best across islands. It is not invoked for the initial
                population (generation 0). Process-pool strategies call it in
                the parent process, so it may touch parent state; the fitness
                function still runs in workers.
        capture_population: If ``True``, keep a copy of every final candidate
                so ``GAResult.final_population()`` can return it (default
                ``False``, which stores nothing extra). Applies to the four
                real-valued strategies. The snapshot is the population after
                the last completed generation, including migration, restarts
                and immigrants, or the evaluated initial population if no
                generation evolved; a callback or early stop captures it at
                the stop point. Memory cost is one extra
                ``population_size x genome_length`` float64 matrix per result,
                and each ``final_population()`` call returns a further copy.
                Islands are flattened in island-index order.
                Feeding the snapshot to ``initial_population`` of a new ``GA``
                starts a *fresh* warm-started search: RNG, stopping and
                history state reset and fitness is re-evaluated. It is not an
                exact checkpoint/resume.

    Note:
        Not every option reaches every strategy, so `run()` emits a
        `UserWarning` naming each supplied option the selected strategy will
        ignore, together with the strategies that do apply it:

        - `crossover_method`, `mutation_method` and `selection_method` are
          applied by every strategy. The process-pool paths re-implement them
          in NumPy; `custom` mutation kinds are rejected there.
        - `restart_on_stagnation` and `random_immigrants` are applied by
          `rust` and `parallel`; `local_search_iters` by `rust` only. They
          are single-population settings that neither island strategy
          accepts, so `islands > 1` drops them. `duplicate_repair` is
          likewise single-population-only: applied by `rust` and `parallel`,
          dropped by the island strategies.

        `early_stopping` and `mutation_rate_end` are applied by every
        strategy, so they are never part of that warning.

        Pass `islands=1, parallel=False` to force the `rust` strategy, which
        applies every option.

    Warm-starting a second search from the first run's population::

        first = GA(fitness_fn, genome_length=10, capture_population=True, seed=1).run()
        second = GA(
            fitness_fn,
            genome_length=10,
            initial_population=first.final_population(),
            seed=2,
        ).run()

    Example:
        >>> # Simple usage - auto-selects best strategy
        >>> result = GA(fitness_fn, genome_length=10).run()
        >>>
        >>> # Force parallel for expensive fitness
        >>> result = GA(fitness_fn, genome_length=10, parallel=True).run()
        >>>
        >>> # Use island model for complex landscapes
        >>> result = GA(fitness_fn, genome_length=10, islands=4).run()
    """

    # Threshold in seconds - if fitness takes longer than this, use parallel
    # 0.5ms * 100 individuals * 100 generations = 5 seconds, worth parallelizing
    PARALLEL_THRESHOLD = 0.0005  # 0.5ms

    def __init__(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        genome_length: int,
        population_size: int = 100,
        generations: int = 100,
        bounds: tuple | None = None,
        parallel: bool | None = None,
        islands: int = 1,
        n_workers: int | None = None,
        mutation_rate: float = 0.01,
        crossover_rate: float = 0.8,
        elitism: int = 2,
        tournament_size: int = 3,
        migration_interval: int = 10,
        migration_count: int = 5,
        migration_topology: MigrationTopology | None = None,
        seed: int | None = None,
        verbose: bool = False,
        crossover_method: CrossoverMethod | None = None,
        mutation_method: MutationMethod | None = None,
        selection_method: SelectionMethod | None = None,
        early_stopping: int | None = None,
        restart_on_stagnation: int | None = None,
        local_search_iters: int | None = None,
        mutation_rate_end: float | None = None,
        random_immigrants: int | None = None,
        duplicate_repair: float | str | None = None,
        callback: Callable[[int, float, np.ndarray], bool | None] | None = None,
        initial_population: np.ndarray | None = None,
        capture_population: bool = False,
    ):
        self.capture_population = bool(capture_population)
        self.fitness_fn = fitness_fn
        self.genome_length = genome_length
        self.population_size = population_size
        self.generations = generations
        self.parallel = parallel
        self.islands = islands
        self.migration_topology = migration_topology
        self.n_workers = n_workers or mp.cpu_count()
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.tournament_size = tournament_size
        self.migration_interval = migration_interval
        self.migration_count = migration_count
        self.seed = seed
        self.verbose = verbose
        if callback is not None and not callable(callback):
            raise ValueError("callback must be callable")
        self.callback = callback

        # Parse bounds
        if bounds is None:
            self.lower_bounds = [-10.0] * genome_length
            self.upper_bounds = [10.0] * genome_length
        elif not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("bounds must be a (lower, upper) pair")
        elif isinstance(bounds[0], Real) and isinstance(bounds[1], Real):
            # Single (lower, upper) for all genes
            self.lower_bounds = [float(bounds[0])] * genome_length
            self.upper_bounds = [float(bounds[1])] * genome_length
        else:
            # Per-gene bounds
            try:
                self.lower_bounds = [float(value) for value in bounds[0]]
                self.upper_bounds = [float(value) for value in bounds[1]]
            except (TypeError, ValueError) as error:
                raise ValueError("bounds must contain numeric lower and upper values") from error

        validation_args = {
            "genome_length": genome_length,
            "elitism": elitism,
            "tournament_size": tournament_size,
            "mutation_rate": mutation_rate,
            "crossover_rate": crossover_rate,
            "lower_bounds": self.lower_bounds,
            "upper_bounds": self.upper_bounds,
            "mutation_rate_end": mutation_rate_end,
            "random_immigrants": random_immigrants,
            "early_stopping": early_stopping,
            "restart_on_stagnation": restart_on_stagnation,
            "duplicate_repair": duplicate_repair,
        }
        validate_ga_config(population_size=population_size, **validation_args)
        if islands <= 0:
            raise ValueError("islands must be greater than zero")
        if islands > 1:
            validate_island_config(
                num_islands=islands,
                island_population=population_size // islands,
                migration_interval=migration_interval,
                migration_count=migration_count,
                **validation_args,
            )

        self.initial_population = (
            None
            if initial_population is None
            else validate_initial_population(
                initial_population,
                genome_length=genome_length,
                population_size=(population_size // islands) * islands,
                lower_bounds=self.lower_bounds,
                upper_bounds=self.upper_bounds,
            )
        )

        # Operator overrides
        self.crossover_method = crossover_method
        self.mutation_method = mutation_method
        self.selection_method = selection_method
        self.early_stopping = early_stopping
        self.restart_on_stagnation = restart_on_stagnation
        self.local_search_iters = local_search_iters
        self.mutation_rate_end = mutation_rate_end
        self.random_immigrants = random_immigrants
        self.duplicate_repair = duplicate_repair

        # Will be set after strategy selection
        self._strategy: str | None = None
        self._fitness_time: float | None = None

    def _measure_fitness_time(self) -> float:
        """Measure average fitness function execution time."""
        rng = np.random.default_rng(self.seed)
        lower = np.array(self.lower_bounds)
        upper = np.array(self.upper_bounds)

        # Run a few evaluations to get average time
        n_samples = 5
        times = []
        for _ in range(n_samples):
            genome = rng.uniform(lower, upper)
            start = time.perf_counter()
            _ = self.fitness_fn(genome)
            times.append(time.perf_counter() - start)

        return np.median(times)

    def _select_strategy(self) -> str:
        """Select the optimal execution strategy."""
        # Free-threaded Python: always use Rust (rayon handles parallelism)
        if is_free_threaded():
            if self.verbose:
                print("Free-threaded Python detected — using Rust/rayon parallelism")
            if self.islands > 1:
                return "rust_island"
            return "rust"

        # If user explicitly set parallel preference, respect it
        if self.parallel is True:
            if self.islands > 1:
                return "parallel_island"
            return "parallel"
        elif self.parallel is False:
            if self.islands > 1:
                return "rust_island"
            return "rust"

        # Auto-detect based on fitness cost
        self._fitness_time = self._measure_fitness_time()

        if self.verbose:
            print(f"Fitness evaluation time: {self._fitness_time * 1000:.2f}ms")

        # Decision logic
        if self.islands > 1:
            # Island model requested
            if self._fitness_time > self.PARALLEL_THRESHOLD:
                return "parallel_island"
            return "rust_island"
        else:
            # Single population
            if self._fitness_time > self.PARALLEL_THRESHOLD:
                return "parallel"
            return "rust"

    def _warn_if_options_ignored(self) -> None:
        """Warn when the selected strategy silently drops configured options."""
        ignored = [
            name
            for name, supported in OPTION_SUPPORTED_STRATEGIES.items()
            if getattr(self, name) is not None and self._strategy not in supported
        ]
        if not ignored:
            return

        details = ", ".join(
            f"{name} (applied only by: {', '.join(OPTION_SUPPORTED_STRATEGIES[name])})"
            for name in ignored
        )
        warnings.warn(
            f"The '{self._strategy}' strategy ignores these options: {details}. "
            "Select one of the strategies listed for an option to have it "
            "applied — for example islands=1 with parallel=False forces the "
            "'rust' strategy, which applies all of them.",
            UserWarning,
            stacklevel=3,
        )

    def run(self) -> GAResult:
        """Run the genetic algorithm and return the result.

        Automatically selects the optimal execution strategy based on
        fitness function cost and configuration.

        Emits a :class:`UserWarning` naming any configured option that the
        selected strategy will ignore, along with the strategies that apply
        it.

        Returns:
            GAResult with best solution, fitness history, and strategy used.
        """
        self._strategy = self._select_strategy()

        if self.verbose:
            print(f"Selected strategy: {self._strategy}")

        self._warn_if_options_ignored()

        # On free-threaded Python, configure rayon thread pool size
        if is_free_threaded() and self._strategy in ("rust", "rust_island"):
            with contextlib.suppress(ValueError):  # Thread pool already initialized
                set_num_threads(self.n_workers)

        if self._strategy == "rust":
            return self._run_rust()
        elif self._strategy == "parallel":
            return self._run_parallel()
        elif self._strategy == "rust_island":
            return self._run_rust_island()
        elif self._strategy == "parallel_island":
            return self._run_parallel_island()
        else:
            raise ValueError(f"Unknown strategy: {self._strategy}")

    def _initial_rows(self) -> list[list[float]] | None:
        if self.initial_population is None:
            return None
        return self.initial_population.tolist()

    def _run_rust(self) -> GAResult:
        """Run using Rust-based single-threaded GA."""
        ga = RustGA(
            fitness_fn=self.fitness_fn,
            genome_length=self.genome_length,
            population_size=self.population_size,
            generations=self.generations,
            mutation_rate=self.mutation_rate,
            crossover_rate=self.crossover_rate,
            elitism=self.elitism,
            tournament_size=self.tournament_size,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            seed=self.seed,
            early_stopping=self.early_stopping,
            restart_on_stagnation=self.restart_on_stagnation,
            local_search_iters=self.local_search_iters,
            mutation_rate_end=self.mutation_rate_end,
            random_immigrants=self.random_immigrants,
            duplicate_repair=self.duplicate_repair,
            initial_population=self._initial_rows(),
            capture_population=self.capture_population,
        )
        if self.crossover_method is not None:
            ga.set_crossover(self.crossover_method)
        if self.mutation_method is not None:
            ga.set_mutation(self.mutation_method)
        if self.selection_method is not None:
            ga.set_selection(self.selection_method)
        result = ga.run(self.callback)
        return GAResult(
            best_genes=np.array(result.best_genes()),
            best_fitness=result.best_fitness,
            generations=result.generations,
            fitness_history=list(result.fitness_history()),
            strategy="rust",
            final_population=result.final_population(),
        )

    def _run_parallel(self) -> GAResult:
        """Run using parallel process pool."""
        ga = ParallelGA(
            fitness_fn=self.fitness_fn,
            genome_length=self.genome_length,
            population_size=self.population_size,
            generations=self.generations,
            n_workers=self.n_workers,
            mutation_rate=self.mutation_rate,
            crossover_rate=self.crossover_rate,
            elitism=self.elitism,
            tournament_size=self.tournament_size,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            seed=self.seed,
            early_stopping=self.early_stopping,
            mutation_rate_end=self.mutation_rate_end,
            selection_method=self.selection_method,
            crossover_method=self.crossover_method,
            mutation_method=self.mutation_method,
            initial_population=self.initial_population,
            restart_on_stagnation=self.restart_on_stagnation,
            random_immigrants=self.random_immigrants,
            duplicate_repair=self.duplicate_repair,
            capture_population=self.capture_population,
        )
        result = ga.run(self.callback)
        return GAResult(
            best_genes=result.best_genes(),
            best_fitness=result.best_fitness,
            generations=result.generations,
            fitness_history=result.fitness_history,
            strategy="parallel",
            final_population=result.final_population(),
        )

    def _run_rust_island(self) -> GAResult:
        """Run using Rust-based island model."""
        island_pop = self.population_size // self.islands
        ga = RustIslandModel(
            fitness_fn=self.fitness_fn,
            genome_length=self.genome_length,
            num_islands=self.islands,
            island_population=island_pop,
            generations=self.generations,
            migration_interval=self.migration_interval,
            migration_count=self.migration_count,
            mutation_rate=self.mutation_rate,
            crossover_rate=self.crossover_rate,
            elitism=self.elitism,
            tournament_size=self.tournament_size,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            seed=self.seed,
            early_stopping=self.early_stopping,
            mutation_rate_end=self.mutation_rate_end,
            **({} if self.migration_topology is None else {"topology": self.migration_topology}),
            initial_population=self._initial_rows(),
            capture_population=self.capture_population,
        )
        if self.crossover_method is not None:
            ga.set_crossover(self.crossover_method)
        if self.mutation_method is not None:
            ga.set_mutation(self.mutation_method)
        if self.selection_method is not None:
            ga.set_selection(self.selection_method)
        result = ga.run(self.callback)
        return GAResult(
            best_genes=np.array(result.best_genes()),
            best_fitness=result.best_fitness,
            generations=result.generations,
            fitness_history=list(result.fitness_history()),
            strategy="rust_island",
            final_population=result.final_population(),
        )

    def _run_parallel_island(self) -> GAResult:
        """Run using parallel island model."""
        island_pop = self.population_size // self.islands
        ga = ParallelIslandModel(
            fitness_fn=self.fitness_fn,
            genome_length=self.genome_length,
            num_islands=self.islands,
            island_population=island_pop,
            generations=self.generations,
            migration_interval=self.migration_interval,
            migration_count=self.migration_count,
            n_workers=self.n_workers,
            mutation_rate=self.mutation_rate,
            crossover_rate=self.crossover_rate,
            elitism=self.elitism,
            tournament_size=self.tournament_size,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            seed=self.seed,
            early_stopping=self.early_stopping,
            mutation_rate_end=self.mutation_rate_end,
            selection_method=self.selection_method,
            crossover_method=self.crossover_method,
            mutation_method=self.mutation_method,
            migration_topology=self.migration_topology,
            initial_population=self.initial_population,
            capture_population=self.capture_population,
        )
        result = ga.run(self.callback)
        return GAResult(
            best_genes=result.best_genes(),
            best_fitness=result.best_fitness,
            generations=result.generations,
            fitness_history=result.fitness_history,
            strategy="parallel_island",
            final_population=result.final_population(),
        )


def minimize(
    fitness_fn: Callable[[np.ndarray], float],
    genome_length: int,
    bounds: tuple | None = None,
    **kwargs,
) -> GAResult:
    """Minimize a function using genetic algorithm.

    Convenience function that wraps GA for minimization problems.
    Automatically negates the fitness function.

    Args:
        fitness_fn: Function to minimize. Takes numpy array, returns float.
        genome_length: Number of dimensions.
        bounds: Optional bounds as (lower, upper) or ([lowers], [uppers]).
        **kwargs: Additional arguments passed to GA.

    Returns:
        GAResult with best solution. Note: best_fitness is the negated
        (maximized) value; use -result.best_fitness for the actual minimum.

    Example:
        >>> def sphere(x):
        ...     return np.sum(x**2)
        >>> result = minimize(sphere, genome_length=10, bounds=(-5, 5))
        >>> print(f"Minimum value: {-result.best_fitness}")
    """

    # Wrap fitness to negate for minimization
    def neg_fitness(x):
        return -fitness_fn(x)

    ga = GA(neg_fitness, genome_length, bounds=bounds, **kwargs)
    return ga.run()


def maximize(
    fitness_fn: Callable[[np.ndarray], float],
    genome_length: int,
    bounds: tuple | None = None,
    **kwargs,
) -> GAResult:
    """Maximize a function using genetic algorithm.

    Convenience function that wraps GA for maximization problems.

    Args:
        fitness_fn: Function to maximize. Takes numpy array, returns float.
        genome_length: Number of dimensions.
        bounds: Optional bounds as (lower, upper) or ([lowers], [uppers]).
        **kwargs: Additional arguments passed to GA.

    Returns:
        GAResult with best solution.

    Example:
        >>> def neg_sphere(x):
        ...     return -np.sum(x**2)
        >>> result = maximize(neg_sphere, genome_length=10, bounds=(-5, 5))
    """
    ga = GA(fitness_fn, genome_length, bounds=bounds, **kwargs)
    return ga.run()
