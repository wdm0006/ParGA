"""Parallel fitness evaluation using process pools.

This module provides parallel fitness evaluation for Python fitness functions
by using multiprocessing to bypass the GIL limitation.

Example:
    >>> from parga.parallel import ParallelGA
    >>> import numpy as np
    >>>
    >>> def fitness(genes):
    ...     return -np.sum(genes**2)
    >>>
    >>> ga = ParallelGA(
    ...     fitness_fn=fitness,
    ...     genome_length=10,
    ...     population_size=100,
    ...     generations=100,
    ...     n_workers=4,
    ... )
    >>> result = ga.run()
"""

from __future__ import annotations

import importlib.machinery
import math
import multiprocessing as mp
import sys
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

# Use cloudpickle for better function serialization (handles lambdas, closures)
import cloudpickle
import numpy as np

from ._validation import (
    validate_ga_config,
    validate_initial_population,
    validate_island_config,
)

_worker_fitness_fn = None

#: Improvement smaller than this counts as stagnation, matching the Rust engine.
_STAGNATION_EPSILON = 1e-12


def _decayed_mutation_rate(
    start: float, end: float | None, generation: int, generations: int
) -> float:
    """Linearly interpolate the mutation rate for ``generation``.

    Mirrors the Rust engine: ``start + (gen / generations) * (end - start)``.
    Returns ``start`` unchanged when no final rate is configured.
    """
    if end is None:
        return start
    return start + (generation / max(1, generations)) * (end - start)


_SELECTION_KINDS = (
    "tournament",
    "roulette",
    "rank",
    "random",
    "truncation",
    "stochastic_universal",
)
_CROSSOVER_KINDS = (
    "single_point",
    "two_point",
    "uniform",
    "blend",
    "simulated_binary",
    "arithmetic",
    "differential",
)
_MUTATION_KINDS = ("gaussian", "uniform", "polynomial", "spread_gaussian", "boundary")

# Default crossover for the parallel path: BLX-alpha, matching the Rust
# engine default picked by the operator sweep
# (benchmarks/results/sweep.csv, 2026-11-30). D1 provisionally pinned SBX
# here; the sweep refuted it (constraint-boundary stalls under spread
# mutation, weaker refinement on sphere/ackley).
_DEFAULT_CROSSOVER = ("blend", {"alpha": 0.5})
_DEFAULT_MUTATION = ("polynomial", {"eta": 20.0})

# Relative floor on the effective spread-scaled sigma, as a fraction of the
# bounds range (mirrors SPREAD_FLOOR in the Rust mutation path).
_SPREAD_FLOOR = 1e-6


def _effective_mutation_op(
    mutation_op: tuple[str, dict],
    population: list[np.ndarray],
    lower: list[float] | np.ndarray,
    upper: list[float] | np.ndarray,
) -> tuple[str, dict]:
    """Resolve spread-scaled mutation against the current population.

    ``spread_gaussian`` becomes a plain ``gaussian`` whose sigma factor is
    ``factor`` times the population's mean per-gene standard deviation,
    floored relative to the mean bounds range, so the step size shrinks as
    the population converges. Other operators pass through unchanged.
    """
    kind, params = mutation_op
    if kind != "spread_gaussian" or len(population) < 2:
        return mutation_op
    lower_arr = np.asarray(lower, dtype=float)
    upper_arr = np.asarray(upper, dtype=float)
    mean_range = float(np.mean(upper_arr - lower_arr))
    if mean_range <= 0.0:
        return mutation_op
    mean_std = float(np.std(np.asarray(population, dtype=float), axis=0).mean())
    sigma_factor = max(params["factor"] * mean_std, _SPREAD_FLOOR * mean_range) / mean_range
    return ("gaussian", {"sigma": sigma_factor})


def _resolve_operator(
    operator: object, family: str, kinds: tuple[str, ...]
) -> tuple[str, dict] | None:
    """Return ``(kind, params)`` for an introspectable operator, or None.

    Accepts the native ``SelectionMethod``/``CrossoverMethod``/
    ``MutationMethod`` wrappers (via their ``kind``/``params``) or a plain
    ``(kind, params)`` tuple.
    """
    if operator is None:
        return None
    if isinstance(operator, tuple):
        kind, params = operator
    else:
        try:
            kind, params = operator.kind, operator.params  # type: ignore[attr-defined]
        except AttributeError as exc:
            raise TypeError(f"{family} must expose 'kind' and 'params', got {operator!r}") from exc
    if kind not in kinds:
        raise ValueError(
            f"{family} kind {kind!r} is not supported by the process-pool "
            f"engines; supported: {', '.join(kinds)}"
        )
    return kind, dict(params)


_TOPOLOGY_KINDS = ("ring", "fully_connected", "random", "star", "ladder")


def _resolve_topology(topology: object) -> str:
    """Return the topology kind for a native wrapper or a kind string."""
    if topology is None:
        return "ring"
    kind = topology if isinstance(topology, str) else getattr(topology, "kind", None)
    if kind not in _TOPOLOGY_KINDS:
        raise ValueError(
            f"migration_topology must be one of {', '.join(_TOPOLOGY_KINDS)} "
            f"(or a MigrationTopology), got {topology!r}"
        )
    return kind


def _migration_destinations(
    kind: str, source: int, num_islands: int, rng: np.random.Generator
) -> list[int]:
    """Destination islands for one migrant sent from ``source``.

    Mirrors ``MigrationTopology::destinations``; ``random`` draws one
    destination other than the source.
    """
    if kind == "ring":
        return [(source + 1) % num_islands]
    if kind == "fully_connected":
        return [i for i in range(num_islands) if i != source]
    if kind == "star":
        return list(range(1, num_islands)) if source == 0 else [0]
    if kind == "ladder":
        dests = []
        if source > 0:
            dests.append(source - 1)
        if source < num_islands - 1:
            dests.append(source + 1)
        return dests
    dest = int(rng.integers(0, num_islands - 1))
    return [dest + 1 if dest >= source else dest]


def _select_indices(
    kind: str,
    params: dict,
    fitness: list[float] | np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick ``count`` parent indices, mirroring the Rust selection operators.

    Rank, truncation and stochastic-universal sampling treat the population
    as sorted best-first, as the Rust engine does, so ordering is derived from
    ``fitness`` here.
    """
    fit = np.asarray(fitness, dtype=float)
    n = len(fit)
    if count <= 0 or n == 0:
        return np.empty(0, dtype=int)

    order = np.argsort(-fit, kind="stable")
    sorted_fit = fit[order]

    def random_picks() -> np.ndarray:
        return rng.integers(0, n, size=count)

    if kind == "tournament":
        size = int(params["size"])
        picks = np.array(
            [
                max(rng.choice(n, size=size, replace=False), key=lambda i: sorted_fit[i])
                for _ in range(count)
            ],
            dtype=int,
        )
    elif kind == "random":
        picks = random_picks()
    elif kind == "rank":
        total_rank = n * (n + 1) // 2
        targets = rng.integers(0, total_rank, size=count)
        cumulative = np.cumsum(n - np.arange(n))
        picks = np.minimum(np.searchsorted(cumulative, targets, side="right"), n - 1)
    elif kind == "truncation":
        cutoff = min(max(math.ceil(n * params["ratio"]), 1), n)
        picks = np.arange(count) % cutoff
    elif kind in ("roulette", "stochastic_universal"):
        min_fitness = sorted_fit.min()
        offset = -min_fitness + 1.0 if min_fitness < 0.0 else 0.0
        cumulative = np.cumsum(sorted_fit + offset)
        total = cumulative[-1]
        if total <= 0.0:
            picks = random_picks()
        elif kind == "roulette":
            targets = rng.random(count) * total
            picks = np.minimum(np.searchsorted(cumulative, targets, side="left"), n - 1)
        else:
            distance = total / count
            start = rng.random() * distance
            picks = np.empty(count, dtype=int)
            idx = 0
            for i in range(count):
                pointer = start + i * distance
                while cumulative[idx] < pointer and idx + 1 < n:
                    idx += 1
                picks[i] = idx
    else:
        raise ValueError(f"unsupported selection kind {kind!r}")

    return order[picks]


def _differential_offspring(
    best: np.ndarray,
    donors: list[np.ndarray],
    f: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """DE best/1-bin trial vector: ``best + f * (r0 - r1)``.

    Donors are two distinct fresh random draws per offspring; the caller
    clips the result to bounds, as for the other crossover kinds.
    """
    n = len(donors)
    if n < 2:
        return best.copy()
    i0 = int(rng.integers(0, n))
    i1 = int(rng.integers(0, n - 1))
    if i1 >= i0:
        i1 += 1
    return best + f * (donors[i0] - donors[i1])


def _recombine(
    kind: str,
    params: dict,
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    best: np.ndarray | None = None,
    donors: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross two parents with the given real-valued operator (unclipped).

    The ``differential`` kind ignores the parents and builds each child from
    the population context instead: ``best`` (the population's fittest
    genome) plus fresh random ``donors`` rows, mirroring the Rust engine.
    """
    n = len(parent1)
    if kind == "blend":
        alpha = params["alpha"]
        diff = np.abs(parent1 - parent2)
        lower = np.minimum(parent1, parent2) - alpha * diff
        upper = np.maximum(parent1, parent2) + alpha * diff
        return rng.uniform(lower, upper), rng.uniform(lower, upper)
    if kind == "single_point":
        point = int(rng.integers(0, n + 1))
        return (
            np.concatenate([parent1[:point], parent2[point:]]),
            np.concatenate([parent2[:point], parent1[point:]]),
        )
    if kind == "two_point":
        a, b = sorted(int(v) for v in rng.integers(0, n + 1, size=2))
        inside = np.zeros(n, dtype=bool)
        inside[a:b] = True
        return np.where(inside, parent2, parent1), np.where(inside, parent1, parent2)
    if kind == "uniform":
        swap = rng.random(n) < params["probability"]
        return np.where(swap, parent2, parent1), np.where(swap, parent1, parent2)
    if kind == "simulated_binary":
        exponent = 1.0 / (params["eta"] + 1.0)
        u = rng.random(n)
        beta = np.where(u <= 0.5, (2.0 * u) ** exponent, (1.0 / (2.0 * (1.0 - u))) ** exponent)
        return (
            0.5 * ((1.0 + beta) * parent1 + (1.0 - beta) * parent2),
            0.5 * ((1.0 - beta) * parent1 + (1.0 + beta) * parent2),
        )
    if kind == "arithmetic":
        alpha = rng.random()
        return (
            alpha * parent1 + (1.0 - alpha) * parent2,
            (1.0 - alpha) * parent1 + alpha * parent2,
        )
    if kind == "differential":
        if best is None or donors is None:
            raise ValueError(
                "differential crossover requires population context (best and donors)"
            )
        f = params["f"]
        return (
            _differential_offspring(best, donors, f, rng),
            _differential_offspring(best, donors, f, rng),
        )
    raise ValueError(f"unsupported crossover kind {kind!r}")


def _mutate_genes(
    kind: str,
    params: dict,
    genes: np.ndarray,
    rate: float,
    lower: list[float] | np.ndarray,
    upper: list[float] | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutate ``genes`` per-gene at ``rate`` and clip to bounds."""
    mask = rng.random(len(genes)) < rate
    if not np.any(mask):
        return genes
    lo = np.array(lower)
    hi = np.array(upper)
    if kind == "gaussian":
        sigma = (hi - lo) * params["sigma"]
        genes[mask] += rng.normal(0, sigma[mask])
    elif kind == "uniform":
        genes[mask] = rng.uniform(lo[mask], hi[mask])
    elif kind == "boundary":
        genes[mask] = np.where(rng.random(int(mask.sum())) < 0.5, lo[mask], hi[mask])
    elif kind == "polynomial":
        span = hi - lo
        sel = np.flatnonzero(mask & (span > 0.0))
        if sel.size:
            x, low, width = genes[sel], lo[sel], span[sel]
            delta = (np.clip(x, low, hi[sel]) - low) / width
            u = rng.random(sel.size)
            power = params["eta"] + 1.0
            lower_q = (
                np.maximum(2.0 * u + (1.0 - 2.0 * u) * np.maximum(1.0 - delta, 0.0) ** power, 0.0)
                ** (1.0 / power)
                - 1.0
            )
            upper_q = 1.0 - (
                np.maximum(
                    2.0 * (1.0 - u) + 2.0 * (u - 0.5) * np.maximum(delta, 0.0) ** power,
                    0.0,
                )
                ** (1.0 / power)
            )
            genes[sel] = x + np.where(u < 0.5, lower_q, upper_q) * width
    else:
        raise ValueError(f"unsupported mutation kind {kind!r}")
    return np.clip(genes, lo, hi)


def _genome_key(genome: np.ndarray, tolerance: float | None) -> tuple:
    """Collision key for one genome under the duplicate-repair mode.

    ``tolerance=None`` is exact mode: keys collide only on identical float64
    bit patterns. A positive tolerance quantizes genes to a grid of that
    width, so near-equal genomes collide.
    """
    if tolerance is None:
        return (genome.tobytes(),)
    return tuple(np.round(np.asarray(genome) / tolerance))


def _repair_duplicate_offspring(
    population: list[np.ndarray],
    elitism: int,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    tolerance: float | None,
) -> None:
    """Replace duplicate offspring with fresh random genomes, in place.

    Mirrors the Rust engine's ``duplicate_repair``: the collision domain is
    the entire next population (elite prefix plus previously placed
    offspring), and replacement happens before evaluation, so the repair
    never costs a fitness evaluation. Offspring keep their ``None`` fitness
    slot and are evaluated exactly once, after repair.
    """
    seen: set[tuple] = set()
    for i, genome in enumerate(population):
        key = _genome_key(genome, tolerance)
        if i >= elitism and key in seen:
            # Cap attempts: a degenerate domain (bounds narrower than the
            # tolerance grid) can never produce a fresh key.
            for _ in range(64):
                fresh = rng.uniform(lower, upper)
                key = _genome_key(fresh, tolerance)
                if key not in seen:
                    population[i] = fresh
                    break
        seen.add(key)


def _validate_selection(selection: tuple[str, dict] | None, population: int) -> None:
    if selection is None:
        return
    kind, params = selection
    if kind == "tournament" and not 1 <= int(params["size"]) <= population:
        raise ValueError(
            f"selection tournament size must be between 1 and the population "
            f"size ({population})"
        )


def _can_pickle_by_reference(fitness_fn: Callable) -> bool:
    """Whether ``fitness_fn`` can be pickled by reference for workers.

    True when a fresh interpreter could import the function's top-level
    module off ``sys.path`` and land on exactly the module this function
    came from: spawned workers inherit the parent's ``sys.path`` and
    working directory, so that predicts worker importability. The check
    deliberately bypasses import-system caches (``sys.modules``): pytest's
    importlib mode, notebooks, and dynamic module tricks can make a
    module resolvable in *this* interpreter that no worker could import.
    Everything that fails the check — ``__main__``, scripts, notebooks,
    test suites whose package is not on ``sys.path`` — falls back to
    by-value serialization.
    """
    module_name = getattr(fitness_fn, "__module__", None)
    if not module_name or module_name == "__main__":
        return False
    module = sys.modules.get(module_name)
    module_file = getattr(module, "__file__", None)
    if module is None or not module_file:
        return False
    module_file = Path(module_file).resolve()
    if module_file.name == "__init__.py":
        # The function lives in a package __init__: the import root is the
        # package's parent directory.
        top_pkg_dir = module_file.parent
        top_name = top_pkg_dir.name
        top_dir = top_pkg_dir.parent
        expected = top_pkg_dir / "__init__.py"
    else:
        parts = module_name.split(".")
        top_name = parts[0]
        # Walk from the module file up to the top-level package root: for
        # ``pkg.sub.mod`` at <root>/pkg/sub/mod.py, ``import pkg`` needs
        # <root> on ``sys.path``.
        top_dir = module_file.parent
        for _ in parts[1:]:
            top_dir = top_dir.parent
        top_pkg_dir = top_dir / top_name
        expected = (
            top_pkg_dir / "__init__.py"
            if len(parts) > 1
            else top_pkg_dir.parent / (top_pkg_dir.name + ".py")
        )
    try:
        # PathFinder scans ``sys.path`` directly, without consulting
        # ``sys.modules`` — exactly what a spawned worker will do.
        spec = importlib.machinery.PathFinder.find_spec(top_name)
    except (ImportError, ValueError):
        return False
    if spec is None or not spec.origin:
        return False
    # Guard against shadowing: the module the workers will import must be
    # the one this function actually came from.
    return Path(spec.origin).resolve() == expected.resolve()


def _dumps_fitness_fn(fitness_fn: Callable) -> bytes:
    """Serialize a fitness function for use in worker processes.

    Functions from importable modules pickle *by reference*, so workers
    import the (small) defining module instead of deserializing it by
    value — that keeps worker warmup cheap. Everything else (functions
    defined in test suites, scripts, or notebooks) is serialized by value
    via cloudpickle, which requires registering the defining module so the
    workers get its code too.
    """
    if _can_pickle_by_reference(fitness_fn):
        return cloudpickle.dumps(fitness_fn)
    module_name = getattr(fitness_fn, "__module__", None)
    module = sys.modules.get(module_name) if module_name else None
    # ``__main__`` is already pickled by value by cloudpickle. Only real
    # modules with a filesystem source can be registered by value.
    if module is not None and module_name != "__main__" and hasattr(module, "__file__"):
        cloudpickle.register_pickle_by_value(module)
        try:
            return cloudpickle.dumps(fitness_fn)
        finally:
            cloudpickle.unregister_pickle_by_value(module)
    return cloudpickle.dumps(fitness_fn)


def _worker_init(fitness_fn_bytes: bytes) -> None:
    """Initialize worker process with deserialized fitness function.

    Called once per worker at pool startup via ProcessPoolExecutor initializer.
    """
    global _worker_fitness_fn
    _worker_fitness_fn = cloudpickle.loads(fitness_fn_bytes)


def _check_fitness_value(value: object) -> float:
    """Return ``value`` as a finite float or raise ``RuntimeError``.

    Matches the validation the Rust-backed engines apply to callback
    results, so the same invalid callback fails the same way whichever
    backend the :class:`~parga.ga.GA` facade selects.
    """
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("fitness function did not return a float") from exc

    if not math.isfinite(score):
        raise RuntimeError(f"fitness function returned a non-finite value: {score}")

    return score


def _evaluate_batch_worker(genomes: list) -> list[float]:
    """Worker function that evaluates a batch of genomes.

    This runs in a separate process. Uses the cached fitness function
    deserialized once at worker startup via _worker_init.
    """
    return [_check_fitness_value(_worker_fitness_fn(genome)) for genome in genomes]


def _warmup_task() -> None:
    """No-op first task that forces a worker process to spawn and initialize."""
    return None


class _LazyPool:
    """Process pool whose workers boot in the background.

    The underlying :class:`ProcessPoolExecutor` is constructed on a helper
    thread as soon as :meth:`start` is called, so the fixed cost of spawn
    startup (fresh interpreters, numpy import, fitness deserialization)
    overlaps with generation 0, which the caller evaluates in-process. No
    executor exists before ``start``, and each run creates exactly one.

    ``owned=False`` marks a pool shared by the module-level warm cache: it
    survives the end of a run so a later run with the same worker count
    reuses the already-booted workers. Once booted, pool semantics are
    identical to a plain executor: same initializer contract, batches
    submitted via :meth:`submit`.
    """

    def __init__(self, *, n_workers: int, fitness_fn_bytes: bytes, owned: bool = True):
        self._n_workers = n_workers
        self._fitness_fn_bytes = fitness_fn_bytes
        self._owned = owned
        self._lock = threading.Lock()
        self._booted = threading.Event()
        self._started = False
        self._shutdown_requested = False
        self._executor: ProcessPoolExecutor | None = None
        self._boot_error: BaseException | None = None

    def start(self) -> None:
        """Begin booting the pool on a helper thread (idempotent)."""
        with self._lock:
            if self._started:
                return
            self._started = True
        threading.Thread(target=self._boot, name="parga-pool-boot", daemon=True).start()

    def _boot(self) -> None:
        try:
            executor = ProcessPoolExecutor(
                max_workers=self._n_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_worker_init,
                initargs=(self._fitness_fn_bytes,),
            )
            with self._lock:
                if self._shutdown_requested:
                    executor.shutdown(wait=False)
                    return
                # One no-op per worker forces every process to spawn and run
                # its initializer now, while generation 0 is still evaluating
                # in-process, instead of serially at the first real batch.
                warmups = [executor.submit(_warmup_task) for _ in range(self._n_workers)]
                try:
                    for future in warmups:
                        future.result()
                except BaseException as exc:
                    self._boot_error = exc
                    executor.shutdown(wait=False)
                else:
                    self._executor = executor
        except BaseException as exc:
            self._boot_error = exc
        finally:
            self._booted.set()

    @property
    def ready(self) -> bool:
        """Whether the pool is already booted (warm reuse, no boot wait)."""
        return self._executor is not None and self._booted.is_set()

    def submit(self, fn, /, *args, **kwargs):
        """Submit a task, waiting for the background boot if it is running."""
        self._booted.wait()
        if self._boot_error is not None:
            raise self._boot_error
        executor = self._executor
        if executor is None:
            raise RuntimeError("worker pool was shut down before the first submission")
        return executor.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, force: bool = False) -> None:
        """Shut the pool down, unless it is a shared warm pool.

        Warm pools (``owned=False``) survive the end of a run so a later run
        with the same worker count can reuse them; ``force=True`` overrides
        this when the registry replaces a stale pool or cleans up.
        """
        if not self._owned and not force:
            return
        with self._lock:
            self._shutdown_requested = True
        self._booted.wait()
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=wait)

    def __enter__(self) -> _LazyPool:
        return self

    def __exit__(self, *exc_info) -> None:
        self.shutdown()


#: Warm pools kept alive across runs (``reuse_pool=True``), keyed by the
#: worker count they were created with.
_warm_pools: dict[int, _LazyPool] = {}
#: The fitness function baked into each warm pool's workers (identity check).
_warm_pool_fns: dict[int, Callable] = {}
_warm_pool_lock = threading.Lock()


def _acquire_pool(fitness_fn: Callable, n_workers: int, reuse_pool: bool) -> _LazyPool:
    """Return a lazy pool for one run, booting its workers in the background."""
    if reuse_pool:
        with _warm_pool_lock:
            cached = _warm_pools.get(n_workers)
            if cached is not None and _warm_pool_fns.get(n_workers) is fitness_fn:
                # Workers already hold this exact function; reuse them as-is.
                return cached
            if cached is not None:
                # A different function is baked into the cached workers (the
                # initializer runs once per process and cannot be re-run);
                # boot a fresh pool rather than evaluate the stale one.
                cached.shutdown(force=True)
            pool = _LazyPool(
                n_workers=n_workers,
                fitness_fn_bytes=_dumps_fitness_fn(fitness_fn),
                owned=False,
            )
            pool.start()
            _warm_pools[n_workers] = pool
            _warm_pool_fns[n_workers] = fitness_fn
            return pool
    pool = _LazyPool(
        n_workers=n_workers, fitness_fn_bytes=_dumps_fitness_fn(fitness_fn), owned=True
    )
    pool.start()
    return pool


def _shutdown_warm_pools() -> None:
    """Shut down and forget every warm pool (cleanup and test isolation)."""
    with _warm_pool_lock:
        for pool in _warm_pools.values():
            pool.shutdown(force=True)
        _warm_pools.clear()
        _warm_pool_fns.clear()


class ParallelGA:
    """Genetic Algorithm with parallel fitness evaluation using process pools.

    This class provides true parallel execution of Python fitness functions
    by using multiprocessing. Each worker process has its own Python
    interpreter, bypassing the GIL.

    Requirements:
        - Fitness function must be a pure function (no side effects)
        - Fitness function must be picklable (use cloudpickle for lambdas)
        - Fitness function should not rely on global mutable state
        - Fitness function must return a finite float (NaN and +/-inf are
          rejected with a RuntimeError)

    Args:
        fitness_fn: A callable that takes a numpy array and returns a float.
        genome_length: Length of each genome.
        population_size: Number of individuals in the population.
        generations: Number of generations to evolve.
        n_workers: Number of worker processes. Defaults to CPU count.
        mutation_rate: Probability of mutation per gene.
        crossover_rate: Probability of crossover.
        elitism: Number of elite individuals to preserve.
        lower_bounds: Lower bounds for each gene.
        upper_bounds: Upper bounds for each gene.
        seed: Random seed for reproducibility.
        chunk_size: Number of individuals per batch sent to workers.
        early_stopping: Stop once the best fitness has failed to improve for
            this many consecutive generations. None (default) runs every
            configured generation.
        mutation_rate_end: Final mutation rate. When set, the rate is
            linearly interpolated from ``mutation_rate`` to this value over
            the configured generations. None (default) keeps the rate fixed.
        selection_method: Optional ``SelectionMethod`` replacing tournament
            selection. None (default) uses tournament selection of
            ``tournament_size``.
        crossover_method: Optional ``CrossoverMethod`` replacing simulated
            binary crossover (eta 20.0).
        mutation_method: Optional ``MutationMethod`` replacing polynomial
            mutation (eta 20.0).
        restart_on_stagnation: Re-randomize every non-elite individual each
            time this many consecutive generations pass without improvement.
            When set, ``early_stopping`` is ignored (as in the Rust engine).
        random_immigrants: Replace this many of the worst individuals with
            fresh random ones every generation. 0 is a no-op.
        reuse_pool: Keep the worker pool alive after ``run()`` in a
            module-level cache keyed by worker count, so a later run with
            the same worker count and the same fitness function reuses the
            already-booted workers instead of paying spawn startup again.
            Off by default: each run then boots and tears down its own pool.
    """

    def __init__(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        genome_length: int,
        population_size: int = 100,
        generations: int = 100,
        n_workers: int | None = None,
        mutation_rate: float = 0.01,
        crossover_rate: float = 0.8,
        elitism: int = 2,
        tournament_size: int = 3,
        lower_bounds: list[float] | None = None,
        upper_bounds: list[float] | None = None,
        seed: int | None = None,
        chunk_size: int | None = None,
        early_stopping: int | None = None,
        mutation_rate_end: float | None = None,
        selection_method: object | None = None,
        crossover_method: object | None = None,
        mutation_method: object | None = None,
        initial_population: object | None = None,
        restart_on_stagnation: int | None = None,
        random_immigrants: int | None = None,
        duplicate_repair: float | str | None = None,
        capture_population: bool = False,
        reuse_pool: bool = False,
    ):
        self.capture_population = bool(capture_population)
        warnings.warn(
            "ParallelGA is deprecated. Use GA() instead — on free-threaded "
            "Python (3.13t+) it automatically uses Rust/rayon parallelism, "
            "and on GIL Python it falls back to ProcessPoolExecutor.",
            DeprecationWarning,
            stacklevel=2,
        )

        self.fitness_fn = fitness_fn
        self.genome_length = genome_length
        self.population_size = population_size
        self.generations = generations
        self.n_workers = n_workers or mp.cpu_count()
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.tournament_size = tournament_size
        self.lower_bounds = lower_bounds if lower_bounds is not None else [-10.0] * genome_length
        self.upper_bounds = upper_bounds if upper_bounds is not None else [10.0] * genome_length
        self.seed = seed
        self.chunk_size = chunk_size or max(1, population_size // (self.n_workers * 2))
        self.early_stopping = early_stopping
        self.mutation_rate_end = mutation_rate_end
        self.restart_on_stagnation = restart_on_stagnation
        self.random_immigrants = random_immigrants
        # "exact" repairs on identical float64 bit patterns (tolerance None);
        # a float repairs on genes quantized to that grid width.
        self.duplicate_repair = duplicate_repair
        self._repair_enabled = duplicate_repair is not None and duplicate_repair != "off"
        self._repair_tolerance: float | None = (
            None
            if duplicate_repair == "exact"
            else float(duplicate_repair)
            if self._repair_enabled
            else None
        )
        self.reuse_pool = bool(reuse_pool)
        self._selection_op = _resolve_operator(
            selection_method, "selection_method", _SELECTION_KINDS
        )
        self._crossover_op = (
            _resolve_operator(crossover_method, "crossover_method", _CROSSOVER_KINDS)
            or _DEFAULT_CROSSOVER
        )
        self._mutation_op = (
            _resolve_operator(mutation_method, "mutation_method", _MUTATION_KINDS)
            or _DEFAULT_MUTATION
        )

        validate_ga_config(
            genome_length=genome_length,
            population_size=population_size,
            elitism=elitism,
            tournament_size=tournament_size,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            mutation_rate_end=mutation_rate_end,
            early_stopping=early_stopping,
            restart_on_stagnation=restart_on_stagnation,
            random_immigrants=random_immigrants,
            duplicate_repair=duplicate_repair,
        )
        _validate_selection(self._selection_op, population_size)
        self._initial_population = (
            None
            if initial_population is None
            else validate_initial_population(
                initial_population,
                genome_length=genome_length,
                population_size=population_size,
                lower_bounds=self.lower_bounds,
                upper_bounds=self.upper_bounds,
            )
        )

    def _replace_with_random(
        self,
        population: list[np.ndarray],
        fitness: list[float],
        indices: np.ndarray,
        pool: _LazyPool,
        rng: np.random.Generator,
    ) -> tuple[list[np.ndarray], list[float]]:
        """Replace ``indices`` with fresh random genomes and evaluate them."""
        lower = np.array(self.lower_bounds)
        upper = np.array(self.upper_bounds)
        population = list(population)
        new_fitness: list[float | None] = list(fitness)
        for i in indices:
            population[i] = rng.uniform(lower, upper)
            new_fitness[i] = None
        return population, self._evaluate_parallel(population, pool, existing_fitness=new_fitness)

    def _create_random_population(self, rng: np.random.Generator) -> list[np.ndarray]:
        """Create initial random population."""
        lower = np.array(self.lower_bounds)
        upper = np.array(self.upper_bounds)
        return [rng.uniform(lower, upper) for _ in range(self.population_size)]

    def _evaluate_parallel(
        self,
        population: list[np.ndarray],
        pool: _LazyPool,
        existing_fitness: list[float | None] | None = None,
    ) -> list[float]:
        """Evaluate fitness for individuals in parallel.

        Args:
            population: List of genomes to evaluate.
            pool: Lazy worker pool with pre-initialized workers.
            existing_fitness: Optional list parallel to population. Entries
                that are not None are carried forward (e.g. elites); only
                None entries are sent to workers for evaluation.
        """
        if existing_fitness is not None:
            # Only evaluate individuals without fitness (offspring)
            indices_to_eval = [i for i, f in enumerate(existing_fitness) if f is None]
            if not indices_to_eval:
                return existing_fitness  # All have fitness already

            genomes_to_eval = [population[i] for i in indices_to_eval]
        else:
            indices_to_eval = None
            genomes_to_eval = population

        # Create batches of genomes only (no function bytes)
        batches = []
        for i in range(0, len(genomes_to_eval), self.chunk_size):
            batches.append(genomes_to_eval[i : i + self.chunk_size])

        # Submit batches to workers
        futures = [pool.submit(_evaluate_batch_worker, batch) for batch in batches]

        # Collect results
        evaluated_fitness = []
        for future in futures:
            evaluated_fitness.extend(future.result())

        if existing_fitness is not None:
            # Merge evaluated results back into full fitness list
            result = list(existing_fitness)
            for idx, fit in zip(indices_to_eval, evaluated_fitness):
                result[idx] = fit
            return result

        return evaluated_fitness

    def _tournament_select(
        self,
        population: list[np.ndarray],
        fitness: list[float],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Select an individual using tournament selection."""
        indices = rng.choice(len(population), size=self.tournament_size, replace=False)
        best_idx = max(indices, key=lambda i: fitness[i])
        return population[best_idx].copy()

    def _crossover(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray,
        rng: np.random.Generator,
        best: np.ndarray | None = None,
        donors: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cross two parents with the configured operator (BLX-alpha by default)."""
        if rng.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()

        child1, child2 = _recombine(*self._crossover_op, parent1, parent2, rng, best, donors)

        child1 = np.clip(child1, self.lower_bounds, self.upper_bounds)
        child2 = np.clip(child2, self.lower_bounds, self.upper_bounds)

        return child1, child2

    def _mutate(
        self,
        individual: np.ndarray,
        rng: np.random.Generator,
        mutation_rate: float | None = None,
        mutation_op: tuple[str, dict] | None = None,
    ) -> np.ndarray:
        """Mutate at ``mutation_rate`` (defaults to the configured rate)."""
        rate = self.mutation_rate if mutation_rate is None else mutation_rate
        op = self._mutation_op if mutation_op is None else mutation_op
        return _mutate_genes(*op, individual, rate, self.lower_bounds, self.upper_bounds, rng)

    def run(
        self,
        callback: Callable[[int, float, np.ndarray], bool | None] | None = None,
    ) -> ParallelGAResult:
        """Run the genetic algorithm with parallel fitness evaluation.

        Honors ``early_stopping`` and ``mutation_rate_end`` with the same
        semantics as the Rust engine. The returned ``generations`` is the
        number of generations actually evolved, which is lower than the
        configured count when early stopping fires.

        Args:
            callback: Optional ``callback(generation, best_fitness,
                best_genes)`` invoked after each evolved generation (counting
                from 1). Returning a truthy value stops the run.

        Returns:
            ParallelGAResult with the best solution found.
        """
        rng = np.random.default_rng(self.seed)

        # Initialize population
        population = self._create_random_population(rng)
        if self._initial_population is not None:
            for i, genes in enumerate(self._initial_population):
                population[i] = genes.copy()
        fitness_history = []
        best_individual = None
        best_fitness = float("-inf")

        # Acquire the worker pool: booting in the background while generation
        # 0 evaluates in-process. No executor is constructed before this.
        pool = _acquire_pool(self.fitness_fn, self.n_workers, self.reuse_pool)
        self._pool = pool

        with pool:
            if pool.ready:
                # Warm-pool reuse: workers are already booted, so generation
                # 0 goes straight to them.
                fitness = self._evaluate_parallel(population, pool)
            else:
                fitness = [_check_fitness_value(self.fitness_fn(genome)) for genome in population]

            # Track best
            for i, f in enumerate(fitness):
                if f > best_fitness:
                    best_fitness = f
                    best_individual = population[i].copy()
            fitness_history.append(best_fitness)

            # Evolution loop
            stagnation_count = 0
            best_so_far = float("-inf")
            generations_evolved = 0
            for gen in range(self.generations):
                mutation_rate = _decayed_mutation_rate(
                    self.mutation_rate, self.mutation_rate_end, gen, self.generations
                )

                # Partial sort: only need top-k elites, not full sort
                if self.elitism > 0 and self.elitism < len(fitness):
                    fitness_arr = np.array(fitness)
                    # argpartition gives indices such that the top-k are in
                    # the first k positions (unordered among themselves)
                    elite_indices = np.argpartition(-fitness_arr, self.elitism)[: self.elitism]
                else:
                    elite_indices = list(range(self.elitism))

                # Create new population and track which have known fitness
                new_population = []
                new_fitness: list[float | None] = []

                # Elitism: keep best individuals with their fitness
                for i in elite_indices:
                    new_population.append(population[i].copy())
                    new_fitness.append(fitness[i])

                # Generate offspring (fitness unknown = None)
                needed = self.population_size - len(new_population)
                effective_mutation_op = _effective_mutation_op(
                    self._mutation_op, population, self.lower_bounds, self.upper_bounds
                )
                picks = (
                    iter(_select_indices(*self._selection_op, fitness, needed + needed % 2, rng))
                    if self._selection_op is not None
                    else None
                )
                while len(new_population) < self.population_size:
                    if picks is None:
                        parent1 = self._tournament_select(population, fitness, rng)
                        parent2 = self._tournament_select(population, fitness, rng)
                    else:
                        parent1 = population[next(picks)].copy()
                        parent2 = population[next(picks)].copy()

                    child1, child2 = self._crossover(
                        parent1,
                        parent2,
                        rng,
                        best=population[int(np.argmax(fitness))],
                        donors=population,
                    )

                    child1 = self._mutate(child1, rng, mutation_rate, effective_mutation_op)
                    child2 = self._mutate(child2, rng, mutation_rate, effective_mutation_op)

                    new_population.append(child1)
                    new_fitness.append(None)
                    if len(new_population) < self.population_size:
                        new_population.append(child2)
                        new_fitness.append(None)

                # Duplicate repair (opt-in): swap collisions for fresh random
                # genomes before evaluation, so the repair costs zero fitness
                # evaluations. NumPy parity of the Rust engine's step.
                if self._repair_enabled:
                    _repair_duplicate_offspring(
                        new_population,
                        self.elitism,
                        np.array(self.lower_bounds),
                        np.array(self.upper_bounds),
                        rng,
                        self._repair_tolerance,
                    )

                population = new_population

                # Evaluate only offspring (elites keep their fitness)
                fitness = self._evaluate_parallel(population, pool, existing_fitness=new_fitness)

                if self.random_immigrants:
                    order = np.argsort(-np.array(fitness), kind="stable")
                    population, fitness = self._replace_with_random(
                        population,
                        fitness,
                        order[self.population_size - self.random_immigrants :],
                        pool,
                        rng,
                    )

                # Track best
                for i, f in enumerate(fitness):
                    if f > best_fitness:
                        best_fitness = f
                        best_individual = population[i].copy()
                generations_evolved = gen + 1

                if best_fitness > best_so_far + _STAGNATION_EPSILON:
                    best_so_far = best_fitness
                    stagnation_count = 0
                else:
                    stagnation_count += 1

                patience = self.restart_on_stagnation
                if (
                    patience is not None
                    and stagnation_count % patience == 0
                    and (stagnation_count >= patience)
                ):
                    order = np.argsort(-np.array(fitness), kind="stable")
                    population, fitness = self._replace_with_random(
                        population, fitness, order[self.elitism :], pool, rng
                    )
                    for i, f in enumerate(fitness):
                        if f > best_fitness:
                            best_fitness = f
                            best_individual = population[i].copy()
                fitness_history.append(best_fitness)

                if callback is not None and callback(
                    generations_evolved, best_fitness, best_individual.copy()
                ):
                    break

                if (
                    self.restart_on_stagnation is None
                    and self.early_stopping is not None
                    and stagnation_count >= self.early_stopping
                ):
                    break

        return ParallelGAResult(
            best_genes=best_individual,
            best_fitness=best_fitness,
            generations=generations_evolved,
            fitness_history=fitness_history,
            final_population=(
                np.array(population, dtype=np.float64) if self.capture_population else None
            ),
        )


class ParallelGAResult:
    """Result from parallel genetic algorithm run."""

    def __init__(
        self,
        best_genes: np.ndarray,
        best_fitness: float,
        generations: int,
        fitness_history: list[float],
        final_population: np.ndarray | None = None,
    ):
        self._best_genes = best_genes
        self.best_fitness = best_fitness
        self.generations = generations
        self.fitness_history = fitness_history
        self._final_population = final_population

    def final_population(self) -> np.ndarray | None:
        """Return a copy of the captured final population, or ``None``."""
        if self._final_population is None:
            return None
        return self._final_population.copy()

    def best_genes(self) -> np.ndarray:
        """Return the best genome found."""
        return self._best_genes.copy()

    def __repr__(self) -> str:
        """Return string representation of result."""
        return (
            f"ParallelGAResult(best_fitness={self.best_fitness:.6f}, "
            f"generations={self.generations})"
        )


class ParallelIslandModel:
    """Island model with parallel fitness evaluation.

    Each island evolves independently with periodic migration between islands.
    Fitness evaluation uses process pools for true parallelism.

    Args:
        fitness_fn: A callable that takes a numpy array and returns a float.
        genome_length: Length of each genome.
        num_islands: Number of islands.
        island_population: Population size per island.
        generations: Total generations to evolve.
        migration_interval: Generations between migrations.
        migration_count: Number of individuals to migrate.
        n_workers: Number of worker processes for fitness evaluation.
        early_stopping: Stop once the global best fitness has failed to
            improve for this many consecutive generations. None (default)
            runs every configured generation.
        mutation_rate_end: Final mutation rate. When set, the rate is
            linearly interpolated from ``mutation_rate`` to this value over
            the configured generations. None (default) keeps the rate fixed.
        selection_method: Optional ``SelectionMethod`` replacing tournament
            selection (within each island).
        crossover_method: Optional ``CrossoverMethod`` replacing simulated
            binary crossover.
        mutation_method: Optional ``MutationMethod`` replacing polynomial
            mutation.
        reuse_pool: Keep the worker pool alive after ``run()`` in a
            module-level cache keyed by worker count, so a later run with
            the same worker count and the same fitness function reuses the
            already-booted workers instead of paying spawn startup again.
            Off by default: each run then boots and tears down its own pool.
        **kwargs: Additional arguments passed to each island's GA.
    """

    def __init__(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        genome_length: int,
        num_islands: int = 4,
        island_population: int = 50,
        generations: int = 100,
        migration_interval: int = 10,
        migration_count: int = 5,
        n_workers: int | None = None,
        mutation_rate: float = 0.01,
        crossover_rate: float = 0.8,
        elitism: int = 2,
        tournament_size: int = 3,
        lower_bounds: list[float] | None = None,
        upper_bounds: list[float] | None = None,
        seed: int | None = None,
        early_stopping: int | None = None,
        mutation_rate_end: float | None = None,
        selection_method: object | None = None,
        crossover_method: object | None = None,
        mutation_method: object | None = None,
        migration_topology: object | None = None,
        initial_population: object | None = None,
        capture_population: bool = False,
        reuse_pool: bool = False,
    ):
        self.capture_population = bool(capture_population)
        warnings.warn(
            "ParallelIslandModel is deprecated. Use GA(islands=N) instead — "
            "on free-threaded Python (3.13t+) it automatically uses Rust/rayon "
            "parallelism, and on GIL Python it falls back to ProcessPoolExecutor.",
            DeprecationWarning,
            stacklevel=2,
        )

        self.fitness_fn = fitness_fn
        self.genome_length = genome_length
        self.num_islands = num_islands
        self.island_population = island_population
        self.generations = generations
        self.migration_interval = migration_interval
        self.migration_count = migration_count
        self.n_workers = n_workers or mp.cpu_count()
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.tournament_size = tournament_size
        self.lower_bounds = lower_bounds if lower_bounds is not None else [-10.0] * genome_length
        self.upper_bounds = upper_bounds if upper_bounds is not None else [10.0] * genome_length
        self.seed = seed
        self.early_stopping = early_stopping
        self.mutation_rate_end = mutation_rate_end
        self.reuse_pool = bool(reuse_pool)
        self._topology = _resolve_topology(migration_topology)
        self._selection_op = _resolve_operator(
            selection_method, "selection_method", _SELECTION_KINDS
        )
        self._crossover_op = (
            _resolve_operator(crossover_method, "crossover_method", _CROSSOVER_KINDS)
            or _DEFAULT_CROSSOVER
        )
        self._mutation_op = (
            _resolve_operator(mutation_method, "mutation_method", _MUTATION_KINDS)
            or _DEFAULT_MUTATION
        )

        validate_island_config(
            genome_length=genome_length,
            num_islands=num_islands,
            island_population=island_population,
            migration_interval=migration_interval,
            migration_count=migration_count,
            elitism=elitism,
            tournament_size=tournament_size,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            mutation_rate_end=mutation_rate_end,
            early_stopping=early_stopping,
        )
        _validate_selection(self._selection_op, island_population)
        self._initial_population = (
            None
            if initial_population is None
            else validate_initial_population(
                initial_population,
                genome_length=genome_length,
                population_size=num_islands * island_population,
                lower_bounds=self.lower_bounds,
                upper_bounds=self.upper_bounds,
            )
        )

    def run(
        self,
        callback: Callable[[int, float, np.ndarray], bool | None] | None = None,
    ) -> ParallelGAResult:
        """Run the island model with parallel fitness evaluation.

        Honors ``early_stopping`` and ``mutation_rate_end`` with the same
        semantics as the Rust engine. The returned ``generations`` is the
        number of generations actually evolved.

        Args:
            callback: Optional ``callback(generation, best_fitness,
                best_genes)`` invoked after each evolved generation (counting
                from 1). Returning a truthy value stops the run.
        """
        rng = np.random.default_rng(self.seed)
        migration_rng = np.random.default_rng(None if self.seed is None else [self.seed, 1])

        # Initialize islands (each is a list of individuals)
        islands = []
        island_fitness = []
        lower = np.array(self.lower_bounds)
        upper = np.array(self.upper_bounds)

        for _ in range(self.num_islands):
            island = [rng.uniform(lower, upper) for _ in range(self.island_population)]
            islands.append(island)
            island_fitness.append([0.0] * self.island_population)
        if self._initial_population is not None:
            for i, genes in enumerate(self._initial_population):
                islands[i % self.num_islands][i // self.num_islands] = genes.copy()

        best_individual = None
        best_fitness = float("-inf")
        fitness_history = []

        # Acquire the worker pool: booting in the background while the
        # initial populations evaluate in-process.
        pool = _acquire_pool(self.fitness_fn, self.n_workers, self.reuse_pool)
        self._pool = pool

        with pool:
            # Evaluate initial populations - batch all islands together
            all_individuals = []
            island_sizes = []
            for island in islands:
                all_individuals.extend(island)
                island_sizes.append(len(island))

            if pool.ready:
                # Warm-pool reuse: workers are already booted, so the
                # initial populations go straight to them.
                batch_size = max(1, len(all_individuals) // (self.n_workers * 2))
                futures = [
                    pool.submit(_evaluate_batch_worker, all_individuals[i : i + batch_size])
                    for i in range(0, len(all_individuals), batch_size)
                ]
                all_fitness_values = []
                for future in futures:
                    all_fitness_values.extend(future.result())
            else:
                all_fitness_values = [
                    _check_fitness_value(self.fitness_fn(genome)) for genome in all_individuals
                ]

            offset = 0
            for i, size in enumerate(island_sizes):
                island_fitness[i] = all_fitness_values[offset : offset + size]
                offset += size

            # Track best
            for island, fitness in zip(islands, island_fitness):
                for j, f in enumerate(fitness):
                    if f > best_fitness:
                        best_fitness = f
                        best_individual = island[j].copy()
            fitness_history.append(best_fitness)

            # Evolution loop
            stagnation_count = 0
            best_so_far = float("-inf")
            generations_evolved = 0
            for gen in range(self.generations):
                mutation_rate = _decayed_mutation_rate(
                    self.mutation_rate, self.mutation_rate_end, gen, self.generations
                )

                # Track which individuals are new (need evaluation)
                all_new_fitness: list[float | None] = []

                # Evolve each island for one generation
                for island_idx in range(self.num_islands):
                    island = islands[island_idx]
                    fitness = island_fitness[island_idx]

                    # Partial sort: only need top-k elites
                    if self.elitism > 0 and self.elitism < len(fitness):
                        fitness_arr = np.array(fitness)
                        elite_indices = np.argpartition(-fitness_arr, self.elitism)[: self.elitism]
                    else:
                        elite_indices = list(range(self.elitism))

                    # Create new population
                    new_island = []
                    new_island_fitness: list[float | None] = []

                    # Elitism: keep best with their fitness
                    for i in elite_indices:
                        new_island.append(island[i].copy())
                        new_island_fitness.append(fitness[i])

                    # Generate offspring
                    needed = self.island_population - len(new_island)
                    effective_mutation_op = _effective_mutation_op(
                        self._mutation_op, island, self.lower_bounds, self.upper_bounds
                    )
                    picks = (
                        iter(
                            _select_indices(*self._selection_op, fitness, needed + needed % 2, rng)
                        )
                        if self._selection_op is not None
                        else None
                    )
                    while len(new_island) < self.island_population:
                        if picks is None:
                            # Tournament selection
                            indices1 = rng.choice(
                                len(island), size=self.tournament_size, replace=False
                            )
                            indices2 = rng.choice(
                                len(island), size=self.tournament_size, replace=False
                            )
                            p1_idx = max(indices1, key=lambda i: fitness[i])
                            p2_idx = max(indices2, key=lambda i: fitness[i])
                        else:
                            p1_idx = next(picks)
                            p2_idx = next(picks)

                        parent1 = island[p1_idx]
                        parent2 = island[p2_idx]

                        if rng.random() < self.crossover_rate:
                            child1, child2 = _recombine(
                                *self._crossover_op,
                                parent1,
                                parent2,
                                rng,
                                best=island[int(np.argmax(fitness))],
                                donors=island,
                            )
                            child1 = np.clip(child1, self.lower_bounds, self.upper_bounds)
                            child2 = np.clip(child2, self.lower_bounds, self.upper_bounds)
                        else:
                            child1 = parent1.copy()
                            child2 = parent2.copy()

                        child1 = _mutate_genes(
                            *effective_mutation_op,
                            child1,
                            mutation_rate,
                            self.lower_bounds,
                            self.upper_bounds,
                            rng,
                        )
                        child2 = _mutate_genes(
                            *effective_mutation_op,
                            child2,
                            mutation_rate,
                            self.lower_bounds,
                            self.upper_bounds,
                            rng,
                        )

                        new_island.append(child1)
                        new_island_fitness.append(None)
                        if len(new_island) < self.island_population:
                            new_island.append(child2)
                            new_island_fitness.append(None)

                    islands[island_idx] = new_island
                    all_new_fitness.extend(new_island_fitness)

                # Collect all individuals for batch evaluation
                all_individuals = []
                for island in islands:
                    all_individuals.extend(island)

                # Only evaluate individuals without fitness (offspring)
                indices_to_eval = [i for i, f in enumerate(all_new_fitness) if f is None]
                if indices_to_eval:
                    genomes_to_eval = [all_individuals[i] for i in indices_to_eval]
                    chunk_size = max(1, len(genomes_to_eval) // (self.n_workers * 2))
                    batches = []
                    for i in range(0, len(genomes_to_eval), chunk_size):
                        batches.append(genomes_to_eval[i : i + chunk_size])

                    futures = [pool.submit(_evaluate_batch_worker, batch) for batch in batches]
                    evaluated = []
                    for future in futures:
                        evaluated.extend(future.result())

                    for idx, fit in zip(indices_to_eval, evaluated):
                        all_new_fitness[idx] = fit

                # Distribute fitness back to islands
                offset = 0
                for i, island in enumerate(islands):
                    size = len(island)
                    island_fitness[i] = all_new_fitness[offset : offset + size]
                    offset += size

                # Migration
                if (gen + 1) % self.migration_interval == 0:
                    migrants = []
                    for i in range(self.num_islands):
                        # Get best individuals to migrate
                        fitness_arr = np.array(island_fitness[i])
                        mc = min(self.migration_count, len(fitness_arr))
                        if mc < len(fitness_arr):
                            best_indices = np.argpartition(-fitness_arr, mc)[:mc]
                        else:
                            best_indices = np.argsort(-fitness_arr)[:mc]
                        migrants.append(
                            [(islands[i][j].copy(), island_fitness[i][j]) for j in best_indices]
                        )

                    # Send migrants along the topology's edges
                    for i in range(self.num_islands):
                        for migrant, migrant_fitness in migrants[i]:
                            for dest in _migration_destinations(
                                self._topology, i, self.num_islands, migration_rng
                            ):
                                # Replace worst individuals, carrying the migrant's
                                # real fitness across (fitness is genome-intrinsic).
                                worst_idx = np.argmin(island_fitness[dest])
                                islands[dest][worst_idx] = migrant
                                island_fitness[dest][worst_idx] = migrant_fitness

                # Track best
                for island, fitness in zip(islands, island_fitness):
                    for j, f in enumerate(fitness):
                        if f > best_fitness:
                            best_fitness = f
                            best_individual = island[j].copy()
                fitness_history.append(best_fitness)
                generations_evolved = gen + 1

                if best_fitness > best_so_far + _STAGNATION_EPSILON:
                    best_so_far = best_fitness
                    stagnation_count = 0
                else:
                    stagnation_count += 1

                if callback is not None and callback(
                    generations_evolved, best_fitness, best_individual.copy()
                ):
                    break

                if self.early_stopping is not None and stagnation_count >= self.early_stopping:
                    break

        return ParallelGAResult(
            best_genes=best_individual,
            best_fitness=best_fitness,
            generations=generations_evolved,
            fitness_history=fitness_history,
            final_population=(
                np.array([genome for island in islands for genome in island], dtype=np.float64)
                if self.capture_population
                else None
            ),
        )
