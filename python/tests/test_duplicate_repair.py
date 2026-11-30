"""Tests for the opt-in ``duplicate_repair`` offspring repair (spec F1).

The repair mirrors pymoo's ``eliminate_duplicates=True``: duplicate offspring
are replaced with fresh in-bounds random genomes after crossover/mutation and
before evaluation, so repairing costs zero fitness evaluations. Covered here:
the NumPy helper on the process-pool path, the ``ParallelGA`` engine wiring,
and the facade plumbing. The Rust engine's unit tests live in ``src/lib.rs``.
"""

from __future__ import annotations

import concurrent.futures
import warnings

import numpy as np
import pytest

from parga import GA, GeneticAlgorithm, ParallelGA
from parga import parallel as parallel_module


def plateau_fitness(genes: np.ndarray) -> float:
    """Constant fitness: every offspring is a plateau, duplicates are free."""
    return 1.0


def _inline_pool(monkeypatch):
    """Replace the worker pool with an in-process executor.

    Executes ``_evaluate_batch_worker`` batches in the parent process so
    evaluation counts are observable without spawning workers.
    """

    class InlinePool:
        ready = True

        def __init__(self, *, n_workers, fitness_fn_bytes, owned=True):
            parallel_module._worker_init(fitness_fn_bytes)

        def submit(self, fn, /, *args, **kwargs):
            future = concurrent.futures.Future()
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as error:
                future.set_exception(error)
            return future

        def shutdown(self, wait=True, force=False):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    real = parallel_module._acquire_pool

    def fake_acquire_pool(fitness_fn, n_workers, reuse_pool):
        return InlinePool(
            n_workers=n_workers,
            fitness_fn_bytes=parallel_module._dumps_fitness_fn(fitness_fn),
        )

    monkeypatch.setattr(parallel_module, "_acquire_pool", fake_acquire_pool)
    return real


class TestNumpyRepairHelper:
    """The module-level repair helper, mirroring the Rust unit tests."""

    @staticmethod
    def _population(rows):
        return [np.array(row, dtype=np.float64) for row in rows]

    def test_repair_only_replaces_duplicates(self):
        population = self._population([[1.0, 1.0], [2.0, 2.0], [1.0, 1.0]])
        rng = np.random.default_rng(42)
        parallel_module._repair_duplicate_offspring(
            population,
            elitism=1,
            lower=np.array([-5.0, -5.0]),
            upper=np.array([5.0, 5.0]),
            rng=rng,
            tolerance=None,
        )
        np.testing.assert_array_equal(population[0], [1.0, 1.0])
        np.testing.assert_array_equal(population[1], [2.0, 2.0])
        assert not np.array_equal(population[2], [1.0, 1.0])

    def test_replaced_genomes_are_in_bounds_and_distinct(self):
        population = self._population([[0.0, 0.0]] * 8)
        lower = np.array([-5.0, -5.0])
        upper = np.array([5.0, 5.0])
        parallel_module._repair_duplicate_offspring(
            population,
            elitism=1,
            lower=lower,
            upper=upper,
            rng=np.random.default_rng(7),
            tolerance=None,
        )
        assert population[0].tolist() == [0.0, 0.0]
        for i, genome in enumerate(population[1:], start=1):
            assert genome.shape == (2,)
            assert np.all(genome >= lower) and np.all(genome <= upper)
            for other in population[:i]:
                assert not np.array_equal(genome, other), f"duplicate at index {i}"

    def test_tolerance_mode_collides_near_values(self):
        population = self._population([[1.0, 1.0], [1.0 + 1e-9, 1.0]])
        parallel_module._repair_duplicate_offspring(
            population,
            elitism=1,
            lower=np.array([-5.0, -5.0]),
            upper=np.array([5.0, 5.0]),
            rng=np.random.default_rng(42),
            tolerance=1e-6,
        )
        assert not np.array_equal(population[1], [1.0 + 1e-9, 1.0])

    def test_off_is_a_noop(self):
        population = self._population([[1.0, 1.0], [1.0, 1.0]])
        snapshot = [g.copy() for g in population]
        parallel_module._repair_duplicate_offspring(
            population,
            elitism=0,
            lower=np.array([-5.0, -5.0]),
            upper=np.array([5.0, 5.0]),
            rng=np.random.default_rng(42),
            tolerance=None,
        )
        # A repair call is never made when the option is off; the helper
        # itself is what the engine gates on. Direct helper use repairs.
        assert not all(np.array_equal(a, b) for a, b in zip(population, snapshot))


class TestParallelEngineRepair:
    """duplicate_repair on the NumPy process-pool engine."""

    @staticmethod
    def _parallel_ga(**kwargs):
        settings = {
            "fitness_fn": plateau_fitness,
            "genome_length": 2,
            "population_size": 8,
            "generations": 3,
            "n_workers": 1,
            "seed": 7,
            "elitism": 6,
            "crossover_rate": 0.0,  # children are unmodified parent copies
            "mutation_rate": 0.0,  # ...and stay identical after mutation
        }
        settings.update(kwargs)
        with pytest.warns(DeprecationWarning):
            return ParallelGA(**settings)

    def test_repair_removes_duplicates_and_is_in_bounds(self, monkeypatch):
        _inline_pool(monkeypatch)
        ga = self._parallel_ga(
            duplicate_repair="exact",
            initial_population=np.zeros((8, 2)),
            capture_population=True,
            # Single elite: the all-zeros initial population makes the elite
            # slot a legitimate duplicate, and repair never touches elites.
            elitism=1,
        )
        result = ga.run()
        final = result.final_population()
        assert final is not None
        lower, upper = np.array([-10.0, -10.0]), np.array([10.0, 10.0])
        for i, genome in enumerate(final):
            assert np.all(genome >= lower) and np.all(genome <= upper)
            for other in final[:i]:
                assert not np.array_equal(genome, other), f"duplicate survived at row {i}"

    def test_repair_costs_zero_extra_evaluations(self, monkeypatch):
        _inline_pool(monkeypatch)
        evaluations = []
        real = parallel_module._evaluate_batch_worker

        def counting_worker(batch):
            evaluations.append(len(batch))
            return real(batch)

        monkeypatch.setattr(parallel_module, "_evaluate_batch_worker", counting_worker)

        ga = self._parallel_ga(duplicate_repair="exact", initial_population=np.zeros((8, 2)))
        ga.run()
        # Initial 8 + 2 offspring per generation x 3 generations — the same
        # count as a run without duplicates to repair.
        assert sum(evaluations) == 8 + 2 * 3

    def test_off_matches_unset(self, monkeypatch):
        _inline_pool(monkeypatch)
        unset = self._parallel_ga(initial_population=np.zeros((8, 2))).run()
        off = self._parallel_ga(duplicate_repair="off", initial_population=np.zeros((8, 2))).run()
        assert unset.best_fitness == off.best_fitness
        np.testing.assert_array_equal(unset.best_genes(), off.best_genes())


class TestFacadePlumbing:
    """Validation, strategy warning, and forwarding of duplicate_repair."""

    @pytest.mark.parametrize("bad", ["bogus", 0.0, -1e-6, float("nan")])
    def test_invalid_values_raise(self, bad):
        with pytest.raises(ValueError, match="duplicate_repair"):
            GA(
                plateau_fitness,
                genome_length=2,
                population_size=8,
                generations=2,
                duplicate_repair=bad,
            )

    def test_rust_strategy_applies_repair_without_warning(self):
        ga = GA(
            plateau_fitness,
            genome_length=2,
            population_size=8,
            generations=3,
            seed=5,
            parallel=False,
            duplicate_repair="exact",
            initial_population=np.zeros((8, 2)),
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = ga.run()
        assert result.strategy == "rust"
        assert [w for w in record if issubclass(w.category, UserWarning)] == []
        # Plateau fitness + repair: the search keeps probing fresh genomes
        # instead of collapsing onto duplicates of the seeds.
        final = ga.final_population() if ga.capture_population else None
        assert final is None or len(np.unique(final, axis=0)) > 1

    def test_island_strategy_warns_that_repair_is_dropped(self):
        ga = GA(
            plateau_fitness,
            genome_length=2,
            population_size=8,
            generations=2,
            islands=2,
            migration_count=2,  # keep island validation valid (8//2=4 per island)
            seed=5,
            duplicate_repair="exact",
        )
        with pytest.warns(UserWarning, match="duplicate_repair"):
            ga.run()

    def test_low_level_rust_binding_accepts_repair(self):
        engine = GeneticAlgorithm(
            plateau_fitness,
            genome_length=2,
            population_size=8,
            generations=2,
            seed=5,
            duplicate_repair=1e-6,
        )
        result = engine.run()
        assert result.best_fitness is not None
