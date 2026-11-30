"""Tests for D2 parallel-pool behavior: lazy startup, pickling, warm reuse."""

import importlib
import sys
import types

import numpy as np
import pytest

from parga import parallel as parallel_module
from parga.parallel import ParallelGA, ParallelIslandModel


def sphere_fitness(genes: np.ndarray) -> float:
    """Negative sphere: maximized at zero genes."""
    return -float(np.sum(np.asarray(genes) ** 2))


def shifted_fitness(genes: np.ndarray) -> float:
    """A different optimum than ``sphere_fitness`` (at genes == 1)."""
    return -float(np.sum((np.asarray(genes) - 1.0) ** 2))


@pytest.fixture(autouse=True)
def _clean_warm_pools():
    """Keep warm-pool tests isolated from each other."""
    parallel_module._shutdown_warm_pools()
    yield
    parallel_module._shutdown_warm_pools()


@pytest.fixture
def pool_counter(monkeypatch):
    """Replace ProcessPoolExecutor with a counting subclass."""
    created = []
    real = parallel_module.ProcessPoolExecutor

    class CountingExecutor(real):
        def __init__(self, *args, **kwargs):
            created.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(parallel_module, "ProcessPoolExecutor", CountingExecutor)
    return created


def _ga(fitness=sphere_fitness, **kwargs):
    """Small ParallelGA (swallows the deprecation warning)."""
    with pytest.deprecated_call():
        return ParallelGA(
            fitness_fn=fitness,
            genome_length=5,
            population_size=20,
            generations=3,
            n_workers=2,
            seed=1,
            **kwargs,
        )


class TestLazyExecutor:
    def test_no_executor_after_construction(self, pool_counter):
        ga = _ga()
        assert pool_counter == []
        assert getattr(ga, "_pool", None) is None

    def test_first_run_creates_exactly_one_pool(self, pool_counter):
        ga = _ga()
        ga.run()
        assert len(pool_counter) == 1
        # A run without reuse tears its pool down again.
        assert ga._pool._executor is None
        assert not ga._pool.ready

    def test_each_non_reuse_run_creates_its_own_pool(self, pool_counter):
        _ga().run()
        _ga().run()
        assert len(pool_counter) == 2


class TestWarmPoolReuse:
    def test_second_run_with_reuse_pool_creates_no_pool(self, pool_counter):
        first = _ga(reuse_pool=True)
        first.run()
        assert len(pool_counter) == 1  # the first warm run boots its pool

        second = _ga(reuse_pool=True)
        second.run()
        assert len(pool_counter) == 1  # no new executor for the warm run
        assert second._pool is first._pool

    def test_warm_run_matches_cold_run_exactly(self, pool_counter):
        cold = _ga().run()
        warm = _ga(reuse_pool=True).run()
        assert warm.best_fitness == cold.best_fitness
        assert warm.fitness_history == cold.fitness_history

    def test_warm_run_evaluates_generation_zero_on_workers(self, pool_counter):
        """A reused pool is ready, so generation 0 skips the in-process path."""
        ga = _ga(reuse_pool=True)
        ga.run()
        warm = _ga(reuse_pool=True)
        assert warm.run() is not None
        assert warm._pool.ready

    def test_warm_pool_survives_run(self, pool_counter):
        _ga(reuse_pool=True).run()
        assert parallel_module._warm_pools[2]._executor is not None


class TestWarmPoolLeak:
    def test_two_fitness_functions_through_a_warm_pool_match_cold(self, pool_counter):
        """A warm cache must never evaluate a run with a stale fitness fn."""
        cold_a = _ga(fitness=sphere_fitness).run()
        cold_b = _ga(fitness=shifted_fitness).run()
        assert cold_a.best_fitness != cold_b.best_fitness

        _ga(fitness=sphere_fitness, reuse_pool=True).run()  # warms the cache
        warm_b = _ga(fitness=shifted_fitness, reuse_pool=True).run()
        assert warm_b.best_fitness == cold_b.best_fitness
        assert warm_b.fitness_history == cold_b.fitness_history

        # Switching back to the first function must also be correct.
        warm_a = _ga(fitness=sphere_fitness, reuse_pool=True).run()
        assert warm_a.best_fitness == cold_a.best_fitness
        assert warm_a.fitness_history == cold_a.fitness_history


class TestFitnessPickling:
    def test_importable_module_uses_by_reference(self, tmp_path, monkeypatch):
        module_file = tmp_path / "parga_d2_importable.py"
        module_file.write_text(
            "import numpy as np\n"
            "def fitness(genes):\n"
            "    return -float(np.sum(np.asarray(genes) ** 2))\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        module = importlib.import_module("parga_d2_importable")

        assert parallel_module._can_pickle_by_reference(module.fitness) is True
        # The serialized form references the module instead of embedding it.
        payload = parallel_module._dumps_fitness_fn(module.fitness)
        assert b"parga_d2_importable" in payload

    def test_unimportable_module_falls_back_to_by_value(self, tmp_path):
        module = types.ModuleType("parga_d2_dynamic")
        module.__file__ = str(tmp_path / "parga_d2_dynamic.py")
        exec(
            "import numpy as np\n"
            "def dynamic_fitness(genes):\n"
            "    return -float(np.sum(np.asarray(genes) ** 2))\n",
            module.__dict__,
        )
        monkey_module = sys.modules.setdefault("parga_d2_dynamic", module)
        try:
            assert parallel_module._can_pickle_by_reference(
                monkey_module.dynamic_fitness
            ) is False
            # By-value fallback still produces a working end-to-end run.
            result = _ga(fitness=monkey_module.dynamic_fitness).run()
            assert np.isfinite(result.best_fitness)
        finally:
            sys.modules.pop("parga_d2_dynamic", None)

    def test_main_module_function_falls_back_to_by_value(self):
        fn = sphere_fitness
        original = fn.__module__
        fn.__module__ = "__main__"
        try:
            assert parallel_module._can_pickle_by_reference(fn) is False
        finally:
            fn.__module__ = original

    def test_pytest_style_synthetic_package_falls_back_to_by_value(
        self, tmp_path, monkeypatch
    ):
        """pytest's importlib mode registers a synthetic parent package in
        sys.modules; it is importable in this interpreter but NOT in a
        spawned worker, because its directory is not on sys.path."""
        package = types.ModuleType("parga_d2_synthetic_pkg")
        package.__path__ = [str(tmp_path / "parga_d2_synthetic_pkg")]
        package.__file__ = str(tmp_path / "parga_d2_synthetic_pkg" / "__init__.py")
        monkeypatch.setitem(sys.modules, "parga_d2_synthetic_pkg", package)

        fn = sphere_fitness
        original = fn.__module__
        fn.__module__ = "parga_d2_synthetic_pkg.fitness"
        try:
            assert parallel_module._can_pickle_by_reference(fn) is False
            # By-value fallback still produces a working end-to-end run.
            result = _ga(fitness=fn).run()
            assert np.isfinite(result.best_fitness)
        finally:
            fn.__module__ = original

    def test_top_level_module_on_sys_path_uses_by_reference(self, tmp_path, monkeypatch):
        module_file = tmp_path / "parga_d2_top.py"
        module_file.write_text(
            "import numpy as np\n"
            "def fitness(genes):\n"
            "    return -float(np.sum(np.asarray(genes) ** 2))\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        module = importlib.import_module("parga_d2_top")
        assert parallel_module._can_pickle_by_reference(module.fitness) is True


class TestIslandVariant:
    def test_island_lazy_and_reuse_behavior(self, pool_counter):
        with pytest.deprecated_call():
            island = ParallelIslandModel(
                fitness_fn=sphere_fitness,
                genome_length=5,
                num_islands=2,
                island_population=12,
                generations=3,
                n_workers=2,
                seed=2,
            )
        assert pool_counter == []
        result = island.run()
        assert np.isfinite(result.best_fitness)
        assert len(pool_counter) == 1
        assert island._pool._executor is None  # torn down without reuse

        with pytest.deprecated_call():
            warm = ParallelIslandModel(
                fitness_fn=sphere_fitness,
                genome_length=5,
                num_islands=2,
                island_population=12,
                generations=3,
                n_workers=2,
                seed=2,
                reuse_pool=True,
            )
        warm.run()
        assert len(pool_counter) == 2  # one boot for the warm cache
        warm_again = _island(reuse_pool=True)
        warm_result = warm_again.run()
        assert len(pool_counter) == 2  # reused, no new pool
        assert warm_result.best_fitness == result.best_fitness

    def test_island_warm_pool_different_function_matches_cold(self, pool_counter):
        with pytest.deprecated_call():
            cold = ParallelIslandModel(
                fitness_fn=shifted_fitness,
                genome_length=5,
                num_islands=2,
                island_population=12,
                generations=3,
                n_workers=2,
                seed=2,
            ).run()
        _island(reuse_pool=True).run()  # warm with sphere_fitness
        with pytest.deprecated_call():
            warm = ParallelIslandModel(
                fitness_fn=shifted_fitness,
                genome_length=5,
                num_islands=2,
                island_population=12,
                generations=3,
                n_workers=2,
                seed=2,
                reuse_pool=True,
            ).run()
        assert warm.best_fitness == cold.best_fitness
        assert warm.fitness_history == cold.fitness_history


def _island(**kwargs):
    with pytest.deprecated_call():
        return ParallelIslandModel(
            fitness_fn=sphere_fitness,
            genome_length=5,
            num_islands=2,
            island_population=12,
            generations=3,
            n_workers=2,
            seed=2,
            **kwargs,
        )
