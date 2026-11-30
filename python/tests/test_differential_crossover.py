"""Tests for the DE-style differential crossover (F2, opt-in arm).

Covers the PyO3 wrapper surface, byte-identical behavior for explicitly
selected operators (goldens captured from the pre-F2 build), bounds
clamping on the Rust engine, and NumPy-engine parity on the process-pool
paths.
"""

import numpy as np
import pytest

from parga import GA
from parga._parga import CrossoverMethod, SelectionMethod
from parga.parallel import ParallelGA, ParallelIslandModel

# Golden outputs captured from the F1 tip (c55232e) before the F2 change:
# explicitly passed crossover + selection operators with fixed seeds must
# stay byte-identical once the differential arm exists.
GOLDENS = {
    "blend": (
        400.3276774409206,
        [-1.660883758490368, 10.0, 9.906522318380878, 9.971457172205325, -10.0],
    ),
    "sbx": (
        308.23023976523325,
        [3.517935560587853, 4.7758221090334105, 9.36987557923077, -9.755530076944392, -9.491098824015083],
    ),
    "arithmetic": (
        240.79611219963562,
        [9.937968701840944, 2.649394032306973, -0.7540372042458912, -9.309057862610596, -6.912775936454365],
    ),
    "default": (
        496.89976761018397,
        [-10.0, -10.0, -9.996278436374343, -10.0, 9.84754715818418],
    ),
}


def sphere_max(x):
    return float(np.sum(x * x))


def _ga(**kwargs):
    return GA(
        sphere_max,
        genome_length=5,
        population_size=20,
        generations=30,
        **kwargs,
    )


def test_pyo3_wrapper_differential_introspection():
    cx = CrossoverMethod.differential(0.7)
    assert cx.kind == "differential"
    assert cx.params == {"f": 0.7}
    assert "differential" in repr(cx)

    # Default f = 0.5.
    assert CrossoverMethod.differential().params == {"f": 0.5}


def test_pyo3_wrapper_rejects_nonfinite_f():
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            CrossoverMethod.differential(bad)


@pytest.mark.parametrize("name", sorted(GOLDENS))
def test_explicit_operators_byte_identical(name):
    cx = {
        "blend": lambda: CrossoverMethod.blend(0.5),
        "sbx": lambda: CrossoverMethod.simulated_binary(20.0),
        "arithmetic": lambda: CrossoverMethod.arithmetic(),
        "default": lambda: None,
    }[name]()
    ga = _ga(
        crossover_method=cx,
        selection_method=SelectionMethod.roulette() if cx is not None else None,
        seed=42 if name != "default" else 7,
    )
    result = ga.run()

    expected_fitness, expected_genes = GOLDENS[name]
    assert result.best_fitness == expected_fitness
    np.testing.assert_array_equal(result.best_genes(), np.array(expected_genes))


def test_differential_run_stays_in_bounds_and_reproduces():
    cx = CrossoverMethod.differential(1e6)  # huge f: clamping must matter
    bests = []
    for seed in (42, 42, 7):
        ga = _ga(
            crossover_method=cx,
            bounds=(-1.0, 1.0),
            seed=seed,
        )
        result = ga.run()
        genes = result.best_genes()
        assert np.all(genes >= -1.0) and np.all(genes <= 1.0)
        bests.append(genes)

    np.testing.assert_array_equal(bests[0], bests[1])


def test_numpy_pool_single_population_differential_parity():
    with pytest.deprecated_call():
        ga = ParallelGA(
            fitness_fn=sphere_max,
            genome_length=5,
            population_size=20,
            generations=5,
            n_workers=2,
            lower_bounds=[-1.0] * 5,
            upper_bounds=[1.0] * 5,
            crossover_method=CrossoverMethod.differential(1e6),
            seed=1,
        )
    result = ga.run()
    genes = result.best_genes()
    assert np.all(genes >= -1.0) and np.all(genes <= 1.0)


def test_numpy_pool_island_differential_parity():
    with pytest.deprecated_call():
        model = ParallelIslandModel(
            fitness_fn=sphere_max,
            genome_length=5,
            num_islands=2,
            island_population=20,
            generations=5,
            n_workers=2,
            lower_bounds=[-1.0] * 5,
            upper_bounds=[1.0] * 5,
            crossover_method=CrossoverMethod.differential(1e6),
            seed=1,
        )
    result = model.run()
    genes = result.best_genes()
    assert np.all(genes >= -1.0) and np.all(genes <= 1.0)
