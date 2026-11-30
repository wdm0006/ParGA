"""D1 default-operator behavior.

Covers the two engine-path guarantees from the performance spec: both paths
resolve unset operators to the same refinement-capable defaults, and
explicitly-passed operators are honored unchanged.
"""

import warnings

import numpy as np

from parga import GA
from parga._parga import CrossoverMethod, MutationMethod
from parga.parallel import _DEFAULT_CROSSOVER, _DEFAULT_MUTATION, ParallelGA


def _sphere(x: np.ndarray) -> float:
    return -float(np.sum(np.asarray(x) ** 2))


def test_parallel_defaults_match_the_rust_defaults() -> None:
    """The Rust engine's unset real-genome defaults are BLX-alpha(0.5) crossover
    and polynomial(20) mutation (pinned by the 2026-11-30 operator sweep,
    benchmarks/results/sweep.csv); the parallel path must resolve unset
    operators to the same kinds and parameters."""
    blend = CrossoverMethod.blend(0.5)
    poly = MutationMethod.polynomial(20.0)
    assert (blend.kind, dict(blend.params)) == _DEFAULT_CROSSOVER
    assert (poly.kind, dict(poly.params)) == _DEFAULT_MUTATION


def test_rust_unset_defaults_match_explicit_blend_polynomial() -> None:
    """A run relying on the defaults and one passing the operators explicitly
    must produce identical histories on the same seed: unset behavior is
    exactly the shipped default set."""
    default_run = GA(_sphere, genome_length=4, seed=7).run()
    explicit_run = GA(
        _sphere,
        genome_length=4,
        seed=7,
        crossover_method=CrossoverMethod.blend(0.5),
        mutation_method=MutationMethod.polynomial(20.0),
    ).run()
    assert default_run.fitness_history == explicit_run.fitness_history


def test_parallel_explicit_operators_are_honored_unchanged() -> None:
    """Explicitly-passed operators bypass the defaults entirely."""
    crossover = ("blend", {"alpha": 0.5})
    mutation = ("gaussian", {"sigma": 0.1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ga = ParallelGA(
            _sphere,
            genome_length=3,
            population_size=12,
            generations=5,
            n_workers=2,
            seed=3,
            crossover_method=crossover,
            mutation_method=mutation,
        )
    assert ga._crossover_op == crossover
    assert ga._mutation_op == mutation


def test_parallel_default_operators_resolve_to_shared_defaults() -> None:
    """Unset parallel operators resolve to exactly the shipped defaults."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ga = ParallelGA(
            _sphere,
            genome_length=3,
            population_size=12,
            generations=5,
            n_workers=2,
            seed=3,
        )
    assert ga._crossover_op == _DEFAULT_CROSSOVER
    assert ga._mutation_op == _DEFAULT_MUTATION


def test_parallel_default_run_improves() -> None:
    """A default-operator parallel run is functional end to end."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = ParallelGA(
            _sphere,
            genome_length=3,
            population_size=12,
            generations=10,
            n_workers=2,
            seed=3,
        ).run()
    assert result.best_fitness == result.fitness_history[-1]
    assert result.best_fitness > result.fitness_history[0]
