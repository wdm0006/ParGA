//! Python bindings for the parga library.
//!
//! This module provides PyO3 bindings to expose the genetic algorithm
//! functionality to Python.

use std::sync::{Arc, Mutex};

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[cfg(Py_GIL_DISABLED)]
use rayon::prelude::*;

use crate::fitness::FitnessFunction;
use crate::genome::{BinaryGenome, PermutationGenome, RealGenome};
use crate::island::{IslandConfig, IslandModel, MigrationTopology};
use crate::operators::{
    crossover::{BinaryCrossover, CrossoverOperator, PermutationCrossover, RealCrossover},
    mutation::{BinaryMutation, MutationOperator, PermutationMutation, RealMutation},
    selection::SelectionOperator,
};
use crate::population::{Individual, Population};
use crate::{DuplicateRepair, GaConfig, GaResult, GeneticAlgorithm};

/// Configure the rayon global thread pool size.
///
/// Must be called before any parallel work is submitted. Calling after
/// the pool has been initialized will return an error.
#[pyfunction]
#[pyo3(signature = (num_threads))]
fn set_num_threads(num_threads: usize) -> PyResult<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Return whether the extension was compiled for free-threaded Python.
///
/// When `True`, Rust-side fitness evaluation uses rayon parallelism
/// instead of the Python `ProcessPoolExecutor` path.
#[pyfunction]
fn is_free_threaded() -> bool {
    cfg!(Py_GIL_DISABLED)
}

/// Register the Python module.
pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGeneticAlgorithm>()?;
    m.add_class::<PyIslandModel>()?;
    m.add_class::<PyGaResult>()?;
    m.add_class::<PyIslandResult>()?;
    m.add_class::<PySelectionMethod>()?;
    m.add_class::<PyCrossoverMethod>()?;
    m.add_class::<PyMutationMethod>()?;
    m.add_class::<PyMigrationTopology>()?;
    m.add_class::<PyPermutationGA>()?;
    m.add_class::<PyPermutationResult>()?;
    m.add_class::<PyPermutationCrossover>()?;
    m.add_class::<PyPermutationMutation>()?;
    m.add_class::<PyBinaryGA>()?;
    m.add_class::<PyBinaryResult>()?;
    m.add_class::<PyBinaryCrossover>()?;
    m.add_class::<PyBinaryMutation>()?;

    // Add utility functions
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(is_free_threaded, m)?)?;

    // Add benchmark functions
    m.add_function(wrap_pyfunction!(sphere, m)?)?;
    m.add_function(wrap_pyfunction!(rastrigin, m)?)?;
    m.add_function(wrap_pyfunction!(rosenbrock, m)?)?;
    m.add_function(wrap_pyfunction!(ackley, m)?)?;
    m.add_function(wrap_pyfunction!(griewank, m)?)?;
    m.add_function(wrap_pyfunction!(schwefel, m)?)?;

    Ok(())
}

/// Python wrapper for fitness function that calls back to Python.
struct PyFitness {
    callback: PyObject,
    /// First error raised by the callback, if any. Recording a `String`
    /// (rather than a `PyErr`) keeps the slot `Send` for use under
    /// `py.allow_threads`. Surfaced to the caller after the run completes.
    error: Arc<Mutex<Option<String>>>,
}

impl PyFitness {
    fn new(callback: PyObject) -> Self {
        Self {
            callback,
            error: Arc::new(Mutex::new(None)),
        }
    }

    /// Record the first callback failure; later failures are ignored.
    fn record_error(&self, message: String) {
        let mut slot = self.error.lock().unwrap();
        if slot.is_none() {
            *slot = Some(message);
        }
    }

    /// Evaluate the callback for a single genome, recording any failure.
    fn call(&self, py: Python<'_>, array: Bound<'_, PyAny>) -> f64 {
        let result = match self.callback.call1(py, (array,)) {
            Ok(result) => result,
            Err(err) => {
                self.record_error(err.to_string());
                return f64::NEG_INFINITY;
            }
        };

        let Ok(value) = result.extract::<f64>(py) else {
            self.record_error("fitness function did not return a float".to_string());
            return f64::NEG_INFINITY;
        };

        if !value.is_finite() {
            self.record_error(format!(
                "fitness function returned a non-finite value: {value}"
            ));
            return f64::NEG_INFINITY;
        }

        value
    }
}

impl Clone for PyFitness {
    fn clone(&self) -> Self {
        Python::with_gil(|py| Self {
            callback: self.callback.clone_ref(py),
            error: Arc::clone(&self.error),
        })
    }
}

impl FitnessFunction<RealGenome> for PyFitness {
    fn evaluate(&self, genome: &RealGenome) -> f64 {
        Python::with_gil(|py| {
            let genes = genome.genes();
            let array = genes.to_vec().into_pyarray(py);
            self.call(py, array.into_any())
        })
    }

    fn evaluate_batch(&self, genomes: &[&RealGenome]) -> Vec<f64> {
        // Free-threaded Python (3.13t+): no GIL, so rayon par_iter can call
        // Python callbacks from multiple threads simultaneously.
        #[cfg(Py_GIL_DISABLED)]
        {
            genomes
                .par_iter()
                .map(|genome| FitnessFunction::<RealGenome>::evaluate(self, genome))
                .collect()
        }

        // GIL Python: acquire the GIL once for the entire batch.
        // Uses from_slice to avoid Vec allocation per genome.
        #[cfg(not(Py_GIL_DISABLED))]
        {
            Python::with_gil(|py| {
                genomes
                    .iter()
                    .map(|genome| {
                        let genes = genome.genes();
                        let array = PyArray1::from_slice(py, genes);
                        self.call(py, array.into_any())
                    })
                    .collect()
            })
        }
    }
}

fn params_dict<'py>(
    py: Python<'py>,
    params: Vec<(&'static str, f64)>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in params {
        dict.set_item(name, value)?;
    }
    Ok(dict)
}

fn format_operator(
    class: &str,
    (kind, params): (&'static str, Vec<(&'static str, f64)>),
) -> String {
    let args: Vec<String> = params.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
    format!("{class}.{kind}({})", args.join(", "))
}

/// Selection method enumeration for Python.
#[pyclass(name = "SelectionMethod")]
#[derive(Clone)]
pub struct PySelectionMethod {
    inner: SelectionOperator,
}

#[pymethods]
impl PySelectionMethod {
    /// Tournament selection.
    #[staticmethod]
    #[pyo3(signature = (size=3))]
    fn tournament(size: usize) -> Self {
        Self {
            inner: SelectionOperator::Tournament(size),
        }
    }

    /// Roulette wheel selection.
    #[staticmethod]
    fn roulette() -> Self {
        Self {
            inner: SelectionOperator::RouletteWheel,
        }
    }

    /// Rank-based selection.
    #[staticmethod]
    fn rank() -> Self {
        Self {
            inner: SelectionOperator::Rank,
        }
    }

    /// Random selection.
    #[staticmethod]
    fn random() -> Self {
        Self {
            inner: SelectionOperator::Random,
        }
    }

    /// Truncation selection.
    #[staticmethod]
    #[pyo3(signature = (ratio=0.5))]
    fn truncation(ratio: f64) -> PyResult<Self> {
        if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
            return Err(PyValueError::new_err(
                "ratio must be finite and in the range (0, 1]",
            ));
        }
        Ok(Self {
            inner: SelectionOperator::Truncation(ratio),
        })
    }

    /// Stochastic universal sampling.
    #[staticmethod]
    fn stochastic_universal() -> Self {
        Self {
            inner: SelectionOperator::StochasticUniversal,
        }
    }

    /// Operator kind: the name of the factory that built it.
    #[getter]
    fn kind(&self) -> &'static str {
        self.describe().0
    }

    /// Operator parameters as a dict.
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        params_dict(py, self.describe().1)
    }

    fn __repr__(&self) -> String {
        format_operator("SelectionMethod", self.describe())
    }
}

impl PySelectionMethod {
    fn describe(&self) -> (&'static str, Vec<(&'static str, f64)>) {
        match &self.inner {
            SelectionOperator::Tournament(n) => ("tournament", vec![("size", *n as f64)]),
            SelectionOperator::RouletteWheel => ("roulette", vec![]),
            SelectionOperator::Rank => ("rank", vec![]),
            SelectionOperator::Random => ("random", vec![]),
            SelectionOperator::Truncation(r) => ("truncation", vec![("ratio", *r)]),
            SelectionOperator::StochasticUniversal => ("stochastic_universal", vec![]),
        }
    }
}

/// Crossover method enumeration for Python.
#[pyclass(name = "CrossoverMethod")]
#[derive(Clone)]
pub struct PyCrossoverMethod {
    inner: RealCrossover,
}

#[pymethods]
impl PyCrossoverMethod {
    /// Single-point crossover.
    #[staticmethod]
    fn single_point() -> Self {
        Self {
            inner: RealCrossover::SinglePoint,
        }
    }

    /// Two-point crossover.
    #[staticmethod]
    fn two_point() -> Self {
        Self {
            inner: RealCrossover::TwoPoint,
        }
    }

    /// Uniform crossover.
    #[staticmethod]
    #[pyo3(signature = (probability=0.5))]
    fn uniform(probability: f64) -> PyResult<Self> {
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(PyValueError::new_err(
                "probability must be finite and in the range [0, 1]",
            ));
        }
        Ok(Self {
            inner: RealCrossover::Uniform(probability),
        })
    }

    /// Blend crossover (BLX-alpha).
    #[staticmethod]
    #[pyo3(signature = (alpha=0.5))]
    fn blend(alpha: f64) -> PyResult<Self> {
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(PyValueError::new_err(
                "alpha must be finite and non-negative",
            ));
        }
        Ok(Self {
            inner: RealCrossover::Blend(alpha),
        })
    }

    /// Simulated binary crossover (SBX).
    #[staticmethod]
    #[pyo3(signature = (eta=20.0))]
    fn simulated_binary(eta: f64) -> PyResult<Self> {
        if !eta.is_finite() || eta < 0.0 {
            return Err(PyValueError::new_err("eta must be finite and non-negative"));
        }
        Ok(Self {
            inner: RealCrossover::SimulatedBinary(eta),
        })
    }

    /// Arithmetic crossover.
    #[staticmethod]
    fn arithmetic() -> Self {
        Self {
            inner: RealCrossover::Arithmetic,
        }
    }

    /// Differential-evolution style crossover (best/1-bin) with scaling
    /// factor ``f``: offspring are ``best + f * (r0 - r1)`` against the
    /// population's best individual. Negative ``f`` is allowed; it must be
    /// finite.
    #[staticmethod]
    #[pyo3(signature = (f=0.5))]
    fn differential(f: f64) -> PyResult<Self> {
        if !f.is_finite() {
            return Err(PyValueError::new_err("f must be finite"));
        }
        Ok(Self {
            inner: RealCrossover::Differential { f },
        })
    }

    /// Operator kind: the name of the factory that built it.
    #[getter]
    fn kind(&self) -> &'static str {
        self.describe().0
    }

    /// Operator parameters as a dict.
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        params_dict(py, self.describe().1)
    }

    fn __repr__(&self) -> String {
        format_operator("CrossoverMethod", self.describe())
    }
}

impl PyCrossoverMethod {
    fn describe(&self) -> (&'static str, Vec<(&'static str, f64)>) {
        match &self.inner {
            RealCrossover::SinglePoint => ("single_point", vec![]),
            RealCrossover::TwoPoint => ("two_point", vec![]),
            RealCrossover::Uniform(p) => ("uniform", vec![("probability", *p)]),
            RealCrossover::Blend(a) => ("blend", vec![("alpha", *a)]),
            RealCrossover::SimulatedBinary(e) => ("simulated_binary", vec![("eta", *e)]),
            RealCrossover::Arithmetic => ("arithmetic", vec![]),
            RealCrossover::Differential { f } => ("differential", vec![("f", *f)]),
        }
    }
}

/// Mutation method enumeration for Python.
#[pyclass(name = "MutationMethod")]
#[derive(Clone)]
pub struct PyMutationMethod {
    inner: RealMutation,
}

#[pymethods]
impl PyMutationMethod {
    /// Gaussian mutation.
    #[staticmethod]
    #[pyo3(signature = (sigma=0.1))]
    fn gaussian(sigma: f64) -> PyResult<Self> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(PyValueError::new_err(
                "sigma must be finite and strictly positive",
            ));
        }
        Ok(Self {
            inner: RealMutation::Gaussian(sigma),
        })
    }

    /// Uniform mutation.
    #[staticmethod]
    fn uniform() -> Self {
        Self {
            inner: RealMutation::Uniform,
        }
    }

    /// Polynomial mutation.
    #[staticmethod]
    #[pyo3(signature = (eta=20.0))]
    fn polynomial(eta: f64) -> PyResult<Self> {
        if !eta.is_finite() || eta < 0.0 {
            return Err(PyValueError::new_err("eta must be finite and non-negative"));
        }
        Ok(Self {
            inner: RealMutation::Polynomial(eta),
        })
    }

    /// Boundary mutation.
    #[staticmethod]
    fn boundary() -> Self {
        Self {
            inner: RealMutation::Boundary,
        }
    }

    /// Spread-scaled Gaussian mutation.
    ///
    /// Each generation, the effective sigma is ``factor`` times the
    /// population's mean per-gene standard deviation (floored relative to
    /// the bounds range), so the step size shrinks as the population
    /// converges.
    #[staticmethod]
    #[pyo3(signature = (factor=1.0))]
    fn spread_gaussian(factor: f64) -> PyResult<Self> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(PyValueError::new_err(
                "factor must be finite and strictly positive",
            ));
        }
        Ok(Self {
            inner: RealMutation::SpreadGaussian(factor),
        })
    }

    /// Operator kind: the name of the factory that built it.
    #[getter]
    fn kind(&self) -> &'static str {
        self.describe().0
    }

    /// Operator parameters as a dict.
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        params_dict(py, self.describe().1)
    }

    fn __repr__(&self) -> String {
        format_operator("MutationMethod", self.describe())
    }
}

impl PyMutationMethod {
    fn describe(&self) -> (&'static str, Vec<(&'static str, f64)>) {
        match &self.inner {
            RealMutation::Gaussian(s) => ("gaussian", vec![("sigma", *s)]),
            RealMutation::Uniform => ("uniform", vec![]),
            RealMutation::Polynomial(e) => ("polynomial", vec![("eta", *e)]),
            RealMutation::SpreadGaussian(f) => ("spread_gaussian", vec![("factor", *f)]),
            RealMutation::Boundary => ("boundary", vec![]),
            _ => ("custom", vec![]),
        }
    }
}

/// Migration topology for island model.
#[pyclass(name = "MigrationTopology")]
#[derive(Clone)]
pub struct PyMigrationTopology {
    inner: MigrationTopology,
}

#[pymethods]
impl PyMigrationTopology {
    /// Ring topology.
    #[staticmethod]
    fn ring() -> Self {
        Self {
            inner: MigrationTopology::Ring,
        }
    }

    /// Fully connected topology.
    #[staticmethod]
    fn fully_connected() -> Self {
        Self {
            inner: MigrationTopology::FullyConnected,
        }
    }

    /// Random topology.
    #[staticmethod]
    fn random() -> Self {
        Self {
            inner: MigrationTopology::Random,
        }
    }

    /// Star topology.
    #[staticmethod]
    fn star() -> Self {
        Self {
            inner: MigrationTopology::Star,
        }
    }

    /// Ladder topology.
    #[staticmethod]
    fn ladder() -> Self {
        Self {
            inner: MigrationTopology::Ladder,
        }
    }

    /// Topology kind: the name of the factory that built it.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            MigrationTopology::Ring => "ring",
            MigrationTopology::FullyConnected => "fully_connected",
            MigrationTopology::Random => "random",
            MigrationTopology::Star => "star",
            MigrationTopology::Ladder => "ladder",
        }
    }
}

/// Result of a genetic algorithm run.
#[pyclass(name = "GaResult")]
pub struct PyGaResult {
    #[pyo3(get)]
    best_fitness: f64,
    #[pyo3(get)]
    generations: usize,
    #[pyo3(get)]
    converged: bool,
    best_genes: Vec<f64>,
    fitness_history: Vec<f64>,
    final_population: Option<Vec<f64>>,
    genome_length: usize,
}

#[pymethods]
impl PyGaResult {
    /// Returns a fresh `(population, genome_length)` copy of the final
    /// population, or `None` when `capture_population` was not enabled.
    fn final_population<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.final_population
            .as_deref()
            .map(|snapshot| snapshot_to_array(py, snapshot, self.genome_length))
            .transpose()
    }

    /// Returns the best genes as a numpy array.
    fn best_genes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.best_genes.clone().into_pyarray(py)
    }

    /// Returns the fitness history as a numpy array.
    fn fitness_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fitness_history.clone().into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "GaResult(best_fitness={:.6}, generations={}, converged={})",
            self.best_fitness, self.generations, self.converged
        )
    }
}

impl From<GaResult<RealGenome>> for PyGaResult {
    fn from(result: GaResult<RealGenome>) -> Self {
        Self {
            best_fitness: result.best_fitness,
            generations: result.generations,
            converged: result.converged,
            best_genes: result.best_individual.genome.genes().to_vec(),
            fitness_history: result.fitness_history,
            final_population: None,
            genome_length: 0,
        }
    }
}

/// Result of an island model run.
#[pyclass(name = "IslandResult")]
pub struct PyIslandResult {
    #[pyo3(get)]
    best_fitness: f64,
    #[pyo3(get)]
    generations: usize,
    #[pyo3(get)]
    converged: bool,
    best_genes: Vec<f64>,
    island_best_fitness: Vec<f64>,
    fitness_history: Vec<f64>,
    final_population: Option<Vec<f64>>,
    genome_length: usize,
}

#[pymethods]
impl PyIslandResult {
    /// Returns a fresh `(total_population, genome_length)` copy of the final
    /// population with islands flattened in index order, or `None` when
    /// `capture_population` was not enabled.
    fn final_population<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.final_population
            .as_deref()
            .map(|snapshot| snapshot_to_array(py, snapshot, self.genome_length))
            .transpose()
    }

    /// Returns the best genes as a numpy array.
    fn best_genes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.best_genes.clone().into_pyarray(py)
    }

    /// Returns the best fitness per island as a numpy array.
    fn island_best_fitness<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.island_best_fitness.clone().into_pyarray(py)
    }

    /// Returns the fitness history as a numpy array.
    fn fitness_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fitness_history.clone().into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "IslandResult(best_fitness={:.6}, generations={}, converged={})",
            self.best_fitness, self.generations, self.converged
        )
    }
}

/// Flattens real-valued populations row by row (island order preserved).
fn flatten_populations<'a>(
    populations: impl Iterator<Item = &'a Population<RealGenome>>,
) -> Vec<f64> {
    populations
        .flat_map(|population| population.iter())
        .flat_map(|individual| individual.genome.genes().iter().copied())
        .collect()
}

/// Builds a fresh `(rows, cols)` float64 array from a flat snapshot.
fn snapshot_to_array<'py>(
    py: Python<'py>,
    snapshot: &[f64],
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = if cols == 0 { 0 } else { snapshot.len() / cols };
    snapshot.to_vec().into_pyarray(py).reshape([rows, cols])
}

/// Invokes a Python per-generation callback from inside a GIL-released run.
///
/// Returns `true` (stop) when the callback returns a truthy value or raises;
/// a raised exception is parked in `error` and re-raised after the run.
fn call_generation_callback(
    callback: &PyObject,
    error: &Mutex<Option<PyErr>>,
    generation: usize,
    best: &Individual<RealGenome>,
) -> bool {
    Python::with_gil(|py| {
        let genes = best.genome.genes().to_vec().into_pyarray(py);
        let fitness = best.fitness.unwrap_or(f64::NEG_INFINITY);
        let outcome = callback
            .call1(py, (generation, fitness, genes))
            .and_then(|value| {
                if value.is_none(py) {
                    Ok(false)
                } else {
                    value.is_truthy(py)
                }
            });
        match outcome {
            Ok(stop) => stop,
            Err(err) => {
                *error.lock().unwrap() = Some(err);
                true
            }
        }
    })
}

/// Parses the Python-facing ``duplicate_repair`` argument.
///
/// Accepts ``None`` / ``"off"`` (disabled), ``"exact"``, or a positive float
/// tolerance. Invalid values raise ``ValueError``.
fn parse_duplicate_repair(value: Option<&Bound<'_, PyAny>>) -> PyResult<DuplicateRepair> {
    let Some(value) = value else {
        return Ok(DuplicateRepair::Off);
    };
    if value.is_none() {
        return Ok(DuplicateRepair::Off);
    }
    if let Ok(text) = value.extract::<String>() {
        return match text.as_str() {
            "off" => Ok(DuplicateRepair::Off),
            "exact" => Ok(DuplicateRepair::Exact),
            other => Err(PyValueError::new_err(format!(
                "duplicate_repair must be 'off', 'exact', or a positive float, got {other:?}"
            ))),
        };
    }
    if let Ok(tolerance) = value.extract::<f64>() {
        return Ok(DuplicateRepair::Tolerance(tolerance));
    }
    Err(PyValueError::new_err(
        "duplicate_repair must be 'off', 'exact', or a positive float tolerance",
    ))
}

/// Standard genetic algorithm.
#[pyclass(name = "GeneticAlgorithm")]
pub struct PyGeneticAlgorithm {
    config: GaConfig,
    fitness_fn: PyObject,
    selection: Option<SelectionOperator>,
    crossover: Option<RealCrossover>,
    mutation: Option<RealMutation>,
    initial_population: Option<Vec<Vec<f64>>>,
    capture_population: bool,
}

#[pymethods]
impl PyGeneticAlgorithm {
    /// Creates a new genetic algorithm.
    ///
    /// Args:
    ///     fitness_fn: A callable that takes a numpy array and returns a finite
    ///         float. NaN and +/-inf results are rejected with a RuntimeError.
    ///     genome_length: Length of each genome.
    ///     population_size: Number of individuals in the population.
    ///     generations: Number of generations to evolve.
    ///     mutation_rate: Probability of mutation per gene.
    ///     crossover_rate: Probability of crossover.
    ///     elitism: Number of elite individuals to preserve.
    ///     lower_bounds: Lower bounds for each gene (optional).
    ///     upper_bounds: Upper bounds for each gene (optional).
    ///     seed: Random seed for reproducibility (optional).
    ///     initial_population: Optional 2-D list of known candidates (at most
    ///         ``population_size`` rows) replacing the first random
    ///         individuals; clamped to the bounds.
    ///     capture_population: When true, the result's ``final_population()``
    ///         returns a copy of every final candidate (one row each).
    ///     duplicate_repair: Opt-in offspring duplicate repair: ``None`` or
    ///         ``"off"`` disables it (default), ``"exact"`` collides on exact
    ///         gene equality, a positive float collides on genes quantized to
    ///         that tolerance. Duplicate offspring are replaced with fresh
    ///         in-bounds random genomes before evaluation, at no extra fitness
    ///         evaluations.
    #[new]
    #[pyo3(signature = (
        fitness_fn,
        genome_length,
        population_size = 100,
        generations = 100,
        mutation_rate = 0.01,
        crossover_rate = 0.8,
        elitism = 2,
        tournament_size = 3,
        lower_bounds = None,
        upper_bounds = None,
        seed = None,
        early_stopping = None,
        restart_on_stagnation = None,
        local_search_iters = None,
        mutation_rate_end = None,
        random_immigrants = None,
        initial_population = None,
        capture_population = false,
        duplicate_repair = None
    ))]
    fn new(
        fitness_fn: PyObject,
        genome_length: usize,
        population_size: usize,
        generations: usize,
        mutation_rate: f64,
        crossover_rate: f64,
        elitism: usize,
        tournament_size: usize,
        lower_bounds: Option<Vec<f64>>,
        upper_bounds: Option<Vec<f64>>,
        seed: Option<u64>,
        early_stopping: Option<usize>,
        restart_on_stagnation: Option<usize>,
        local_search_iters: Option<usize>,
        mutation_rate_end: Option<f64>,
        random_immigrants: Option<usize>,
        initial_population: Option<Vec<Vec<f64>>>,
        capture_population: bool,
        duplicate_repair: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut builder = GaConfig::builder();
        builder
            .population_size(population_size)
            .genome_length(genome_length)
            .generations(generations)
            .mutation_rate(mutation_rate)
            .crossover_rate(crossover_rate)
            .elitism(elitism)
            .tournament_size(tournament_size);

        if let Some(lb) = lower_bounds {
            builder.lower_bounds(lb);
        }
        if let Some(ub) = upper_bounds {
            builder.upper_bounds(ub);
        }
        if let Some(s) = seed {
            builder.seed(s);
        }
        if let Some(es) = early_stopping {
            builder.early_stopping(es);
        }
        if let Some(rs) = restart_on_stagnation {
            builder.restart_on_stagnation(rs);
        }
        if let Some(ls) = local_search_iters {
            builder.local_search_iters(ls);
        }
        if let Some(mre) = mutation_rate_end {
            builder.mutation_rate_end(mre);
        }
        if let Some(ri) = random_immigrants {
            builder.random_immigrants(ri);
        }
        builder.duplicate_repair(parse_duplicate_repair(duplicate_repair)?);

        let config = builder
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        config
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Some(rows) = &initial_population {
            validate_initial_population(rows, config.genome_length, config.population_size)?;
        }

        Ok(Self {
            config,
            fitness_fn,
            selection: None,
            crossover: None,
            mutation: None,
            initial_population,
            capture_population,
        })
    }

    /// Sets the selection method.
    fn set_selection(&mut self, method: &PySelectionMethod) {
        self.selection = Some(method.inner);
    }

    /// Sets the crossover method.
    fn set_crossover(&mut self, method: &PyCrossoverMethod) {
        self.crossover = Some(method.inner);
    }

    /// Sets the mutation method.
    fn set_mutation(&mut self, method: &PyMutationMethod) {
        self.mutation = Some(method.inner);
    }

    /// Runs the genetic algorithm.
    ///
    /// Args:
    ///     callback: Optional ``callback(generation, best_fitness,
    ///         best_genes)`` called after each generation (counting from 1).
    ///         A truthy return value stops the run; exceptions propagate.
    #[pyo3(signature = (callback = None))]
    fn run(&self, py: Python<'_>, callback: Option<PyObject>) -> PyResult<PyGaResult> {
        let callback_error: Mutex<Option<PyErr>> = Mutex::new(None);
        let fitness = PyFitness::new(self.fitness_fn.clone_ref(py));
        let error_slot = Arc::clone(&fitness.error);

        // Allow other Python threads to run during evolution
        let result = py.allow_threads(|| {
            let mut ga: GeneticAlgorithm<RealGenome, PyFitness> =
                GeneticAlgorithm::new(self.config.clone(), fitness).unwrap();

            if let Some(rows) = &self.initial_population {
                ga = ga
                    .with_initial_population(rows.iter().cloned().map(RealGenome::new).collect())
                    .unwrap();
            }

            if let Some(selection) = self.selection {
                ga = ga.with_selection(selection);
            }

            if let Some(crossover) = self.crossover {
                ga = ga.with_crossover(CrossoverOperator::Real(crossover));
            }

            if let Some(mutation) = self.mutation {
                ga = ga.with_mutation(MutationOperator::Real(mutation));
            }

            let result = match &callback {
                Some(cb) => ga.run_with_callback(|generation, best| {
                    call_generation_callback(cb, &callback_error, generation, best)
                }),
                None => ga.run(),
            };
            let snapshot = self
                .capture_population
                .then(|| flatten_populations(std::iter::once(ga.population())));
            (result, snapshot)
        });
        let (result, snapshot) = result;

        if let Some(err) = callback_error.lock().unwrap().take() {
            return Err(err);
        }

        if let Some(message) = error_slot.lock().unwrap().take() {
            return Err(PyRuntimeError::new_err(format!(
                "fitness function failed: {message}"
            )));
        }

        let mut result = PyGaResult::from(result);
        result.final_population = snapshot;
        result.genome_length = self.config.genome_length;
        Ok(result)
    }
}

/// Validates a warm-start population from Python: finite values, rows of
/// `genome_length`, and at most `max_rows` rows.
fn validate_initial_population(
    rows: &[Vec<f64>],
    genome_length: usize,
    max_rows: usize,
) -> PyResult<()> {
    if rows.len() > max_rows {
        return Err(PyValueError::new_err(format!(
            "initial_population has {} rows but the population size is {max_rows}",
            rows.len()
        )));
    }
    for (i, row) in rows.iter().enumerate() {
        if row.len() != genome_length {
            return Err(PyValueError::new_err(format!(
                "initial_population row {i} has length {} but genome_length is {genome_length}",
                row.len()
            )));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "initial_population row {i} contains non-finite values"
            )));
        }
    }
    Ok(())
}

/// Island model genetic algorithm.
#[pyclass(name = "IslandModel")]
pub struct PyIslandModel {
    config: IslandConfig,
    fitness_fn: PyObject,
    selection: Option<SelectionOperator>,
    crossover: Option<RealCrossover>,
    mutation: Option<RealMutation>,
    initial_population: Option<Vec<Vec<f64>>>,
    capture_population: bool,
}

#[pymethods]
impl PyIslandModel {
    /// Creates a new island model.
    ///
    /// Args:
    ///     fitness_fn: A callable that takes a numpy array and returns a finite
    ///         float. NaN and +/-inf results are rejected with a RuntimeError.
    ///     genome_length: Length of each genome.
    ///     num_islands: Number of islands.
    ///     island_population: Population size per island.
    ///     generations: Total generations to evolve.
    ///     migration_interval: Generations between migrations.
    ///     migration_count: Number of individuals to migrate.
    ///     topology: Migration topology (optional).
    ///     mutation_rate: Probability of mutation per gene.
    ///     crossover_rate: Probability of crossover.
    ///     elitism: Number of elite individuals per island.
    ///     lower_bounds: Lower bounds for each gene (optional).
    ///     upper_bounds: Upper bounds for each gene (optional).
    ///     seed: Random seed for reproducibility (optional).
    ///     early_stopping: Stop after this many generations without improvement
    ///         (optional).
    ///     mutation_rate_end: Final mutation rate for linear decay (optional).
    ///     initial_population: Optional 2-D list of known candidates, at most
    ///         ``num_islands * island_population`` rows, distributed
    ///         round-robin across islands; remaining slots stay random.
    ///     capture_population: When true, the result's ``final_population()``
    ///         returns a copy of every final candidate, islands flattened in
    ///         index order.
    #[new]
    #[pyo3(signature = (
        fitness_fn,
        genome_length,
        num_islands = 4,
        island_population = 100,
        generations = 100,
        migration_interval = 10,
        migration_count = 5,
        topology = None,
        mutation_rate = 0.01,
        crossover_rate = 0.8,
        elitism = 2,
        tournament_size = 3,
        lower_bounds = None,
        upper_bounds = None,
        seed = None,
        early_stopping = None,
        mutation_rate_end = None,
        initial_population = None,
        capture_population = false
    ))]
    fn new(
        fitness_fn: PyObject,
        genome_length: usize,
        num_islands: usize,
        island_population: usize,
        generations: usize,
        migration_interval: usize,
        migration_count: usize,
        topology: Option<&PyMigrationTopology>,
        mutation_rate: f64,
        crossover_rate: f64,
        elitism: usize,
        tournament_size: usize,
        lower_bounds: Option<Vec<f64>>,
        upper_bounds: Option<Vec<f64>>,
        seed: Option<u64>,
        early_stopping: Option<usize>,
        mutation_rate_end: Option<f64>,
        initial_population: Option<Vec<Vec<f64>>>,
        capture_population: bool,
    ) -> PyResult<Self> {
        let topo = topology.map(|t| t.inner).unwrap_or(MigrationTopology::Ring);

        let mut builder = IslandConfig::builder();
        builder
            .num_islands(num_islands)
            .island_population(island_population)
            .genome_length(genome_length)
            .generations(generations)
            .migration_interval(migration_interval)
            .migration_count(migration_count)
            .topology(topo)
            .mutation_rate(mutation_rate)
            .crossover_rate(crossover_rate)
            .elitism(elitism)
            .tournament_size(tournament_size);

        if let Some(lb) = lower_bounds {
            builder.lower_bounds(lb);
        }
        if let Some(ub) = upper_bounds {
            builder.upper_bounds(ub);
        }
        if let Some(s) = seed {
            builder.seed(s);
        }
        if let Some(es) = early_stopping {
            builder.early_stopping(es);
        }
        if let Some(mre) = mutation_rate_end {
            builder.mutation_rate_end(mre);
        }

        let config = builder
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        config
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Some(rows) = &initial_population {
            validate_initial_population(
                rows,
                config.genome_length,
                config.num_islands * config.island_population,
            )?;
        }

        Ok(Self {
            config,
            fitness_fn,
            selection: None,
            crossover: None,
            mutation: None,
            initial_population,
            capture_population,
        })
    }

    /// Sets the selection method.
    fn set_selection(&mut self, method: &PySelectionMethod) {
        self.selection = Some(method.inner);
    }

    /// Sets the crossover method.
    fn set_crossover(&mut self, method: &PyCrossoverMethod) {
        self.crossover = Some(method.inner);
    }

    /// Sets the mutation method.
    fn set_mutation(&mut self, method: &PyMutationMethod) {
        self.mutation = Some(method.inner);
    }

    /// Runs the island model.
    ///
    /// Args:
    ///     callback: Optional ``callback(generation, best_fitness,
    ///         best_genes)`` called after each generation (counting from 1),
    ///         once migration for that generation has run. A truthy return
    ///         value stops the run; exceptions propagate.
    #[pyo3(signature = (callback = None))]
    fn run(&self, py: Python<'_>, callback: Option<PyObject>) -> PyResult<PyIslandResult> {
        let callback_error: Mutex<Option<PyErr>> = Mutex::new(None);
        let fitness = PyFitness::new(self.fitness_fn.clone_ref(py));
        let error_slot = Arc::clone(&fitness.error);

        let result = py.allow_threads(|| {
            let mut model: IslandModel<RealGenome, PyFitness> =
                IslandModel::new(self.config.clone(), fitness).unwrap();

            if let Some(rows) = &self.initial_population {
                model = model
                    .with_initial_population(rows.iter().cloned().map(RealGenome::new).collect())
                    .unwrap();
            }

            if let Some(selection) = self.selection {
                model = model.with_selection(selection);
            }

            if let Some(crossover) = self.crossover {
                model = model.with_crossover(CrossoverOperator::Real(crossover));
            }

            if let Some(mutation) = self.mutation {
                model = model.with_mutation(MutationOperator::Real(mutation));
            }

            let result = match &callback {
                Some(cb) => model.run_with_callback(|generation, best| {
                    call_generation_callback(cb, &callback_error, generation, best)
                }),
                None => model.run(),
            };
            let snapshot = self
                .capture_population
                .then(|| flatten_populations(model.islands().iter()));
            (result, snapshot)
        });
        let (result, snapshot) = result;

        if let Some(err) = callback_error.lock().unwrap().take() {
            return Err(err);
        }

        if let Some(message) = error_slot.lock().unwrap().take() {
            return Err(PyRuntimeError::new_err(format!(
                "fitness function failed: {message}"
            )));
        }

        Ok(PyIslandResult {
            best_fitness: result.best_fitness,
            generations: result.generations,
            converged: result.converged,
            best_genes: result.best_individual.genome.genes().to_vec(),
            island_best_fitness: result.island_best_fitness,
            fitness_history: result.fitness_history,
            final_population: snapshot,
            genome_length: self.config.genome_length,
        })
    }
}

// Benchmark functions exposed to Python

/// Sphere function (minimize sum of squares).
#[pyfunction]
fn sphere(x: PyReadonlyArray1<'_, f64>) -> f64 {
    let genes = x.as_array();
    -genes.iter().map(|v| v * v).sum::<f64>()
}

/// Rastrigin function.
#[pyfunction]
fn rastrigin(x: PyReadonlyArray1<'_, f64>) -> f64 {
    use std::f64::consts::PI;
    let genes = x.as_array();
    let n = genes.len() as f64;
    let sum: f64 = genes
        .iter()
        .map(|&v| v * v - 10.0 * (2.0 * PI * v).cos())
        .sum();
    -(10.0 * n + sum)
}

/// Rosenbrock function.
#[pyfunction]
fn rosenbrock(x: PyReadonlyArray1<'_, f64>) -> f64 {
    let genes = x.as_array();
    if genes.len() < 2 {
        return 0.0;
    }
    let sum: f64 = genes
        .iter()
        .zip(genes.iter().skip(1))
        .map(|(&a, &b)| 100.0 * (b - a * a).powi(2) + (1.0 - a).powi(2))
        .sum();
    -sum
}

/// Ackley function.
#[pyfunction]
fn ackley(x: PyReadonlyArray1<'_, f64>) -> f64 {
    use std::f64::consts::{E, PI};
    let genes = x.as_array();
    let n = genes.len() as f64;
    if n == 0.0 {
        return 0.0;
    }
    let sum_sq: f64 = genes.iter().map(|v| v * v).sum();
    let sum_cos: f64 = genes.iter().map(|v| (2.0 * PI * v).cos()).sum();
    let term1 = -20.0 * (-0.2 * (sum_sq / n).sqrt()).exp();
    let term2 = -(sum_cos / n).exp();
    -(term1 + term2 + 20.0 + E)
}

/// Griewank function.
#[pyfunction]
fn griewank(x: PyReadonlyArray1<'_, f64>) -> f64 {
    let genes = x.as_array();
    let sum: f64 = genes.iter().map(|v| v * v / 4000.0).sum();
    let prod: f64 = genes
        .iter()
        .enumerate()
        .map(|(i, &v)| (v / ((i + 1) as f64).sqrt()).cos())
        .product();
    -(sum - prod + 1.0)
}

/// Schwefel function.
#[pyfunction]
fn schwefel(x: PyReadonlyArray1<'_, f64>) -> f64 {
    let genes = x.as_array();
    let n = genes.len() as f64;
    let sum: f64 = genes.iter().map(|&v| v * v.abs().sqrt().sin()).sum();
    -(418.9829 * n - sum)
}

/// Convert a permutation to the `int64` indices handed to Python.
#[allow(clippy::cast_possible_wrap)]
fn order_to_i64(order: &[usize]) -> Vec<i64> {
    order.iter().map(|&i| i as i64).collect()
}

impl FitnessFunction<PermutationGenome> for PyFitness {
    fn evaluate(&self, genome: &PermutationGenome) -> f64 {
        Python::with_gil(|py| {
            let order = order_to_i64(genome.order());
            self.call(py, order.into_pyarray(py).into_any())
        })
    }
}

/// Crossover method for permutation genomes.
#[pyclass(name = "PermutationCrossover")]
#[derive(Clone)]
pub struct PyPermutationCrossover {
    inner: PermutationCrossover,
}

#[pymethods]
impl PyPermutationCrossover {
    /// Order crossover (OX1).
    #[staticmethod]
    fn order() -> Self {
        Self {
            inner: PermutationCrossover::Order,
        }
    }

    /// Partially-mapped crossover (PMX).
    #[staticmethod]
    fn partially_mapped() -> Self {
        Self {
            inner: PermutationCrossover::PartiallyMapped,
        }
    }

    /// Cycle crossover (CX).
    #[staticmethod]
    fn cycle() -> Self {
        Self {
            inner: PermutationCrossover::Cycle,
        }
    }

    /// Edge recombination crossover.
    #[staticmethod]
    fn edge_recombination() -> Self {
        Self {
            inner: PermutationCrossover::EdgeRecombination,
        }
    }
}

/// Mutation method for permutation genomes.
#[pyclass(name = "PermutationMutation")]
#[derive(Clone)]
pub struct PyPermutationMutation {
    inner: PermutationMutation,
}

#[pymethods]
impl PyPermutationMutation {
    /// Swap two random positions.
    #[staticmethod]
    fn swap() -> Self {
        Self {
            inner: PermutationMutation::Swap,
        }
    }

    /// Move an element to a random position.
    #[staticmethod]
    fn insert() -> Self {
        Self {
            inner: PermutationMutation::Insert,
        }
    }

    /// Reverse a random segment.
    #[staticmethod]
    fn inversion() -> Self {
        Self {
            inner: PermutationMutation::Inversion,
        }
    }

    /// Shuffle a random segment.
    #[staticmethod]
    fn scramble() -> Self {
        Self {
            inner: PermutationMutation::Scramble,
        }
    }
}

/// Result of a permutation genetic algorithm run.
#[pyclass(name = "PermutationResult")]
pub struct PyPermutationResult {
    #[pyo3(get)]
    best_fitness: f64,
    #[pyo3(get)]
    generations: usize,
    #[pyo3(get)]
    converged: bool,
    best_order: Vec<i64>,
    fitness_history: Vec<f64>,
}

#[pymethods]
impl PyPermutationResult {
    /// Returns the best ordering as an int64 numpy array.
    fn best_order<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.best_order.clone().into_pyarray(py)
    }

    /// Returns the fitness history as a numpy array.
    fn fitness_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fitness_history.clone().into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "PermutationResult(best_fitness={:.6}, generations={}, converged={})",
            self.best_fitness, self.generations, self.converged
        )
    }
}

/// Genetic algorithm over permutations of `0..genome_length`.
#[pyclass(name = "PermutationGA")]
pub struct PyPermutationGA {
    config: GaConfig,
    fitness_fn: PyObject,
    selection: Option<SelectionOperator>,
    crossover: PermutationCrossover,
    mutation: PermutationMutation,
}

#[pymethods]
impl PyPermutationGA {
    /// Creates a new permutation genetic algorithm.
    ///
    /// Args:
    ///     fitness_fn: A callable that takes an int64 numpy array (a permutation
    ///         of `0..genome_length`) and returns a finite float to maximize.
    ///         NaN and +/-inf results are rejected with a RuntimeError.
    ///     genome_length: Number of items being ordered.
    ///     population_size: Number of individuals in the population.
    ///     generations: Number of generations to evolve.
    ///     mutation_rate: Probability of mutating an offspring.
    ///     crossover_rate: Probability of crossover.
    ///     elitism: Number of elite individuals to preserve.
    ///     tournament_size: Tournament size for the default selection.
    ///     seed: Random seed for reproducibility (optional).
    ///     crossover_method: A `PermutationCrossover` (default: order).
    ///     mutation_method: A `PermutationMutation` (default: swap).
    #[new]
    #[pyo3(signature = (
        fitness_fn,
        genome_length,
        population_size = 100,
        generations = 100,
        mutation_rate = 0.1,
        crossover_rate = 0.8,
        elitism = 2,
        tournament_size = 3,
        seed = None,
        crossover_method = None,
        mutation_method = None
    ))]
    fn new(
        fitness_fn: PyObject,
        genome_length: usize,
        population_size: usize,
        generations: usize,
        mutation_rate: f64,
        crossover_rate: f64,
        elitism: usize,
        tournament_size: usize,
        seed: Option<u64>,
        crossover_method: Option<PyPermutationCrossover>,
        mutation_method: Option<PyPermutationMutation>,
    ) -> PyResult<Self> {
        let mut builder = GaConfig::builder();
        builder
            .population_size(population_size)
            .genome_length(genome_length)
            .generations(generations)
            .mutation_rate(mutation_rate)
            .crossover_rate(crossover_rate)
            .elitism(elitism)
            .tournament_size(tournament_size);
        if let Some(s) = seed {
            builder.seed(s);
        }

        let config = builder
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        config
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok(Self {
            config,
            fitness_fn,
            selection: None,
            crossover: crossover_method.map_or(PermutationCrossover::Order, |m| m.inner),
            mutation: mutation_method.map_or(PermutationMutation::Swap, |m| m.inner),
        })
    }

    /// Sets the selection method.
    fn set_selection(&mut self, method: &PySelectionMethod) {
        self.selection = Some(method.inner);
    }

    /// Runs the genetic algorithm.
    fn run(&self, py: Python<'_>) -> PyResult<PyPermutationResult> {
        let fitness = PyFitness::new(self.fitness_fn.clone_ref(py));
        let error_slot = Arc::clone(&fitness.error);

        let result = py.allow_threads(|| {
            let mut ga: GeneticAlgorithm<PermutationGenome, PyFitness> =
                GeneticAlgorithm::new(self.config.clone(), fitness).unwrap();

            if let Some(selection) = self.selection {
                ga = ga.with_selection(selection);
            }

            ga.with_crossover(CrossoverOperator::Permutation(self.crossover))
                .with_mutation(MutationOperator::Permutation(self.mutation))
                .run()
        });

        if let Some(message) = error_slot.lock().unwrap().take() {
            return Err(PyRuntimeError::new_err(format!(
                "fitness function failed: {message}"
            )));
        }

        Ok(PyPermutationResult {
            best_fitness: result.best_fitness,
            generations: result.generations,
            converged: result.converged,
            best_order: order_to_i64(result.best_individual.genome.order()),
            fitness_history: result.fitness_history,
        })
    }
}

/// Convert a binary genome to the bools handed to Python.
fn bits_to_bools(genome: &BinaryGenome) -> Vec<bool> {
    genome.bits().iter().map(|b| *b).collect()
}

impl FitnessFunction<BinaryGenome> for PyFitness {
    fn evaluate(&self, genome: &BinaryGenome) -> f64 {
        Python::with_gil(|py| {
            let bits = bits_to_bools(genome);
            self.call(py, bits.into_pyarray(py).into_any())
        })
    }
}

/// Crossover method for binary genomes.
#[pyclass(name = "BinaryCrossover")]
#[derive(Clone)]
pub struct PyBinaryCrossover {
    inner: BinaryCrossover,
}

#[pymethods]
impl PyBinaryCrossover {
    /// Single-point crossover.
    #[staticmethod]
    fn single_point() -> Self {
        Self {
            inner: BinaryCrossover::SinglePoint,
        }
    }

    /// Two-point crossover.
    #[staticmethod]
    fn two_point() -> Self {
        Self {
            inner: BinaryCrossover::TwoPoint,
        }
    }

    /// Uniform crossover; each bit comes from the first parent with probability `prob`.
    #[staticmethod]
    #[pyo3(signature = (prob=0.5))]
    fn uniform(prob: f64) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&prob) {
            return Err(PyValueError::new_err(format!(
                "prob must be in [0, 1], got {prob}"
            )));
        }
        Ok(Self {
            inner: BinaryCrossover::Uniform(prob),
        })
    }
}

/// Mutation method for binary genomes.
#[pyclass(name = "BinaryMutation")]
#[derive(Clone)]
pub struct PyBinaryMutation {
    inner: BinaryMutation,
}

#[pymethods]
impl PyBinaryMutation {
    /// Flip each bit independently with the mutation rate.
    #[staticmethod]
    fn bit_flip() -> Self {
        Self {
            inner: BinaryMutation::BitFlip,
        }
    }

    /// Flip one random bit.
    #[staticmethod]
    fn single_bit_flip() -> Self {
        Self {
            inner: BinaryMutation::SingleBitFlip,
        }
    }
}

/// Result of a binary genetic algorithm run.
#[pyclass(name = "BinaryResult")]
pub struct PyBinaryResult {
    #[pyo3(get)]
    best_fitness: f64,
    #[pyo3(get)]
    generations: usize,
    #[pyo3(get)]
    converged: bool,
    best_bits: Vec<bool>,
    fitness_history: Vec<f64>,
}

#[pymethods]
impl PyBinaryResult {
    /// Returns the best bit string as a bool numpy array.
    fn best_bits<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.best_bits.clone().into_pyarray(py)
    }

    /// Returns the fitness history as a numpy array.
    fn fitness_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.fitness_history.clone().into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "BinaryResult(best_fitness={:.6}, generations={}, converged={})",
            self.best_fitness, self.generations, self.converged
        )
    }
}

/// Genetic algorithm over bit strings of length `genome_length`.
#[pyclass(name = "BinaryGA")]
pub struct PyBinaryGA {
    config: GaConfig,
    fitness_fn: PyObject,
    selection: Option<SelectionOperator>,
    crossover: BinaryCrossover,
    mutation: BinaryMutation,
}

#[pymethods]
impl PyBinaryGA {
    /// Creates a new binary genetic algorithm.
    ///
    /// Args:
    ///     fitness_fn: A callable that takes a bool numpy array of length
    ///         `genome_length` and returns a finite float to maximize.
    ///         NaN and +/-inf results are rejected with a RuntimeError.
    ///     genome_length: Number of bits.
    ///     population_size: Number of individuals in the population.
    ///     generations: Number of generations to evolve.
    ///     mutation_rate: Per-bit flip probability (bit_flip mutation).
    ///     crossover_rate: Probability of crossover.
    ///     elitism: Number of elite individuals to preserve.
    ///     tournament_size: Tournament size for the default selection.
    ///     seed: Random seed for reproducibility (optional).
    ///     crossover_method: A `BinaryCrossover` (default: two_point).
    ///     mutation_method: A `BinaryMutation` (default: bit_flip).
    #[new]
    #[pyo3(signature = (
        fitness_fn,
        genome_length,
        population_size = 100,
        generations = 100,
        mutation_rate = 0.01,
        crossover_rate = 0.8,
        elitism = 2,
        tournament_size = 3,
        seed = None,
        crossover_method = None,
        mutation_method = None
    ))]
    fn new(
        fitness_fn: PyObject,
        genome_length: usize,
        population_size: usize,
        generations: usize,
        mutation_rate: f64,
        crossover_rate: f64,
        elitism: usize,
        tournament_size: usize,
        seed: Option<u64>,
        crossover_method: Option<PyBinaryCrossover>,
        mutation_method: Option<PyBinaryMutation>,
    ) -> PyResult<Self> {
        let mut builder = GaConfig::builder();
        builder
            .population_size(population_size)
            .genome_length(genome_length)
            .generations(generations)
            .mutation_rate(mutation_rate)
            .crossover_rate(crossover_rate)
            .elitism(elitism)
            .tournament_size(tournament_size);
        if let Some(s) = seed {
            builder.seed(s);
        }

        let config = builder
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        config
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        Ok(Self {
            config,
            fitness_fn,
            selection: None,
            crossover: crossover_method.map_or(BinaryCrossover::TwoPoint, |m| m.inner),
            mutation: mutation_method.map_or(BinaryMutation::BitFlip, |m| m.inner),
        })
    }

    /// Sets the selection method.
    fn set_selection(&mut self, method: &PySelectionMethod) {
        self.selection = Some(method.inner);
    }

    /// Runs the genetic algorithm.
    fn run(&self, py: Python<'_>) -> PyResult<PyBinaryResult> {
        let fitness = PyFitness::new(self.fitness_fn.clone_ref(py));
        let error_slot = Arc::clone(&fitness.error);

        let result = py.allow_threads(|| {
            let mut ga: GeneticAlgorithm<BinaryGenome, PyFitness> =
                GeneticAlgorithm::new(self.config.clone(), fitness).unwrap();

            if let Some(selection) = self.selection {
                ga = ga.with_selection(selection);
            }

            ga.with_crossover(CrossoverOperator::Binary(self.crossover))
                .with_mutation(MutationOperator::Binary(self.mutation))
                .run()
        });

        if let Some(message) = error_slot.lock().unwrap().take() {
            return Err(PyRuntimeError::new_err(format!(
                "fitness function failed: {message}"
            )));
        }

        Ok(PyBinaryResult {
            best_fitness: result.best_fitness,
            generations: result.generations,
            converged: result.converged,
            best_bits: bits_to_bools(&result.best_individual.genome),
            fitness_history: result.fitness_history,
        })
    }
}
