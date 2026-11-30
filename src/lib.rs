//! # `ParGA` - Parallel Genetic Algorithm Library
//!
//! A high-performance genetic algorithm library written in Rust with Python bindings.
//!
//! ## Features
//!
//! - **Multiple genome types**: Binary, Real-valued, and Permutation
//! - **Island model**: Parallel evolution with configurable migration
//! - **Flexible operators**: Selection, crossover, and mutation strategies
//! - **Built-in benchmarks**: Standard optimization test functions
//! - **Python bindings**: Seamless integration via `PyO3`
//!
//! ## Example
//!
//! ```rust
//! use parga::prelude::*;
//!
//! // Create and run the genetic algorithm with built-in Sphere function
//! let config = GaConfig::builder()
//!     .population_size(100)
//!     .genome_length(10)
//!     .generations(100)
//!     .build()
//!     .unwrap();
//!
//! // Use the built-in Sphere benchmark (minimizes sum of squares)
//! let mut ga: GeneticAlgorithm<RealGenome, _> = GeneticAlgorithm::new(config, Sphere).unwrap();
//! let result = ga.run();
//!
//! println!("Best fitness: {}", result.best_fitness);
//! ```

#![warn(clippy::all, clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::return_self_not_must_use)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::cognitive_complexity)]

pub mod error;
pub mod fitness;
pub mod genome;
pub mod island;
pub mod operators;
pub mod population;
pub mod rng;
mod validation;

#[cfg(feature = "python")]
pub mod python;

use rand::rngs::StdRng;
use rand::Rng;
use std::collections::HashSet;

use operators::mutation::resolve_spread_mutation;

pub use error::{Error, Result};
pub use fitness::FitnessFunction;
pub use genome::{BinaryGenome, Genome, PermutationGenome, RealGenome};
pub use island::{IslandConfig, IslandModel, MigrationTopology};
pub use operators::{
    crossover::{differential_children, Crossover, CrossoverOperator, RealCrossover},
    mutation::{Mutation, MutationOperator},
    selection::{Selection, SelectionOperator},
};
pub use population::{Individual, Population, PopulationConfig};

/// Offspring duplicate repair mode (opt-in).
///
/// Mirrors pymoo's `eliminate_duplicates=True`: after crossover/mutation and
/// before evaluation, offspring whose quantized genome matches an existing
/// member of the next population are replaced with a fresh in-bounds random
/// genome. Replacement happens before any fitness evaluation, so the repair
/// never costs extra fitness evaluations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DuplicateRepair {
    /// No repair (default; byte-identical to pre-repair behavior).
    Off,
    /// Collide on exact gene equality (bit-level f64 identity).
    Exact,
    /// Collide on genes quantized to a grid of this width.
    Tolerance(f64),
}

impl DuplicateRepair {
    fn enabled(&self) -> bool {
        !matches!(self, DuplicateRepair::Off)
    }

    /// Quantizes one gene to its collision key component.
    #[allow(clippy::cast_possible_wrap)] // bit-pattern reinterpretation: a bijection on f64
    fn gene_key(&self, gene: f64) -> i64 {
        match self {
            DuplicateRepair::Off => 0,
            // Bit pattern reinterpretation keeps distinct f64s distinct.
            DuplicateRepair::Exact => gene.to_bits() as i64,
            DuplicateRepair::Tolerance(t) => (gene / t).round() as i64,
        }
    }
}

/// Configuration for the genetic algorithm.
#[derive(Debug, Clone, derive_builder::Builder)]
pub struct GaConfig {
    /// Number of individuals in the population.
    #[builder(default = "100")]
    pub population_size: usize,

    /// Length of each genome.
    pub genome_length: usize,

    /// Number of generations to evolve.
    #[builder(default = "100")]
    pub generations: usize,

    /// Mutation rate (probability of mutation per gene).
    #[builder(default = "0.01")]
    pub mutation_rate: f64,

    /// Crossover rate (probability of crossover).
    #[builder(default = "0.8")]
    pub crossover_rate: f64,

    /// Number of elite individuals to preserve.
    #[builder(default = "2")]
    pub elitism: usize,

    /// Tournament size for tournament selection.
    #[builder(default = "3")]
    pub tournament_size: usize,

    /// Lower bounds for real-valued genomes.
    #[builder(default = "None", setter(strip_option))]
    pub lower_bounds: Option<Vec<f64>>,

    /// Upper bounds for real-valued genomes.
    #[builder(default = "None", setter(strip_option))]
    pub upper_bounds: Option<Vec<f64>>,

    /// Random seed for reproducibility.
    #[builder(default = "None", setter(strip_option))]
    pub seed: Option<u64>,

    /// Stop early if best fitness hasn't improved for this many generations.
    /// None means no early stopping (run all generations).
    #[builder(default = "None", setter(strip_option))]
    pub early_stopping: Option<usize>,

    /// Reinitialize non-elite population when fitness stagnates for this many
    /// generations. Keeps the top `elitism` individuals and randomizes the rest.
    /// None means no restart (default).
    #[builder(default = "None", setter(strip_option))]
    pub restart_on_stagnation: Option<usize>,

    /// Number of polish evaluations to spend on coordinate-wise pattern search
    /// against the best individual each generation. Each trial move costs one
    /// fitness evaluation, charged against this budget. 0 or None means no
    /// local search (default).
    ///
    /// Only genomes whose [`Genome::supports_local_search`] returns true honor
    /// this setting — that is `RealGenome` (and any custom continuous genome
    /// opting in). For `BinaryGenome` and `PermutationGenome` the moves have no
    /// meaningful representation, so the setting is ignored.
    #[builder(default = "None", setter(strip_option))]
    pub local_search_iters: Option<usize>,

    /// Final mutation rate for linear decay. If set, the mutation rate linearly
    /// interpolates from `mutation_rate` to `mutation_rate_end` over the generations.
    #[builder(default = "None", setter(strip_option))]
    pub mutation_rate_end: Option<f64>,

    /// Number of worst individuals to replace with random ones each generation.
    /// Provides continuous diversity injection. None means no immigrants (default).
    #[builder(default = "None", setter(strip_option))]
    pub random_immigrants: Option<usize>,

    /// Replace duplicate offspring with fresh in-bounds random genomes after
    /// crossover/mutation and before evaluation (pymoo-style diversity
    /// injection). [`DuplicateRepair::Off`] is the default and leaves behavior
    /// byte-identical to a build without this option.
    #[builder(default = "DuplicateRepair::Off")]
    pub duplicate_repair: DuplicateRepair,
}

impl GaConfig {
    /// Creates a new builder for `GaConfig`.
    pub fn builder() -> GaConfigBuilder {
        GaConfigBuilder::default()
    }

    /// Returns the bounds as tuples, using defaults if not specified.
    pub fn bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let lower = self
            .lower_bounds
            .clone()
            .unwrap_or_else(|| vec![-10.0; self.genome_length]);
        let upper = self
            .upper_bounds
            .clone()
            .unwrap_or_else(|| vec![10.0; self.genome_length]);
        (lower, upper)
    }

    /// Validates that this configuration can be executed safely.
    ///
    /// # Errors
    /// Returns a configuration error when any semantic invariant is violated.
    pub fn validate(&self) -> Result<()> {
        validation::validate_common(
            self.population_size,
            self.genome_length,
            self.elitism,
            self.tournament_size,
            self.mutation_rate,
            self.crossover_rate,
            self.lower_bounds.as_deref(),
            self.upper_bounds.as_deref(),
        )?;
        if let Some(rate) = self.mutation_rate_end {
            validation::validate_rate("mutation_rate_end", rate)?;
        }
        if self.early_stopping == Some(0) {
            return Err(Error::Config(
                "early_stopping must be greater than zero".into(),
            ));
        }
        if self.restart_on_stagnation == Some(0) {
            return Err(Error::Config(
                "restart_on_stagnation must be greater than zero".into(),
            ));
        }
        if self.random_immigrants.unwrap_or(0) > self.population_size {
            return Err(Error::Config(
                "random_immigrants must not exceed population_size".into(),
            ));
        }
        if let DuplicateRepair::Tolerance(t) = self.duplicate_repair {
            if !t.is_finite() || t <= 0.0 {
                return Err(Error::Config(
                    "duplicate_repair tolerance must be finite and greater than zero".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Result of a genetic algorithm run.
#[derive(Debug, Clone)]
pub struct GaResult<G: Genome> {
    /// The best individual found.
    pub best_individual: Individual<G>,
    /// Best fitness value.
    pub best_fitness: f64,
    /// Number of generations evolved.
    pub generations: usize,
    /// Fitness history (best fitness per generation).
    pub fitness_history: Vec<f64>,
    /// Whether the algorithm converged.
    pub converged: bool,
}

/// Main genetic algorithm executor.
pub struct GeneticAlgorithm<G, F>
where
    G: Genome,
    F: FitnessFunction<G>,
{
    config: GaConfig,
    population: Population<G>,
    fitness_fn: F,
    selection: SelectionOperator,
    crossover: CrossoverOperator<G>,
    mutation: MutationOperator<G>,
    generation: usize,
    fitness_history: Vec<f64>,
    cached_lower: Vec<f64>,
    cached_upper: Vec<f64>,
    rng: StdRng,
}

impl<G, F> GeneticAlgorithm<G, F>
where
    G: Genome + Clone + Send + Sync + Default,
    F: FitnessFunction<G> + Sync,
    SelectionOperator: Selection<G>,
    CrossoverOperator<G>: Crossover<G>,
    MutationOperator<G>: Mutation<G>,
{
    /// Creates a new genetic algorithm instance.
    ///
    /// # Errors
    /// Returns a configuration error when `config` cannot be executed safely.
    pub fn new(config: GaConfig, fitness_fn: F) -> Result<Self> {
        config.validate()?;
        let mut rng = rng::create_rng(config.seed);
        let (lower, upper) = config.bounds();
        let population = Population::random(&mut rng, config.population_size, &lower, &upper);

        Ok(Self {
            selection: SelectionOperator::Tournament(config.tournament_size),
            crossover: CrossoverOperator::default(),
            mutation: MutationOperator::default(),
            cached_lower: lower,
            cached_upper: upper,
            config,
            population,
            fitness_fn,
            generation: 0,
            fitness_history: Vec::new(),
            rng,
        })
    }

    /// Creates a genetic algorithm with custom operators.
    ///
    /// # Errors
    /// Returns a configuration error when `config` cannot be executed safely.
    pub fn with_operators(
        config: GaConfig,
        fitness_fn: F,
        population: Population<G>,
        selection: SelectionOperator,
        crossover: CrossoverOperator<G>,
        mutation: MutationOperator<G>,
    ) -> Result<Self> {
        config.validate()?;
        if population.is_empty() {
            return Err(Error::Config("population must not be empty".into()));
        }
        let rng = rng::create_rng(config.seed);
        let (lower, upper) = config.bounds();
        Ok(Self {
            config,
            population,
            fitness_fn,
            selection,
            crossover,
            mutation,
            generation: 0,
            fitness_history: Vec::new(),
            cached_lower: lower,
            cached_upper: upper,
            rng,
        })
    }

    /// Seeds the population with known candidates (warm start).
    ///
    /// The supplied genomes replace the first `genomes.len()` randomly
    /// generated individuals; the rest stay random, so seeded runs remain
    /// reproducible. Genes are clamped to the configured bounds.
    ///
    /// # Errors
    /// Returns a configuration error when more genomes than `population_size`
    /// are supplied or a genome's length differs from `genome_length`.
    pub fn with_initial_population(mut self, genomes: Vec<G>) -> Result<Self> {
        if genomes.len() > self.config.population_size {
            return Err(Error::Config(
                "initial population must not exceed population_size".into(),
            ));
        }
        for (slot, mut genome) in self.population.individuals_mut().iter_mut().zip(genomes) {
            if genome.len() != self.config.genome_length {
                return Err(Error::Config(
                    "initial genome length must match genome_length".into(),
                ));
            }
            genome.clamp_to_bounds(&self.cached_lower, &self.cached_upper);
            *slot = Individual::new(genome);
        }
        Ok(self)
    }

    /// Sets the selection operator.
    pub fn with_selection(mut self, selection: SelectionOperator) -> Self {
        self.selection = selection;
        self
    }

    /// Sets the crossover operator.
    pub fn with_crossover(mut self, crossover: CrossoverOperator<G>) -> Self {
        self.crossover = crossover;
        self
    }

    /// Sets the mutation operator.
    pub fn with_mutation(mut self, mutation: MutationOperator<G>) -> Self {
        self.mutation = mutation;
        self
    }

    /// Runs the genetic algorithm for the configured number of generations.
    pub fn run(&mut self) -> GaResult<G> {
        self.run_with_callback(|_, _| false)
    }

    /// Runs like [`run`](Self::run), invoking `callback` after each completed
    /// generation with the 1-based generation count and the current best
    /// individual. Returning `true` stops the run after that generation.
    pub fn run_with_callback<C>(&mut self, mut callback: C) -> GaResult<G>
    where
        C: FnMut(usize, &Individual<G>) -> bool,
    {
        // Evaluate initial population
        self.evaluate_population();

        let early_stopping = self.config.early_stopping;
        let restart_patience = self.config.restart_on_stagnation;
        let mutation_rate_start = self.config.mutation_rate;
        let mutation_rate_end = self.config.mutation_rate_end;
        let total_gens = self.config.generations;
        let mut stagnation_count: usize = 0;
        let mut best_so_far = f64::NEG_INFINITY;

        for gen in 0..total_gens {
            // Adaptive mutation rate: linear interpolation
            if let Some(end_rate) = mutation_rate_end {
                let t = gen as f64 / total_gens.max(1) as f64;
                self.config.mutation_rate =
                    mutation_rate_start + t * (end_rate - mutation_rate_start);
            }

            self.step();

            let current_best = self
                .fitness_history
                .last()
                .copied()
                .unwrap_or(f64::NEG_INFINITY);

            if current_best > best_so_far + 1e-12 {
                best_so_far = current_best;
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }

            // Restart: reinitialize non-elite population on stagnation
            if let Some(patience) = restart_patience {
                if stagnation_count >= patience && stagnation_count % patience == 0 {
                    let elitism = self.config.elitism;
                    let genome_length = self.config.genome_length;
                    let lower = &self.cached_lower;
                    let upper = &self.cached_upper;
                    let restart_rng = &mut self.rng;
                    let individuals = self.population.individuals_mut();
                    for ind in individuals.iter_mut().skip(elitism) {
                        *ind = Individual::new(G::random(
                            &mut *restart_rng,
                            genome_length,
                            lower,
                            upper,
                        ));
                    }
                    self.score_population();
                    // Refresh this generation's entry instead of appending a second one.
                    if let Some(best) = self.population.best() {
                        let best_fitness = best.fitness.unwrap_or(f64::NEG_INFINITY);
                        if let Some(last) = self.fitness_history.last_mut() {
                            *last = best_fitness;
                        }
                    }
                }
            }

            if let Some(best) = self.population.best() {
                if callback(gen + 1, best) {
                    break;
                }
            }

            // Early stopping check (only if no restart is configured)
            if restart_patience.is_none() {
                if let Some(patience) = early_stopping {
                    if stagnation_count >= patience {
                        break;
                    }
                }
            }
        }

        self.result()
    }

    /// Runs a single generation step.
    pub fn step(&mut self) {
        // Selection
        let parents = self.selection.select(
            &self.population,
            self.config.population_size - self.config.elitism,
            &mut self.rng,
        );

        // Create new population with elites
        let mut new_individuals: Vec<Individual<G>> =
            Vec::with_capacity(self.config.population_size);
        new_individuals.extend(
            self.population
                .individuals()
                .iter()
                .take(self.config.elitism)
                .cloned(),
        );

        // Crossover and mutation using cached bounds
        let lower = &self.cached_lower;
        let upper = &self.cached_upper;
        let resolved = self
            .mutation
            .for_generation(self.generation, self.config.generations);
        let mutation = resolve_spread_mutation(
            &resolved,
            &self.population,
            &self.cached_lower,
            &self.cached_upper,
        );
        // DE-style difference crossover ignores the selected parents and
        // works off the whole population (best base + fresh random donors).
        let differential_f = match &self.crossover {
            CrossoverOperator::Real(RealCrossover::Differential { f }) => Some(*f),
            _ => None,
        };
        for chunk in parents.chunks(2) {
            if chunk.len() == 2 {
                let (mut child1, mut child2) = if self.rng.gen::<f64>() < self.config.crossover_rate
                {
                    match differential_f {
                        Some(f) => {
                            differential_children(self.population.individuals(), f, &mut self.rng)
                        }
                        None => self.crossover.crossover(
                            &chunk[0].genome,
                            &chunk[1].genome,
                            &mut self.rng,
                        ),
                    }
                } else {
                    (chunk[0].genome.clone(), chunk[1].genome.clone())
                };
                child1.clamp_to_bounds(lower, upper);
                child2.clamp_to_bounds(lower, upper);

                let mut ind1 = Individual::new(child1);
                let mut ind2 = Individual::new(child2);

                mutation.mutate(
                    &mut ind1.genome,
                    self.config.mutation_rate,
                    lower,
                    upper,
                    &mut self.rng,
                );
                mutation.mutate(
                    &mut ind2.genome,
                    self.config.mutation_rate,
                    lower,
                    upper,
                    &mut self.rng,
                );

                new_individuals.push(ind1);
                if new_individuals.len() < self.config.population_size {
                    new_individuals.push(ind2);
                }
            } else if !chunk.is_empty() {
                let mut ind = chunk[0].clone();
                mutation.mutate(
                    &mut ind.genome,
                    self.config.mutation_rate,
                    lower,
                    upper,
                    &mut self.rng,
                );
                new_individuals.push(ind);
            }
        }

        // Duplicate repair: swap collisions for fresh random genomes before
        // any evaluation, so the repair costs zero fitness evaluations.
        if self.config.duplicate_repair.enabled() {
            Self::repair_duplicate_offspring(
                &mut new_individuals,
                self.config.elitism,
                self.config.duplicate_repair,
                &mut self.rng,
                lower,
                upper,
            );
        }

        self.population = Population::from_individuals(new_individuals);
        self.evaluate_population();

        // Random immigrants: replace worst individuals with random ones
        if let Some(n_immigrants) = self.config.random_immigrants {
            if n_immigrants > 0 {
                let pop_size = self.population.len();
                let genome_length = self.config.genome_length;
                let lower = &self.cached_lower;
                let upper = &self.cached_upper;
                let start = pop_size.saturating_sub(n_immigrants);
                let imm_rng = &mut self.rng;
                let individuals = self.population.individuals_mut();
                for ind in individuals.iter_mut().skip(start) {
                    *ind = Individual::new(G::random(&mut *imm_rng, genome_length, lower, upper));
                }
                // Evaluate the new immigrants
                let immigrant_genomes: Vec<&G> = self
                    .population
                    .individuals()
                    .iter()
                    .skip(start)
                    .map(|ind| &ind.genome)
                    .collect();
                let results = self.fitness_fn.evaluate_batch(&immigrant_genomes);
                for (i, fitness) in results.into_iter().enumerate() {
                    self.population.individuals_mut()[start + i].fitness = Some(fitness);
                }
                self.population.sort_by_fitness();
            }
        }

        // Local search on the best individual (real-valued genomes only)
        if let Some(iters) = self.config.local_search_iters {
            if iters > 0 && G::supports_local_search() {
                self.local_search(iters);
            }
        }

        self.generation += 1;
    }

    /// Replace duplicate offspring with fresh in-bounds random genomes.
    ///
    /// Collision domain is the entire next population: the carried-over elite
    /// prefix plus every previously placed offspring. Runs before evaluation,
    /// so replaced individuals are unevaluated and cost no fitness calls.
    fn repair_duplicate_offspring(
        individuals: &mut [Individual<G>],
        elitism: usize,
        mode: DuplicateRepair,
        rng: &mut StdRng,
        lower: &[f64],
        upper: &[f64],
    ) {
        let mut seen: HashSet<Vec<i64>> = HashSet::with_capacity(individuals.len());
        if !mode.enabled() {
            return;
        }
        for (index, ind) in individuals.iter().enumerate() {
            if index >= elitism {
                break;
            }
            seen.insert(
                ind.genome
                    .as_f64_vec()
                    .iter()
                    .map(|g| mode.gene_key(*g))
                    .collect(),
            );
        }
        let length = individuals.first().map_or(0, |ind| ind.genome.len());
        for ind in individuals.iter_mut().skip(elitism) {
            let mut key: Vec<i64> = ind
                .genome
                .as_f64_vec()
                .iter()
                .map(|g| mode.gene_key(*g))
                .collect();
            if seen.contains(&key) {
                // A fresh draw escaping the seen-set is a measure-zero
                // miss except on degenerate domains (bounds narrower than
                // the tolerance grid); cap the attempts and accept the
                // last draw so the step can never hang.
                for _ in 0..64 {
                    let fresh = G::random(rng, length, lower, upper);
                    key = fresh
                        .as_f64_vec()
                        .iter()
                        .map(|g| mode.gene_key(*g))
                        .collect();
                    if !seen.contains(&key) {
                        *ind = Individual::new(fresh);
                        break;
                    }
                }
            }
            seen.insert(key);
        }
    }

    /// Apply coordinate-wise pattern search (Hooke-Jeeves polish) to the best
    /// individual.
    ///
    /// Each round runs an exploratory sweep — a `+step` then a `-step` move
    /// per coordinate, taking the first improving one — then extrapolates a
    /// pattern move along the accepted direction. The pattern move is what
    /// lets the search walk Rosenbrock-style ravines instead of zigzagging
    /// across them. When a round accepts nothing, every step is halved.
    /// Terminates when the evaluation budget (`iterations`, one fitness call
    /// per trial) is spent or the steps collapse below the resolution of each
    /// gene's range.
    ///
    /// Only called for genomes whose `Genome::supports_local_search` is true,
    /// because the moves are expressed in real-valued gene space.
    fn local_search(&mut self, iterations: usize) {
        let best = match self.population.best() {
            Some(b) => b.clone(),
            None => return,
        };
        let best_fitness = best.fitness.unwrap_or(f64::NEG_INFINITY);
        let mut base: Vec<f64> = best.genome.as_f64_vec();
        let mut base_fitness = best_fitness;

        let lower = self.cached_lower.clone();
        let upper = self.cached_upper.clone();
        let len = base.len();

        // Per-coordinate step, seeded at 1% of each gene's range — the same
        // scale the previous random perturber explored. Steps halve when a
        // round accepts nothing and double (up to the seed) when it accepts,
        // so the search can travel once it is descending.
        let seed_steps: Vec<f64> = (0..len).map(|i| (upper[i] - lower[i]) * 0.01).collect();
        let mut steps = seed_steps.clone();

        let mut used = 0usize;
        'search: while used < iterations {
            // Exploratory sweep from the current base.
            let mut current = base.clone();
            let mut current_fitness = base_fitness;
            let mut accepted = false;
            for i in 0..len {
                for &sign in &[1.0, -1.0] {
                    if used >= iterations {
                        break 'search;
                    }
                    let old = current[i];
                    let moved = (old + sign * steps[i]).clamp(lower[i], upper[i]);
                    // Deliberate exact comparison: clamping is the only way a
                    // move can produce the bit-identical coordinate.
                    #[allow(clippy::float_cmp)]
                    if moved == old {
                        continue; // pinned against a bound; nothing to try
                    }
                    current[i] = moved;
                    let candidate = G::from_f64_vec(current.clone());
                    let fitness = self.fitness_fn.evaluate(&candidate);
                    used += 1;
                    if fitness > current_fitness {
                        current_fitness = fitness;
                        accepted = true;
                        break;
                    }
                    current[i] = old;
                }
            }

            if !accepted {
                for step in &mut steps {
                    *step *= 0.5;
                }
                // Stop once every step is below its gene's representable scale.
                if steps
                    .iter()
                    .enumerate()
                    .all(|(i, &s)| s <= (upper[i] - lower[i]) * f64::EPSILON)
                {
                    break;
                }
                continue;
            }
            for (step, &seed) in steps.iter_mut().zip(seed_steps.iter()) {
                *step = (*step * 2.0).min(seed);
            }

            // Pattern move: extrapolate along the accepted direction
            // (current - sweep start). Keep it when it improves.
            let direction: Vec<f64> = current
                .iter()
                .zip(base.iter())
                .map(|(&c, &b)| c - b)
                .collect();
            let projected: Vec<f64> = current
                .iter()
                .zip(direction.iter())
                .enumerate()
                .map(|(i, (&c, &d))| (c + d).clamp(lower[i], upper[i]))
                .collect();
            if projected != current && used < iterations {
                let candidate = G::from_f64_vec(projected.clone());
                let fitness = self.fitness_fn.evaluate(&candidate);
                used += 1;
                if fitness > current_fitness {
                    base = projected;
                    base_fitness = fitness;
                    continue;
                }
            }
            base = current;
            base_fitness = current_fitness;
        }

        if base_fitness > best_fitness {
            let mut improved = Individual::new(G::from_f64_vec(base));
            improved.fitness = Some(base_fitness);
            // Replace the best individual
            self.population.individuals_mut()[0] = improved;
            // Update fitness history
            if let Some(last) = self.fitness_history.last_mut() {
                *last = base_fitness;
            }
        }
    }

    /// Evaluates fitness for all individuals in the population and records the
    /// best fitness as this generation's `fitness_history` entry.
    fn evaluate_population(&mut self) {
        self.score_population();

        // Record best fitness
        if let Some(best) = self.population.best() {
            self.fitness_history
                .push(best.fitness.unwrap_or(f64::NEG_INFINITY));
        }
    }

    /// Evaluates fitness for all unevaluated individuals and re-sorts the
    /// population, without touching `fitness_history`.
    fn score_population(&mut self) {
        // Collect indices that need evaluation
        let unevaluated: Vec<usize> = self
            .population
            .individuals()
            .iter()
            .enumerate()
            .filter(|(_, ind)| ind.fitness.is_none())
            .map(|(i, _)| i)
            .collect();

        if !unevaluated.is_empty() {
            // Collect genome references for batch evaluation
            let genomes: Vec<&G> = unevaluated
                .iter()
                .map(|&i| &self.population.individuals()[i].genome)
                .collect();

            let results = self.fitness_fn.evaluate_batch(&genomes);

            // Assign results back
            for (idx, fitness) in unevaluated.into_iter().zip(results) {
                self.population.individuals_mut()[idx].fitness = Some(fitness);
            }
        }

        // Sort by fitness (descending - higher is better)
        self.population.sort_by_fitness();
    }

    /// Returns the current best individual.
    pub fn best(&self) -> Option<&Individual<G>> {
        self.population.best()
    }

    /// Returns the current population.
    pub fn population(&self) -> &Population<G> {
        &self.population
    }

    /// Returns the current generation number.
    pub fn generation(&self) -> usize {
        self.generation
    }

    /// Builds the final result.
    fn result(&self) -> GaResult<G> {
        let best = self
            .population
            .best()
            .cloned()
            .unwrap_or_else(|| Individual::new(G::default()));
        let best_fitness = best.fitness.unwrap_or(f64::NEG_INFINITY);

        // Check for convergence (fitness hasn't improved significantly in last 10 generations)
        let converged = if self.fitness_history.len() >= 10 {
            let recent: Vec<_> = self.fitness_history.iter().rev().take(10).collect();
            let variance = statistical_variance(recent.iter().copied().copied());
            variance < 1e-10
        } else {
            false
        };

        GaResult {
            best_individual: best,
            best_fitness,
            generations: self.generation,
            fitness_history: self.fitness_history.clone(),
            converged,
        }
    }
}

fn statistical_variance<I: Iterator<Item = f64>>(iter: I) -> f64 {
    let values: Vec<f64> = iter.collect();
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / values.len() as f64
}

#[cfg(test)]
mod duplicate_repair_tests {
    use super::*;
    use crate::rng::create_rng;

    fn individual(genes: Vec<f64>) -> Individual<RealGenome> {
        Individual::new(RealGenome::new(genes))
    }

    fn repair(
        individuals: &mut [Individual<RealGenome>],
        elitism: usize,
        mode: DuplicateRepair,
        seed: u64,
    ) {
        let mut rng = create_rng(Some(seed));
        let lower = vec![-5.0; 2];
        let upper = vec![5.0; 2];
        GeneticAlgorithm::<RealGenome, fitness::benchmarks::Sphere>::repair_duplicate_offspring(
            individuals,
            elitism,
            mode,
            &mut rng,
            &lower,
            &upper,
        );
    }

    #[test]
    fn repair_only_replaces_duplicates() {
        let mut individuals = vec![
            individual(vec![1.0, 1.0]), // elite
            individual(vec![2.0, 2.0]), // distinct offspring
            individual(vec![1.0, 1.0]), // duplicate of the elite
        ];
        let before = individuals[1].genome.as_f64_vec();
        repair(&mut individuals, 1, DuplicateRepair::Exact, 42);
        assert_eq!(individuals[0].genome.as_f64_vec(), vec![1.0, 1.0]);
        assert_eq!(individuals[1].genome.as_f64_vec(), before);
        assert_ne!(individuals[2].genome.as_f64_vec(), vec![1.0, 1.0]);
    }

    #[test]
    fn replaced_genomes_are_in_bounds_and_distinct() {
        let mut individuals: Vec<_> = (0..8).map(|_| individual(vec![0.0, 0.0])).collect();
        repair(&mut individuals, 1, DuplicateRepair::Exact, 7);
        let mut seen: Vec<Vec<f64>> = Vec::new();
        for (index, ind) in individuals.iter().enumerate() {
            let genes = ind.genome.as_f64_vec();
            assert_eq!(genes.len(), 2);
            for gene in genes.clone() {
                assert!(
                    (-5.0..=5.0).contains(&gene),
                    "gene {gene} out of bounds at index {index}"
                );
            }
            if index > 0 {
                assert!(
                    !seen.contains(&genes),
                    "duplicate survived repair at {index}"
                );
                seen.push(genes);
            }
        }
        // The elite is untouched.
        assert_eq!(individuals[0].genome.as_f64_vec(), vec![0.0, 0.0]);
    }

    #[test]
    fn tolerance_mode_collides_near_values() {
        let mut individuals = vec![
            individual(vec![1.0, 1.0]),
            individual(vec![1.0 + 1e-9, 1.0]), // inside the 1e-6 grid cell
        ];
        repair(&mut individuals, 1, DuplicateRepair::Tolerance(1e-6), 42);
        assert_ne!(individuals[1].genome.as_f64_vec(), vec![1.0 + 1e-9, 1.0]);
    }

    #[test]
    fn off_mode_is_a_noop() {
        let mut individuals = vec![
            individual(vec![1.0, 1.0]),
            individual(vec![1.0, 1.0]), // duplicate, but repair is off
        ];
        let snapshot: Vec<_> = individuals
            .iter()
            .map(|ind| ind.genome.as_f64_vec())
            .collect();
        repair(&mut individuals, 0, DuplicateRepair::Off, 42);
        let after: Vec<_> = individuals
            .iter()
            .map(|ind| ind.genome.as_f64_vec())
            .collect();
        assert_eq!(snapshot, after);
    }

    /// Counts fitness evaluations.
    #[derive(Clone)]
    struct CountingSphere {
        evaluations: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl fitness::FitnessFunction<RealGenome> for CountingSphere {
        fn evaluate(&self, genome: &RealGenome) -> f64 {
            self.evaluations
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            genome.as_f64_vec().iter().map(|g| g * g).sum::<f64>()
        }
    }

    #[test]
    fn repair_costs_zero_extra_evaluations() {
        // All-zero initial population with high elitism: every offspring is a
        // duplicate of the elites, so the repair fires every generation.
        let evaluations = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let config = GaConfig::builder()
            .population_size(10)
            .genome_length(2)
            .generations(5)
            .elitism(9)
            .mutation_rate(0.0)
            .seed(11)
            .duplicate_repair(DuplicateRepair::Exact)
            .build()
            .unwrap();
        let mut ga: GeneticAlgorithm<RealGenome, _> = GeneticAlgorithm::new(
            config,
            CountingSphere {
                evaluations: evaluations.clone(),
            },
        )
        .unwrap();
        let zeros = vec![RealGenome::new(vec![0.0, 0.0]); 10];
        ga = ga.with_initial_population(zeros).unwrap();
        ga.run();

        // Initial 10 + one offspring per generation x 5 generations.
        assert_eq!(
            evaluations.load(std::sync::atomic::Ordering::SeqCst),
            15,
            "duplicate repair must not cost extra fitness evaluations"
        );
    }

    #[test]
    fn off_is_the_default_and_matches_explicit_off() {
        let build = || {
            GaConfig::builder()
                .population_size(10)
                .genome_length(2)
                .generations(5)
                .seed(3)
                .build()
                .unwrap()
        };
        let default_run = {
            let mut ga: GeneticAlgorithm<RealGenome, fitness::benchmarks::Sphere> =
                GeneticAlgorithm::new(build(), fitness::benchmarks::Sphere).unwrap();
            ga.run()
        };
        let explicit_off = {
            let config = GaConfig::builder()
                .population_size(10)
                .genome_length(2)
                .generations(5)
                .seed(3)
                .duplicate_repair(DuplicateRepair::Off)
                .build()
                .unwrap();
            let mut ga: GeneticAlgorithm<RealGenome, fitness::benchmarks::Sphere> =
                GeneticAlgorithm::new(config, fitness::benchmarks::Sphere).unwrap();
            ga.run()
        };
        assert_eq!(default_run.fitness_history, explicit_off.fitness_history);
        assert_eq!(
            default_run.best_individual.genome.as_f64_vec(),
            explicit_off.best_individual.genome.as_f64_vec()
        );
    }

    #[test]
    fn invalid_tolerance_is_rejected() {
        for bad in [0.0, -1e-6, f64::NAN] {
            let config = GaConfig::builder()
                .genome_length(2)
                .duplicate_repair(DuplicateRepair::Tolerance(bad))
                .build()
                .unwrap();
            assert!(config.validate().is_err(), "{bad} must be rejected");
        }
    }
}

#[cfg(test)]
mod local_search_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Wraps a fitness function and counts every evaluation that flows
    /// through it (only `evaluate` is overridden: the default
    /// `evaluate_batch` delegates to `self.evaluate`, so counting there
    /// would double-charge batch calls).
    #[derive(Clone)]
    struct Counting<F> {
        inner: F,
        evals: Arc<AtomicUsize>,
    }

    impl<F> Counting<F> {
        fn new(inner: F) -> (Self, Arc<AtomicUsize>) {
            let evals = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    inner,
                    evals: evals.clone(),
                },
                evals,
            )
        }
    }

    impl<G: Genome, F: FitnessFunction<G>> FitnessFunction<G> for Counting<F> {
        fn evaluate(&self, genome: &G) -> f64 {
            self.evals.fetch_add(1, Ordering::SeqCst);
            self.inner.evaluate(genome)
        }
    }

    fn ravine_config() -> GaConfig {
        GaConfig::builder()
            .population_size(4)
            .genome_length(2)
            .generations(1)
            .lower_bounds(vec![-2.048, -2.048])
            .upper_bounds(vec![2.048, 2.048])
            .seed(5)
            .build()
            .unwrap()
    }

    #[test]
    fn pattern_search_improves_ravine_fixture() {
        // Start in Rosenbrock's valley but off the optimum; coordinate-wise
        // pattern search must walk the curved floor toward (1, 1).
        let mut ga: GeneticAlgorithm<RealGenome, fitness::benchmarks::Rosenbrock> =
            GeneticAlgorithm::new(ravine_config(), fitness::benchmarks::Rosenbrock).unwrap();
        let starts = vec![
            RealGenome::new(vec![1.2, 1.2]),
            RealGenome::new(vec![1.3, 1.2]),
            RealGenome::new(vec![1.2, 1.3]),
            RealGenome::new(vec![-1.2, 1.2]),
        ];
        ga = ga.with_initial_population(starts).unwrap();
        ga.score_population();
        let before = ga.population.best().unwrap().fitness.unwrap();
        let before_genes = ga.population.best().unwrap().genome.as_f64_vec();

        ga.local_search(200);

        let after = ga.population.best().unwrap().fitness.unwrap();
        let after_genes = ga.population.best().unwrap().genome.as_f64_vec();
        assert!(
            after > before + 1.0,
            "pattern search must clearly improve the ravine fixture: {before} -> {after}"
        );
        // And it should land essentially on the optimum at (1, 1): a
        // Rosenbrock value of 0.05 is far down the valley from {before_genes:?}.
        let distance: f64 = after_genes.iter().map(|g| (g - 1.0).powi(2)).sum();
        assert!(
            distance < before_genes.iter().map(|g| (g - 1.0).powi(2)).sum::<f64>(),
            "pattern search must move toward the optimum: {before_genes:?} -> {after_genes:?}"
        );
        assert!(
            after >= -0.05,
            "expected the polished genome near the optimum, got {after_genes:?} (fitness {after})"
        );
    }

    #[test]
    fn step_halving_terminates_on_flat_fitness() {
        // A flat landscape accepts no move, so the only exit is step
        // halving collapsing below resolution — well before the budget.
        #[derive(Clone)]
        struct Flat;
        impl FitnessFunction<RealGenome> for Flat {
            fn evaluate(&self, _genome: &RealGenome) -> f64 {
                0.5
            }
        }
        let (fitness, evals) = Counting::new(Flat);
        let config = GaConfig::builder()
            .population_size(4)
            .genome_length(3)
            .generations(1)
            .lower_bounds(vec![-5.0, -5.0, -5.0])
            .upper_bounds(vec![5.0, 5.0, 5.0])
            .seed(7)
            .build()
            .unwrap();
        let mut ga: GeneticAlgorithm<RealGenome, _> =
            GeneticAlgorithm::new(config, fitness).unwrap();
        let starts: Vec<_> = (0..4)
            .map(|i| RealGenome::new(vec![0.1 * f64::from(i); 3]))
            .collect();
        ga = ga.with_initial_population(starts).unwrap();
        ga.score_population();

        ga.local_search(1_000_000);

        let spent = evals.load(Ordering::SeqCst);
        assert!(
            spent < 10_000,
            "step halving must terminate long before the 1_000_000-eval budget, spent {spent}"
        );
    }

    #[test]
    fn polish_evals_are_charged_against_the_budget() {
        let run = |polish_iters: usize| {
            let mut builder = GaConfig::builder();
            builder
                .population_size(10)
                .genome_length(2)
                .generations(5)
                .seed(13)
                .lower_bounds(vec![-2.048, -2.048])
                .upper_bounds(vec![2.048, 2.048]);
            if polish_iters > 0 {
                builder.local_search_iters(polish_iters);
            }
            let config = builder.build().unwrap();
            let (fitness, evals) = Counting::new(fitness::benchmarks::Rosenbrock);
            let mut ga: GeneticAlgorithm<RealGenome, _> =
                GeneticAlgorithm::new(config, fitness).unwrap();
            ga.run();
            evals.load(Ordering::SeqCst)
        };
        let baseline = run(0);
        let polished = run(50);

        assert!(
            polished > baseline,
            "polish must charge its evaluations through the fitness function: {baseline} -> {polished}"
        );
        assert!(
            polished - baseline <= 50 * 5,
            "polish evals must be capped by local_search_iters per generation: +{}",
            polished - baseline
        );
    }

    #[test]
    fn zero_iters_is_byte_identical_to_none() {
        let run = |explicit_zero: bool| {
            let mut builder = GaConfig::builder();
            builder
                .population_size(10)
                .genome_length(2)
                .generations(5)
                .seed(3);
            if explicit_zero {
                builder.local_search_iters(0);
            }
            let mut ga: GeneticAlgorithm<RealGenome, fitness::benchmarks::Sphere> =
                GeneticAlgorithm::new(builder.build().unwrap(), fitness::benchmarks::Sphere)
                    .unwrap();
            ga.run()
        };
        let none = run(false);
        let zero = run(true);
        assert_eq!(none.fitness_history, zero.fitness_history);
        assert_eq!(
            none.best_individual.genome.as_f64_vec(),
            zero.best_individual.genome.as_f64_vec()
        );
    }
}

/// Prelude module for convenient imports.
pub mod prelude {
    pub use crate::{
        fitness::{benchmarks::*, FitnessFunction},
        genome::{BinaryGenome, Genome, PermutationGenome, RealGenome},
        island::{IslandConfig, IslandModel, MigrationTopology},
        operators::{
            crossover::{Crossover, CrossoverOperator},
            mutation::{Mutation, MutationOperator},
            selection::{Selection, SelectionOperator},
        },
        population::{Individual, Population, PopulationConfig},
        DuplicateRepair, Error, GaConfig, GaConfigBuilder, GaResult, GeneticAlgorithm, Result,
    };
}

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Python module initialization.
#[cfg(feature = "python")]
#[pymodule(gil_used = false)]
fn _parga(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register_module(m)?;
    Ok(())
}
