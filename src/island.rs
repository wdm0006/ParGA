//! Island model for parallel genetic algorithms.
//!
//! The island model maintains multiple independent populations (islands) that
//! evolve in parallel with occasional migration of individuals between islands.
//! This approach provides:
//!
//! - Better exploration of the search space
//! - Reduced genetic drift
//! - Natural parallelization
//! - Improved diversity maintenance

use crate::fitness::FitnessFunction;
use crate::genome::Genome;
use crate::operators::mutation::resolve_spread_mutation;
use crate::operators::{
    crossover::{differential_children, RealCrossover},
    Crossover, CrossoverOperator, Mutation, MutationOperator, Selection, SelectionOperator,
};
use crate::population::{Individual, Population};
use crate::rng;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use serde::{Deserialize, Serialize};

/// Configuration for the island model.
#[derive(Debug, Clone, derive_builder::Builder)]
pub struct IslandConfig {
    /// Number of islands.
    #[builder(default = "4")]
    pub num_islands: usize,

    /// Population size per island.
    #[builder(default = "100")]
    pub island_population: usize,

    /// Generations between migrations.
    #[builder(default = "10")]
    pub migration_interval: usize,

    /// Number of individuals to migrate.
    #[builder(default = "5")]
    pub migration_count: usize,

    /// Migration topology.
    #[builder(default = "MigrationTopology::Ring")]
    pub topology: MigrationTopology,

    /// Total generations to evolve.
    #[builder(default = "100")]
    pub generations: usize,

    /// Genome length.
    pub genome_length: usize,

    /// Mutation rate.
    #[builder(default = "0.01")]
    pub mutation_rate: f64,

    /// Crossover rate.
    #[builder(default = "0.8")]
    pub crossover_rate: f64,

    /// Number of elite individuals per island.
    #[builder(default = "2")]
    pub elitism: usize,

    /// Tournament size for selection.
    #[builder(default = "3")]
    pub tournament_size: usize,

    /// Lower bounds for genes.
    #[builder(default = "None", setter(strip_option))]
    pub lower_bounds: Option<Vec<f64>>,

    /// Upper bounds for genes.
    #[builder(default = "None", setter(strip_option))]
    pub upper_bounds: Option<Vec<f64>>,

    /// Random seed for reproducibility.
    #[builder(default = "None", setter(strip_option))]
    pub seed: Option<u64>,

    /// Stop early if the best fitness across all islands hasn't improved for
    /// this many generations. None means no early stopping (run all generations).
    #[builder(default = "None", setter(strip_option))]
    pub early_stopping: Option<usize>,

    /// Final mutation rate for linear decay. If set, the mutation rate linearly
    /// interpolates from `mutation_rate` to `mutation_rate_end` over the generations.
    #[builder(default = "None", setter(strip_option))]
    pub mutation_rate_end: Option<f64>,
}

impl IslandConfig {
    /// Creates a new builder.
    pub fn builder() -> IslandConfigBuilder {
        IslandConfigBuilder::default()
    }

    /// Returns bounds with defaults.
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
    pub fn validate(&self) -> crate::Result<()> {
        if self.num_islands < 2 {
            return Err(crate::Error::Config(
                "num_islands must be at least 2 for migration".into(),
            ));
        }
        crate::validation::validate_common(
            self.island_population,
            self.genome_length,
            self.elitism,
            self.tournament_size,
            self.mutation_rate,
            self.crossover_rate,
            self.lower_bounds.as_deref(),
            self.upper_bounds.as_deref(),
        )?;
        if self.migration_interval == 0 {
            return Err(crate::Error::Config(
                "migration_interval must be greater than zero".into(),
            ));
        }
        if self.migration_count == 0 || self.migration_count > self.island_population {
            return Err(crate::Error::Config(
                "migration_count must be between 1 and island_population".into(),
            ));
        }
        if self.early_stopping == Some(0) {
            return Err(crate::Error::Config(
                "early_stopping must be greater than zero".into(),
            ));
        }
        if let Some(rate) = self.mutation_rate_end {
            crate::validation::validate_rate("mutation_rate_end", rate)?;
        }
        Ok(())
    }
}

/// Migration topology between islands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MigrationTopology {
    /// Ring topology: island i sends to island (i+1) % n.
    Ring,

    /// Fully connected: every island can send to every other.
    FullyConnected,

    /// Random: randomly select destination islands.
    Random,

    /// Star: central island exchanges with all others.
    Star,

    /// Ladder: bidirectional between adjacent islands.
    Ladder,
}

impl MigrationTopology {
    /// Returns the destination islands for migration from a given island.
    pub fn destinations(&self, from: usize, num_islands: usize) -> Vec<usize> {
        match self {
            Self::Ring => vec![(from + 1) % num_islands],

            Self::FullyConnected => (0..num_islands).filter(|&i| i != from).collect(),

            Self::Random => {
                // Handled during migration
                vec![]
            }

            Self::Star => {
                if from == 0 {
                    (1..num_islands).collect()
                } else {
                    vec![0]
                }
            }

            Self::Ladder => {
                let mut dests = Vec::new();
                if from > 0 {
                    dests.push(from - 1);
                }
                if from < num_islands - 1 {
                    dests.push(from + 1);
                }
                dests
            }
        }
    }
}

/// Result of island model evolution.
#[derive(Debug, Clone)]
pub struct IslandResult<G: Genome> {
    /// Best individual found across all islands.
    pub best_individual: Individual<G>,

    /// Best fitness value.
    pub best_fitness: f64,

    /// Number of generations evolved.
    pub generations: usize,

    /// Best fitness per island at the end.
    pub island_best_fitness: Vec<f64>,

    /// Global best fitness history.
    pub fitness_history: Vec<f64>,

    /// Whether any island converged.
    pub converged: bool,
}

/// Island model genetic algorithm.
pub struct IslandModel<G, F>
where
    G: Genome,
    F: FitnessFunction<G>,
{
    config: IslandConfig,
    islands: Vec<Population<G>>,
    fitness_fn: F,
    selection: SelectionOperator,
    crossover: CrossoverOperator<G>,
    mutation: MutationOperator<G>,
    generation: usize,
    fitness_history: Vec<f64>,
    /// One RNG per island, so rayon scheduling cannot change which stream an
    /// island consumes.
    island_rngs: Vec<StdRng>,
    migration_rng: StdRng,
}

impl<G, F> IslandModel<G, F>
where
    G: Genome + Clone + Send + Sync + Default,
    F: FitnessFunction<G> + Clone + Send + Sync,
    SelectionOperator: Selection<G>,
    CrossoverOperator<G>: Crossover<G>,
    MutationOperator<G>: Mutation<G>,
{
    /// Creates a new island model.
    ///
    /// # Errors
    /// Returns a configuration error when `config` cannot be executed safely.
    pub fn new(config: IslandConfig, fitness_fn: F) -> crate::Result<Self> {
        config.validate()?;
        let mut rng = rng::create_rng(config.seed);
        let (lower, upper) = config.bounds();

        let islands: Vec<Population<G>> = (0..config.num_islands)
            .map(|_| Population::random(&mut rng, config.island_population, &lower, &upper))
            .collect();

        let island_rngs: Vec<StdRng> = (0..config.num_islands)
            .map(|_| StdRng::seed_from_u64(rng.gen()))
            .collect();
        let migration_rng = StdRng::seed_from_u64(rng.gen());

        Ok(Self {
            selection: SelectionOperator::Tournament(config.tournament_size),
            crossover: CrossoverOperator::default(),
            mutation: MutationOperator::default(),
            config,
            islands,
            fitness_fn,
            generation: 0,
            fitness_history: Vec::new(),
            island_rngs,
            migration_rng,
        })
    }

    /// Seeds the islands with known candidates (warm start).
    ///
    /// Genomes are distributed round-robin across islands (genome `i` goes to
    /// island `i % num_islands`), replacing the first random individuals of
    /// each island. The rest stay random. Genes are clamped to the bounds.
    ///
    /// # Errors
    /// Returns a configuration error when more genomes than the total
    /// population are supplied or a genome's length differs from
    /// `genome_length`.
    pub fn with_initial_population(mut self, genomes: Vec<G>) -> crate::Result<Self> {
        if genomes.len() > self.config.num_islands * self.config.island_population {
            return Err(crate::Error::Config(
                "initial population must not exceed total population".into(),
            ));
        }
        let (lower, upper) = self.config.bounds();
        let n = self.config.num_islands;
        for (i, mut genome) in genomes.into_iter().enumerate() {
            if genome.len() != self.config.genome_length {
                return Err(crate::Error::Config(
                    "initial genome length must match genome_length".into(),
                ));
            }
            genome.clamp_to_bounds(&lower, &upper);
            self.islands[i % n].individuals_mut()[i / n] = Individual::new(genome);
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

    /// Runs the island model evolution.
    pub fn run(&mut self) -> IslandResult<G> {
        self.run_with_callback(|_, _| false)
    }

    /// Runs like [`run`](Self::run), invoking `callback` after each completed
    /// generation (migration included) with the 1-based generation count and
    /// the global best individual. Returning `true` stops the run after that
    /// generation.
    pub fn run_with_callback<C>(&mut self, mut callback: C) -> IslandResult<G>
    where
        C: FnMut(usize, &Individual<G>) -> bool,
    {
        // Initial evaluation
        self.evaluate_all_islands();
        self.record_best_fitness();

        let total_gens = self.config.generations;
        let mutation_rate_start = self.config.mutation_rate;
        let mutation_rate_end = self.config.mutation_rate_end;
        let early_stopping = self.config.early_stopping;
        let mut stagnation_count: usize = 0;
        let mut best_so_far = f64::NEG_INFINITY;

        for gen in 0..total_gens {
            // Adaptive mutation rate: linear interpolation. The config is shared
            // by reference across the island fan-out, so the rate is passed down
            // explicitly instead of being written back into it.
            let mutation_rate = match mutation_rate_end {
                Some(end_rate) => {
                    let t = gen as f64 / total_gens.max(1) as f64;
                    mutation_rate_start + t * (end_rate - mutation_rate_start)
                }
                None => mutation_rate_start,
            };

            // Evolve each island
            self.evolve_islands(mutation_rate);

            // Evaluate fitness
            self.evaluate_all_islands();

            // Record best
            self.record_best_fitness();

            // Migrate if interval reached
            if (gen + 1) % self.config.migration_interval == 0 {
                self.migrate();
            }

            // The generation is fully recorded, so count it before any break.
            self.generation += 1;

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

            if let Some(best) = self.best() {
                if callback(gen + 1, best) {
                    break;
                }
            }

            if let Some(patience) = early_stopping {
                if stagnation_count >= patience {
                    break;
                }
            }
        }

        self.result()
    }

    /// Runs a single generation on all islands.
    pub fn step(&mut self) {
        // A single step has no run length to interpolate over, so it always
        // evolves at the configured starting rate.
        self.evolve_islands(self.config.mutation_rate);
        self.evaluate_all_islands();
        self.record_best_fitness();

        if (self.generation + 1) % self.config.migration_interval == 0 {
            self.migrate();
        }

        self.generation += 1;
    }

    /// Evolves all islands for one generation.
    fn evolve_islands(&mut self, mutation_rate: f64) {
        let (lower, upper) = self.config.bounds();
        let config = &self.config;
        let selection = &self.selection;
        let crossover = &self.crossover;
        let mutation = self
            .mutation
            .for_generation(self.generation, self.config.generations);

        #[cfg(feature = "parallel")]
        {
            self.islands
                .par_iter_mut()
                .zip(self.island_rngs.par_iter_mut())
                .for_each(|(island, island_rng)| {
                    evolve_population(
                        island,
                        config,
                        selection,
                        crossover,
                        &mutation,
                        mutation_rate,
                        &lower,
                        &upper,
                        island_rng,
                    );
                });
        }

        #[cfg(not(feature = "parallel"))]
        {
            for (island, island_rng) in self.islands.iter_mut().zip(self.island_rngs.iter_mut()) {
                evolve_population(
                    island,
                    config,
                    selection,
                    crossover,
                    &mutation,
                    mutation_rate,
                    &lower,
                    &upper,
                    island_rng,
                );
            }
        }
    }

    /// Evaluates fitness for all islands using batch evaluation.
    fn evaluate_all_islands(&mut self) {
        let fitness_fn = &self.fitness_fn;

        // Helper closure to batch-evaluate one island
        let evaluate_island = |island: &mut Population<G>| {
            let unevaluated: Vec<usize> = island
                .individuals()
                .iter()
                .enumerate()
                .filter(|(_, ind)| ind.fitness.is_none())
                .map(|(i, _)| i)
                .collect();

            if !unevaluated.is_empty() {
                let genomes: Vec<&G> = unevaluated
                    .iter()
                    .map(|&i| &island.individuals()[i].genome)
                    .collect();

                let results = fitness_fn.evaluate_batch(&genomes);

                for (idx, fitness) in unevaluated.into_iter().zip(results) {
                    island.individuals_mut()[idx].fitness = Some(fitness);
                }
            }

            island.sort_by_fitness();
        };

        #[cfg(feature = "parallel")]
        {
            self.islands.par_iter_mut().for_each(evaluate_island);
        }

        #[cfg(not(feature = "parallel"))]
        {
            for island in &mut self.islands {
                evaluate_island(island);
            }
        }
    }

    /// Records the best fitness across all islands.
    fn record_best_fitness(&mut self) {
        let best = self
            .islands
            .iter()
            .filter_map(|island| island.best())
            .max_by(|a, b| {
                a.fitness
                    .partial_cmp(&b.fitness)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

        if let Some(best) = best {
            self.fitness_history
                .push(best.fitness.unwrap_or(f64::NEG_INFINITY));
        }
    }

    /// Performs migration between islands.
    #[allow(clippy::needless_range_loop)]
    fn migrate(&mut self) {
        let num_islands = self.config.num_islands;
        let migration_count = self.config.migration_count;
        let topology = self.config.topology;

        match topology {
            MigrationTopology::Ring => {
                // Ring migration: island i sends to island (i+1) % n
                let mut migrants: Vec<Vec<Individual<G>>> = Vec::with_capacity(num_islands);

                // Collect migrants from each island (best individuals)
                for island in &self.islands {
                    let best: Vec<_> = island
                        .best_n(migration_count)
                        .into_iter()
                        .cloned()
                        .collect();
                    migrants.push(best);
                }

                // Send migrants to next island
                for (i, island_migrants) in migrants.into_iter().enumerate() {
                    let dest = (i + 1) % num_islands;
                    for migrant in island_migrants {
                        self.islands[dest].push(migrant);
                    }
                    // Trim destination island to maintain size
                    self.islands[dest].truncate(self.config.island_population);
                }
            }

            MigrationTopology::FullyConnected => {
                // Each island sends to all others
                let mut all_migrants: Vec<Vec<Individual<G>>> = Vec::with_capacity(num_islands);

                for island in &self.islands {
                    all_migrants.push(
                        island
                            .best_n(migration_count)
                            .into_iter()
                            .cloned()
                            .collect(),
                    );
                }

                for from in 0..num_islands {
                    for to in 0..num_islands {
                        if from != to {
                            // Send one migrant to each destination
                            if let Some(migrant) =
                                all_migrants[from].get(to % all_migrants[from].len())
                            {
                                self.islands[to].push(migrant.clone());
                            }
                        }
                    }
                }

                for island in &mut self.islands {
                    island.truncate(self.config.island_population);
                }
            }

            MigrationTopology::Random => {
                let rng = &mut self.migration_rng;
                let mut migrants: Vec<Vec<Individual<G>>> = Vec::with_capacity(num_islands);

                for island in &self.islands {
                    migrants.push(
                        island
                            .best_n(migration_count)
                            .into_iter()
                            .cloned()
                            .collect(),
                    );
                }

                for (from, island_migrants) in migrants.into_iter().enumerate() {
                    for migrant in island_migrants {
                        let mut dest = rng.gen_range(0..num_islands);
                        while dest == from {
                            dest = rng.gen_range(0..num_islands);
                        }
                        self.islands[dest].push(migrant);
                    }
                }

                for island in &mut self.islands {
                    island.truncate(self.config.island_population);
                }
            }

            MigrationTopology::Star => {
                // Island 0 is the hub
                let hub_migrants: Vec<Individual<G>> = self.islands[0]
                    .best_n(migration_count)
                    .into_iter()
                    .cloned()
                    .collect();

                // Collect from satellites
                let mut satellite_migrants: Vec<Vec<Individual<G>>> = Vec::new();
                for i in 1..num_islands {
                    satellite_migrants.push(
                        self.islands[i]
                            .best_n(migration_count)
                            .into_iter()
                            .cloned()
                            .collect(),
                    );
                }

                // Hub sends to satellites
                for i in 1..num_islands {
                    if let Some(migrant) = hub_migrants.get((i - 1) % hub_migrants.len()).cloned() {
                        self.islands[i].push(migrant);
                    }
                    self.islands[i].truncate(self.config.island_population);
                }

                // Satellites send to hub
                for migrants in satellite_migrants {
                    for migrant in migrants {
                        self.islands[0].push(migrant);
                    }
                }
                self.islands[0].truncate(self.config.island_population);
            }

            MigrationTopology::Ladder => {
                let mut migrants: Vec<Vec<Individual<G>>> = Vec::with_capacity(num_islands);

                for island in &self.islands {
                    migrants.push(
                        island
                            .best_n(migration_count)
                            .into_iter()
                            .cloned()
                            .collect(),
                    );
                }

                for i in 0..num_islands {
                    // Send to previous
                    if i > 0 {
                        if let Some(migrant) = migrants[i].first() {
                            self.islands[i - 1].push(migrant.clone());
                        }
                    }
                    // Send to next
                    if i < num_islands - 1 {
                        if let Some(migrant) = migrants[i].last() {
                            self.islands[i + 1].push(migrant.clone());
                        }
                    }
                }

                for island in &mut self.islands {
                    island.truncate(self.config.island_population);
                }
            }
        }
    }

    /// Returns the global best individual.
    pub fn best(&self) -> Option<&Individual<G>> {
        self.islands
            .iter()
            .filter_map(|island| island.best())
            .max_by(|a, b| {
                a.fitness
                    .partial_cmp(&b.fitness)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }

    /// Returns the current generation.
    pub fn generation(&self) -> usize {
        self.generation
    }

    /// Returns references to all islands.
    pub fn islands(&self) -> &[Population<G>] {
        &self.islands
    }

    /// Builds the final result.
    fn result(&self) -> IslandResult<G> {
        let best = self
            .best()
            .cloned()
            .unwrap_or_else(|| Individual::new(G::default()));

        let best_fitness = best.fitness.unwrap_or(f64::NEG_INFINITY);

        let island_best_fitness: Vec<f64> = self
            .islands
            .iter()
            .map(|island| {
                island
                    .best()
                    .and_then(|i| i.fitness)
                    .unwrap_or(f64::NEG_INFINITY)
            })
            .collect();

        // Check convergence
        let converged = if self.fitness_history.len() >= 10 {
            let recent: Vec<_> = self
                .fitness_history
                .iter()
                .rev()
                .take(10)
                .copied()
                .collect();
            let mean = recent.iter().sum::<f64>() / recent.len() as f64;
            let variance =
                recent.iter().map(|f| (f - mean).powi(2)).sum::<f64>() / recent.len() as f64;
            variance < 1e-10
        } else {
            false
        };

        IslandResult {
            best_individual: best,
            best_fitness,
            generations: self.generation,
            island_best_fitness,
            fitness_history: self.fitness_history.clone(),
            converged,
        }
    }
}

/// Helper function to evolve a single population.
#[allow(clippy::too_many_arguments)]
fn evolve_population<G>(
    population: &mut Population<G>,
    config: &IslandConfig,
    selection: &SelectionOperator,
    crossover: &CrossoverOperator<G>,
    mutation: &MutationOperator<G>,
    mutation_rate: f64,
    lower: &[f64],
    upper: &[f64],
    rng: &mut StdRng,
) where
    G: Genome + Clone,
    SelectionOperator: Selection<G>,
    CrossoverOperator<G>: Crossover<G>,
    MutationOperator<G>: Mutation<G>,
{
    let mutation = &resolve_spread_mutation(mutation, population, lower, upper);

    // Selection
    let parents = selection.select(
        population,
        config.island_population - config.elitism,
        &mut *rng,
    );

    // Preserve elites
    population.sort_by_fitness();
    let mut new_individuals: Vec<Individual<G>> = population
        .individuals()
        .iter()
        .take(config.elitism)
        .cloned()
        .collect();

    // DE-style difference crossover ignores the selected parents and works
    // off the whole island population (best base + fresh random donors).
    let differential_f = match crossover {
        CrossoverOperator::Real(RealCrossover::Differential { f }) => Some(*f),
        _ => None,
    };

    // Crossover and mutation
    for chunk in parents.chunks(2) {
        if chunk.len() == 2 {
            let (mut child1, mut child2) = if rng.gen::<f64>() < config.crossover_rate {
                match differential_f {
                    Some(f) => differential_children(population.individuals(), f, rng),
                    None => crossover.crossover(&chunk[0].genome, &chunk[1].genome, rng),
                }
            } else {
                (chunk[0].genome.clone(), chunk[1].genome.clone())
            };
            child1.clamp_to_bounds(lower, upper);
            child2.clamp_to_bounds(lower, upper);

            let mut ind1 = Individual::new(child1);
            let mut ind2 = Individual::new(child2);

            mutation.mutate(&mut ind1.genome, mutation_rate, lower, upper, &mut *rng);
            mutation.mutate(&mut ind2.genome, mutation_rate, lower, upper, &mut *rng);

            new_individuals.push(ind1);
            if new_individuals.len() < config.island_population {
                new_individuals.push(ind2);
            }
        } else if !chunk.is_empty() {
            let mut ind = chunk[0].clone();
            mutation.mutate(&mut ind.genome, mutation_rate, lower, upper, &mut *rng);
            new_individuals.push(ind);
        }
    }

    *population = Population::from_individuals(new_individuals);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::benchmarks::Sphere;
    use crate::genome::RealGenome;
    use std::collections::BTreeSet;

    #[test]
    fn test_island_config() {
        let config = IslandConfig::builder()
            .num_islands(4)
            .island_population(50)
            .genome_length(10)
            .build()
            .unwrap();

        assert_eq!(config.num_islands, 4);
        assert_eq!(config.island_population, 50);
    }

    #[test]
    fn test_migration_topology_ring() {
        let dests = MigrationTopology::Ring.destinations(0, 4);
        assert_eq!(dests, vec![1]);

        let dests = MigrationTopology::Ring.destinations(3, 4);
        assert_eq!(dests, vec![0]);
    }

    #[test]
    fn test_island_model_basic() {
        let config = IslandConfig::builder()
            .num_islands(2)
            .island_population(20)
            .genome_length(5)
            .generations(10)
            .migration_interval(5)
            .build()
            .unwrap();

        let fitness = Sphere;
        let mut island_model: IslandModel<RealGenome, _> =
            IslandModel::new(config, fitness).unwrap();

        let result = island_model.run();

        assert!(result.best_fitness.is_finite());
        assert_eq!(result.island_best_fitness.len(), 2);
    }

    #[test]
    fn test_ring_migration_moves_individual_during_run() {
        let config = IslandConfig::builder()
            .num_islands(2)
            .island_population(2)
            .migration_count(1)
            .migration_interval(1)
            .generations(1)
            .genome_length(1)
            .elitism(2)
            .tournament_size(2)
            .seed(42)
            .build()
            .unwrap();

        let mut model: IslandModel<RealGenome, _> = IslandModel::new(config, Sphere).unwrap();
        model.islands = vec![
            Population::from_individuals(vec![
                Individual::new(RealGenome::new(vec![0.0])),
                Individual::new(RealGenome::new(vec![1.0])),
            ]),
            Population::from_individuals(vec![
                Individual::new(RealGenome::new(vec![10.0])),
                Individual::new(RealGenome::new(vec![11.0])),
            ]),
        ];

        model.run();

        assert!(model.islands[1]
            .individuals()
            .iter()
            .any(|individual| individual.genome.genes() == [0.0]));
    }

    fn seeded_island_run(
        seed: Option<u64>,
        topology: MigrationTopology,
    ) -> IslandResult<RealGenome> {
        let mut builder = IslandConfig::builder();
        builder
            .num_islands(3)
            .island_population(20)
            .genome_length(5)
            .generations(20)
            .migration_interval(5)
            .topology(topology);
        if let Some(seed) = seed {
            builder.seed(seed);
        }
        let config = builder.build().unwrap();

        let mut island_model: IslandModel<RealGenome, _> =
            IslandModel::new(config, Sphere).unwrap();
        island_model.run()
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn test_island_reproducibility_with_seed() {
        let a = seeded_island_run(Some(12345), MigrationTopology::Ring);
        let b = seeded_island_run(Some(12345), MigrationTopology::Ring);

        assert_eq!(a.best_fitness, b.best_fitness);
        assert_eq!(
            a.best_individual.genome.genes(),
            b.best_individual.genome.genes()
        );
        assert_eq!(a.fitness_history, b.fitness_history);
        assert_eq!(a.island_best_fitness, b.island_best_fitness);
    }

    fn migration_model(topology: MigrationTopology, seed: u64) -> IslandModel<RealGenome, Sphere> {
        let config = IslandConfig::builder()
            .num_islands(4)
            .island_population(20)
            .migration_count(2)
            .genome_length(2)
            .topology(topology)
            .seed(seed)
            .build()
            .unwrap();

        let mut model: IslandModel<RealGenome, _> = IslandModel::new(config, Sphere).unwrap();
        model.islands = (0..4)
            .map(|island| {
                let individuals = (0..3)
                    .map(|i| {
                        Individual::with_fitness(
                            RealGenome::new(vec![f64::from(island), f64::from(i)]),
                            100.0 - f64::from(i),
                        )
                    })
                    .collect();
                Population::from_individuals(individuals)
            })
            .collect();
        model
    }

    fn migration_routes(
        model: &IslandModel<RealGenome, Sphere>,
    ) -> BTreeSet<(usize, usize, usize)> {
        model
            .islands
            .iter()
            .enumerate()
            .flat_map(|(destination, island)| {
                island.individuals().iter().filter_map(move |individual| {
                    let genes = individual.genome.genes();
                    let source = genes[0] as usize;
                    let marker = genes[1] as usize;
                    (source != destination).then_some((source, destination, marker))
                })
            })
            .collect()
    }

    #[test]
    fn test_migration_topologies_route_migrants() {
        let static_topologies = [
            MigrationTopology::Ring,
            MigrationTopology::FullyConnected,
            MigrationTopology::Star,
            MigrationTopology::Ladder,
        ];

        for topology in static_topologies {
            let mut model = migration_model(topology, 777);
            model.migrate();

            let observed: BTreeSet<_> = migration_routes(&model)
                .into_iter()
                .map(|(source, destination, _)| (source, destination))
                .collect();
            let expected: BTreeSet<_> = (0..model.config.num_islands)
                .flat_map(|source| {
                    topology
                        .destinations(source, model.config.num_islands)
                        .into_iter()
                        .map(move |destination| (source, destination))
                })
                .collect();

            assert_eq!(observed, expected, "topology: {topology:?}");
        }

        let mut first = migration_model(MigrationTopology::Random, 777);
        let mut second = migration_model(MigrationTopology::Random, 777);
        first.migrate();
        second.migrate();

        let routes = migration_routes(&first);
        for source in 0..first.config.num_islands {
            for marker in 0..first.config.migration_count {
                assert!(
                    routes
                        .iter()
                        .any(|&(from, destination, migrant)| from == source
                            && destination != source
                            && migrant == marker),
                    "random migrant {marker} from island {source} did not leave its source"
                );
            }
        }
        assert_eq!(routes, migration_routes(&second));
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn test_island_random_topology_reproducibility_with_seed() {
        let a = seeded_island_run(Some(777), MigrationTopology::Random);
        let b = seeded_island_run(Some(777), MigrationTopology::Random);

        assert_eq!(a.best_fitness, b.best_fitness);
        assert_eq!(a.fitness_history, b.fitness_history);
    }

    #[test]
    fn test_island_without_seed_is_random() {
        let a = seeded_island_run(None, MigrationTopology::Ring);
        let b = seeded_island_run(None, MigrationTopology::Ring);

        assert_ne!(a.fitness_history, b.fitness_history);
    }
}
