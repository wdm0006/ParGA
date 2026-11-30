//! Mutation operators for genetic algorithms.
//!
//! Mutation introduces random variation to maintain genetic diversity.

use crate::genome::{BinaryGenome, Genome, PermutationGenome, RealGenome};
use crate::population::Population;
use rand::Rng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

/// Trait for mutation operators.
pub trait Mutation<G: Genome> {
    /// Mutates the genome in place.
    fn mutate<R: Rng>(&self, genome: &mut G, rate: f64, lower: &[f64], upper: &[f64], rng: &mut R);
}

/// Available mutation methods for real-valued genomes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RealMutation {
    /// Gaussian mutation with standard deviation as fraction of range.
    Gaussian(f64),

    /// Uniform mutation within bounds.
    Uniform,

    /// Polynomial mutation with distribution index.
    Polynomial(f64),

    /// Spread-scaled Gaussian mutation.
    ///
    /// The effective sigma for a generation is `factor` times the
    /// population's mean per-gene standard deviation, so the step size
    /// shrinks as the population converges. Engine runs resolve the factor
    /// against the current population each generation (see
    /// [`resolve_spread_mutation`]) and apply a relative floor so fully
    /// converged elitist populations still take minimum steps instead of
    /// freezing entirely.
    SpreadGaussian(f64),

    /// Non-uniform mutation (decreases over time).
    ///
    /// During a GA run, `generation` is replaced by the engine's current
    /// generation. A `max_generations` value of zero uses the run's configured
    /// generation count. When used directly, zero keeps mutation unannealed.
    NonUniform {
        generation: usize,
        max_generations: usize,
    },

    /// Boundary mutation (set to bound).
    Boundary,
}

/// Available mutation methods for binary genomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryMutation {
    /// Flip bits with given probability.
    BitFlip,

    /// Flip a single random bit.
    SingleBitFlip,
}

/// Available mutation methods for permutation genomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PermutationMutation {
    /// Swap two random positions.
    Swap,

    /// Insert element at random position.
    Insert,

    /// Reverse a random segment.
    Inversion,

    /// Scramble a random segment.
    Scramble,
}

/// Generic mutation operator that handles different genome types.
#[derive(Debug, Clone, Copy)]
pub enum MutationOperator<G: Genome> {
    /// Mutation for real-valued genomes.
    Real(RealMutation),

    /// Mutation for binary genomes.
    Binary(BinaryMutation),

    /// Mutation for permutation genomes.
    Permutation(PermutationMutation),

    /// Phantom data to satisfy the type system.
    #[doc(hidden)]
    _Phantom(std::marker::PhantomData<G>),
}

impl<G: Genome> Default for MutationOperator<G> {
    fn default() -> Self {
        // Polynomial mutation is the convergence-aware default for real
        // genomes: perturbations concentrate near the gene's current value
        // and stay bounds-aware, where a fixed-sigma Gaussian keeps kicking
        // at a constant fraction of the static range. Binary/permutation
        // defaults are unchanged.
        Self::Real(RealMutation::Polynomial(20.0))
    }
}

impl<G: Genome> MutationOperator<G> {
    pub(crate) fn for_generation(&self, generation: usize, configured_generations: usize) -> Self {
        match self {
            Self::Real(RealMutation::NonUniform {
                max_generations, ..
            }) => Self::Real(RealMutation::NonUniform {
                generation,
                max_generations: if *max_generations == 0 {
                    configured_generations
                } else {
                    *max_generations
                },
            }),
            Self::Real(mutation) => Self::Real(*mutation),
            Self::Binary(mutation) => Self::Binary(*mutation),
            Self::Permutation(mutation) => Self::Permutation(*mutation),
            #[allow(clippy::used_underscore_items)]
            Self::_Phantom(_) => Self::_Phantom(std::marker::PhantomData),
        }
    }
}

impl Mutation<RealGenome> for MutationOperator<RealGenome> {
    fn mutate<R: Rng>(
        &self,
        genome: &mut RealGenome,
        rate: f64,
        lower: &[f64],
        upper: &[f64],
        rng: &mut R,
    ) {
        match self {
            Self::Real(op) => op.mutate(genome, rate, lower, upper, rng),
            _ => RealMutation::Gaussian(0.1).mutate(genome, rate, lower, upper, rng),
        }
    }
}

impl Mutation<BinaryGenome> for MutationOperator<BinaryGenome> {
    fn mutate<R: Rng>(
        &self,
        genome: &mut BinaryGenome,
        rate: f64,
        _lower: &[f64],
        _upper: &[f64],
        rng: &mut R,
    ) {
        match self {
            Self::Binary(op) => op.mutate(genome, rate, rng),
            _ => BinaryMutation::BitFlip.mutate(genome, rate, rng),
        }
    }
}

impl Mutation<PermutationGenome> for MutationOperator<PermutationGenome> {
    fn mutate<R: Rng>(
        &self,
        genome: &mut PermutationGenome,
        rate: f64,
        _lower: &[f64],
        _upper: &[f64],
        rng: &mut R,
    ) {
        match self {
            Self::Permutation(op) => op.mutate(genome, rate, rng),
            _ => PermutationMutation::Swap.mutate(genome, rate, rng),
        }
    }
}

impl Mutation<RealGenome> for RealMutation {
    fn mutate<R: Rng>(
        &self,
        genome: &mut RealGenome,
        rate: f64,
        lower: &[f64],
        upper: &[f64],
        rng: &mut R,
    ) {
        let genes = genome.genes_mut();

        match self {
            Self::Gaussian(sigma_factor) => {
                for (i, gene) in genes.iter_mut().enumerate() {
                    if rng.gen::<f64>() < rate {
                        let lo = lower.get(i).copied().unwrap_or(-10.0);
                        let hi = upper.get(i).copied().unwrap_or(10.0);
                        let range = hi - lo;
                        let sigma = range * sigma_factor;

                        let normal =
                            Normal::new(0.0, sigma).unwrap_or(Normal::new(0.0, 1.0).unwrap());
                        let delta = normal.sample(rng);
                        *gene = (*gene + delta).clamp(lo, hi);
                    }
                }
            }

            Self::Uniform => {
                for (i, gene) in genes.iter_mut().enumerate() {
                    if rng.gen::<f64>() < rate {
                        let lo = lower.get(i).copied().unwrap_or(-10.0);
                        let hi = upper.get(i).copied().unwrap_or(10.0);
                        *gene = rng.gen_range(lo..=hi);
                    }
                }
            }

            Self::Polynomial(eta) => {
                for (i, gene) in genes.iter_mut().enumerate() {
                    if rng.gen::<f64>() < rate {
                        let lo = lower.get(i).copied().unwrap_or(-10.0);
                        let hi = upper.get(i).copied().unwrap_or(10.0);
                        let range = hi - lo;
                        if range <= 0.0 {
                            continue;
                        }
                        // Clamp gene to bounds before computing delta
                        let clamped = gene.clamp(lo, hi);
                        let delta = (clamped - lo) / range;

                        let u: f64 = rng.gen();
                        let delta_q = if u < 0.5 {
                            let xy = (1.0 - delta).max(0.0);
                            let val = 2.0 * u + (1.0 - 2.0 * u) * xy.powf(eta + 1.0);
                            val.max(0.0).powf(1.0 / (eta + 1.0)) - 1.0
                        } else {
                            // Deb's upper branch uses 1 - delta2, which equals delta.
                            let xy = delta.max(0.0);
                            1.0 - (2.0 * (1.0 - u) + 2.0 * (u - 0.5) * xy.powf(eta + 1.0))
                                .max(0.0)
                                .powf(1.0 / (eta + 1.0))
                        };

                        *gene = (*gene + delta_q * range).clamp(lo, hi);
                    }
                }
            }

            Self::SpreadGaussian(factor) => {
                // Standalone use (no engine-resolved population spread):
                // behave as a fixed-sigma Gaussian with the given factor.
                // Engine runs resolve SpreadGaussian against the current
                // population before reaching this point.
                Self::Gaussian(*factor).mutate(genome, rate, lower, upper, rng);
            }

            Self::NonUniform {
                generation,
                max_generations,
            } => {
                let t = if *max_generations == 0 {
                    0.0
                } else {
                    (*generation as f64 / *max_generations as f64).clamp(0.0, 1.0)
                };
                let b = 5.0; // System parameter

                for (i, gene) in genes.iter_mut().enumerate() {
                    if rng.gen::<f64>() < rate {
                        let lo = lower.get(i).copied().unwrap_or(-10.0);
                        let hi = upper.get(i).copied().unwrap_or(10.0);

                        let tau: f64 = rng.gen();
                        let r: f64 = rng.gen();
                        let delta = 1.0 - r.powf((1.0 - t).powf(b));

                        *gene = if tau < 0.5 {
                            (*gene + (hi - *gene) * delta).clamp(lo, hi)
                        } else {
                            (*gene - (*gene - lo) * delta).clamp(lo, hi)
                        };
                    }
                }
            }

            Self::Boundary => {
                for (i, gene) in genes.iter_mut().enumerate() {
                    if rng.gen::<f64>() < rate {
                        let lo = lower.get(i).copied().unwrap_or(-10.0);
                        let hi = upper.get(i).copied().unwrap_or(10.0);
                        *gene = if rng.gen() { lo } else { hi };
                    }
                }
            }
        }
    }
}

impl BinaryMutation {
    /// Mutates a binary genome.
    pub fn mutate<R: Rng>(&self, genome: &mut BinaryGenome, rate: f64, rng: &mut R) {
        match self {
            Self::BitFlip => {
                for i in 0..genome.len() {
                    if rng.gen::<f64>() < rate {
                        genome.flip(i);
                    }
                }
            }

            Self::SingleBitFlip => {
                if rng.gen::<f64>() < rate && !genome.is_empty() {
                    let idx = rng.gen_range(0..genome.len());
                    genome.flip(idx);
                }
            }
        }
    }
}

impl PermutationMutation {
    /// Mutates a permutation genome.
    pub fn mutate<R: Rng>(&self, genome: &mut PermutationGenome, rate: f64, rng: &mut R) {
        if rng.gen::<f64>() >= rate || genome.len() < 2 {
            return;
        }

        let len = genome.len();

        match self {
            Self::Swap => {
                let i = rng.gen_range(0..len);
                let j = rng.gen_range(0..len);
                genome.swap(i, j);
            }

            Self::Insert => {
                let from = rng.gen_range(0..len);
                let to = rng.gen_range(0..len);

                if from != to {
                    let val = genome[from];
                    let order = genome.order_mut();

                    if from < to {
                        for i in from..to {
                            order[i] = order[i + 1];
                        }
                    } else {
                        for i in (to + 1..=from).rev() {
                            order[i] = order[i - 1];
                        }
                    }
                    order[to] = val;
                }
            }

            Self::Inversion => {
                let mut i = rng.gen_range(0..len);
                let mut j = rng.gen_range(0..len);
                if i > j {
                    std::mem::swap(&mut i, &mut j);
                }
                genome.reverse_segment(i, j + 1);
            }

            Self::Scramble => {
                use rand::seq::SliceRandom;

                let mut i = rng.gen_range(0..len);
                let mut j = rng.gen_range(0..len);
                if i > j {
                    std::mem::swap(&mut i, &mut j);
                }

                let order = genome.order_mut();
                order[i..=j].shuffle(rng);
            }
        }
    }
}

/// Relative floor on the effective spread-scaled sigma, as a fraction of the
/// bounds range. Elitist populations can converge to a single point where the
/// spread is exactly zero; the floor keeps taking minimum steps instead of
/// freezing mutation entirely.
pub(crate) const SPREAD_FLOOR: f64 = 1e-6;

/// Mean per-gene standard deviation of a population's genomes.
pub(crate) fn population_spread<G: Genome>(population: &Population<G>) -> f64 {
    let individuals = population.individuals();
    let n = individuals.len();
    if n < 2 {
        return 0.0;
    }
    let genes = individuals.first().map_or(0, |ind| ind.genome.len());
    if genes == 0 {
        return 0.0;
    }
    let mut sum = vec![0.0; genes];
    let mut sum_sq = vec![0.0; genes];
    for ind in individuals {
        for (i, value) in ind.genome.as_f64_vec().into_iter().enumerate() {
            sum[i] += value;
            sum_sq[i] += value * value;
        }
    }
    let total: f64 = (0..genes)
        .map(|i| {
            let mean = sum[i] / n as f64;
            (sum_sq[i] / n as f64 - mean * mean).max(0.0).sqrt()
        })
        .sum();
    total / genes as f64
}

/// Replaces a [`RealMutation::SpreadGaussian`] with the
/// [`RealMutation::Gaussian`] operator whose sigma factor encodes the current
/// population spread for this generation; any other operator passes through
/// unchanged.
///
/// The effective sigma is `factor` x mean per-gene std, floored at
/// [`SPREAD_FLOOR`] of the mean bounds range. Per-gene sigmas are collapsed to
/// one factor via the mean range, which is exact when all genes share the same
/// bounds range (the common symmetric-bounds case).
pub(crate) fn resolve_spread_mutation<G: Genome>(
    mutation: &MutationOperator<G>,
    population: &Population<G>,
    lower: &[f64],
    upper: &[f64],
) -> MutationOperator<G> {
    let factor = match mutation {
        MutationOperator::Real(RealMutation::SpreadGaussian(factor)) => *factor,
        _ => return mutation.clone(),
    };
    let genes = population
        .individuals()
        .first()
        .map_or(0, |ind| ind.genome.len());
    if genes == 0 {
        return mutation.clone();
    }
    let mean_range = if lower.is_empty() && upper.is_empty() {
        // Matches Gaussian's implicit +/-10 default bounds.
        20.0
    } else {
        (0..genes)
            .map(|i| upper.get(i).copied().unwrap_or(10.0) - lower.get(i).copied().unwrap_or(-10.0))
            .sum::<f64>()
            / genes as f64
    };
    if mean_range <= 0.0 {
        return mutation.clone();
    }
    let sigma = (factor * population_spread(population)).max(SPREAD_FLOOR * mean_range);
    MutationOperator::Real(RealMutation::Gaussian(sigma / mean_range))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::fitness_fn;
    use crate::operators::crossover::{CrossoverOperator, RealCrossover};
    use crate::operators::selection::SelectionOperator;
    use crate::population::{Individual, Population};
    use crate::{GaConfig, GeneticAlgorithm};
    use std::sync::{Arc, Mutex};

    #[test]
    fn test_gaussian_mutation() {
        let mut genome = RealGenome::new(vec![0.0, 0.0, 0.0]);
        let lower = vec![-10.0, -10.0, -10.0];
        let upper = vec![10.0, 10.0, 10.0];
        let mut rng = crate::rng::create_rng(Some(42));

        RealMutation::Gaussian(0.1).mutate(&mut genome, 1.0, &lower, &upper, &mut rng);

        // At least some genes should have changed
        let changed = genome.genes().iter().any(|&g| g != 0.0);
        assert!(changed);

        // All genes should be within bounds
        for (i, &g) in genome.genes().iter().enumerate() {
            assert!(g >= lower[i] && g <= upper[i]);
        }
    }

    #[test]
    fn test_polynomial_mutation_symmetric_at_center() {
        let (lo, hi) = (-1.0, 1.0);
        let genes_per_round = 1000;
        let rounds = 4;
        let lower = vec![lo; genes_per_round];
        let upper = vec![hi; genes_per_round];
        let mut rng = crate::rng::create_rng(Some(11));

        let mut sum = 0.0;
        let mut up = 0usize;
        let mut down = 0usize;
        for _ in 0..rounds {
            let mut genome = RealGenome::new(vec![0.0; genes_per_round]);
            RealMutation::Polynomial(20.0).mutate(&mut genome, 1.0, &lower, &upper, &mut rng);
            for &g in genome.genes() {
                assert!((lo..=hi).contains(&g));
                sum += g;
                if g > 0.0 {
                    up += 1;
                } else if g < 0.0 {
                    down += 1;
                }
            }
        }

        let samples = rounds * genes_per_round;
        let mean = sum / samples as f64;
        assert!(
            mean.abs() < 0.02,
            "mutation at the center of the bounds is biased: mean displacement {mean}"
        );
        assert!(
            up > samples / 4 && down > samples / 4,
            "expected both directions at the center: up={up} down={down}"
        );
    }

    #[test]
    fn test_polynomial_mutation_at_lower_bound_moves_inward() {
        let (lo, hi) = (0.0, 1.0);
        let eta = 20.0;
        let genes_per_round = 500;
        let rounds = 4;
        let lower = vec![lo; genes_per_round];
        let upper = vec![hi; genes_per_round];
        let mut rng = crate::rng::create_rng(Some(7));

        let mut total = 0.0;
        let mut moved = 0usize;
        for _ in 0..rounds {
            let mut genome = RealGenome::new(vec![lo; genes_per_round]);
            RealMutation::Polynomial(eta).mutate(&mut genome, 1.0, &lower, &upper, &mut rng);
            for &g in genome.genes() {
                assert!((lo..=hi).contains(&g));
                total += g - lo;
                if g - lo > 1e-9 {
                    moved += 1;
                }
            }
        }

        // Deb's formula gives E[displacement] = range / (2 * (eta + 2)) here.
        let samples = rounds * genes_per_round;
        let mean = total / samples as f64;
        let expected = (hi - lo) / (2.0 * (eta + 2.0));
        assert!(
            mean > expected / 2.0,
            "gene on the lower bound is barely perturbed inward: mean {mean}, expected ~{expected}"
        );
        assert!(
            moved > samples / 4,
            "expected roughly half the genes to move inward, got {moved} of {samples}"
        );
    }

    #[test]
    fn test_non_uniform_mutation_anneals_during_ga_run() {
        let generations = 40;
        let genome_length = 256;
        let population_size = 64;
        let observations = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&observations);
        let fitness = fitness_fn(move |genome: &RealGenome| {
            let mean_displacement =
                genome.genes().iter().map(|gene| gene.abs()).sum::<f64>() / genome.len() as f64;
            recorded.lock().unwrap().push(mean_displacement);
            -mean_displacement
        });
        let config = GaConfig::builder()
            .population_size(population_size)
            .genome_length(genome_length)
            .generations(generations)
            .mutation_rate(1.0)
            .crossover_rate(0.0)
            .elitism(population_size - 2)
            .lower_bounds(vec![-5.0; genome_length])
            .upper_bounds(vec![5.0; genome_length])
            .seed(42)
            .build()
            .unwrap();
        let population = Population::from_individuals(
            (0..population_size)
                .map(|_| Individual::new(RealGenome::new(vec![0.0; genome_length])))
                .collect(),
        );
        let mut ga = GeneticAlgorithm::with_operators(
            config,
            fitness,
            population,
            SelectionOperator::Truncation(0.1),
            CrossoverOperator::Real(RealCrossover::Arithmetic),
            MutationOperator::Real(RealMutation::NonUniform {
                generation: 0,
                max_generations: 0,
            }),
        )
        .unwrap();

        ga.run();

        let observations = observations.lock().unwrap();
        let evolved = &observations[population_size..];
        let quarter = generations / 4 * 2;
        let early_mean = evolved[..quarter].iter().sum::<f64>() / quarter as f64;
        let late_mean = evolved[evolved.len() - quarter..].iter().sum::<f64>() / quarter as f64;
        assert!(
            late_mean < early_mean * 0.25,
            "non-uniform mutation did not materially anneal: early={early_mean}, late={late_mean}"
        );
    }

    #[test]
    fn test_non_uniform_mutation_with_zero_max_generations_stays_finite_and_bounded() {
        let lower = vec![-5.0; 2000];
        let upper = vec![5.0; 2000];
        let mut genome = RealGenome::new(vec![0.0; 2000]);
        let mut rng = crate::rng::create_rng(Some(42));

        RealMutation::NonUniform {
            generation: 0,
            max_generations: 0,
        }
        .mutate(&mut genome, 1.0, &lower, &upper, &mut rng);

        assert!(genome
            .genes()
            .iter()
            .all(|gene| gene.is_finite() && (-5.0..=5.0).contains(gene)));
    }

    #[test]
    fn test_bit_flip_mutation() {
        let mut genome = BinaryGenome::from_bools(&[false, false, false, false]);
        let mut rng = crate::rng::create_rng(Some(42));

        BinaryMutation::BitFlip.mutate(&mut genome, 1.0, &mut rng);

        // All bits should have flipped
        assert!(genome.bits().iter().all(|b| *b));
    }

    #[test]
    fn test_swap_mutation() {
        let mut genome = PermutationGenome::new(vec![0, 1, 2, 3, 4]);
        let original = genome.order().to_vec();
        let mut rng = crate::rng::create_rng(Some(42));

        PermutationMutation::Swap.mutate(&mut genome, 1.0, &mut rng);

        // Should still be a valid permutation
        let mut sorted: Vec<_> = genome.order().to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4]);

        // Order might have changed
        let _ = original; // Original stored for reference
    }

    #[test]
    fn test_inversion_mutation() {
        let mut genome = PermutationGenome::new(vec![0, 1, 2, 3, 4]);
        let mut rng = crate::rng::create_rng(Some(42));

        PermutationMutation::Inversion.mutate(&mut genome, 1.0, &mut rng);

        // Should still be a valid permutation
        let mut sorted: Vec<_> = genome.order().to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    // The eta is set from a literal in the default, so exact comparison is safe.
    #[allow(clippy::float_cmp)]
    fn test_default_real_mutation_is_polynomial() {
        let MutationOperator::Real(RealMutation::Polynomial(eta)) =
            MutationOperator::<RealGenome>::default()
        else {
            panic!("default real mutation is not polynomial")
        };
        assert_eq!(eta, 20.0);
    }

    #[test]
    fn test_polynomial_displacement_shrinks_across_converging_run() {
        // Model a converging population as genes moving toward the optimum
        // at the upper bound: the further the gene has converged, the smaller
        // the polynomial operator's mean absolute displacement. The
        // fixed-sigma Gaussian this replaces has no such property — its mean
        // displacement is constant at any converged position.
        let (lo, hi) = (0.0, 1.0);
        let stages = [0.2f64, 0.4, 0.6, 0.8, 0.99];
        let genes_per_round = 4_000;
        let rounds = 8;
        let mut means = Vec::with_capacity(stages.len());
        for &delta in &stages {
            let lower = vec![lo; genes_per_round];
            let upper = vec![hi; genes_per_round];
            let mut rng = crate::rng::create_rng(Some(29));
            let x = lo + delta * (hi - lo);
            let mut total = 0.0f64;
            for _ in 0..rounds {
                let mut genome = RealGenome::new(vec![x; genes_per_round]);
                RealMutation::Polynomial(20.0).mutate(&mut genome, 1.0, &lower, &upper, &mut rng);
                total += genome.genes().iter().map(|&g| (g - x).abs()).sum::<f64>();
            }
            means.push(total / (rounds * genes_per_round) as f64);
        }

        for w in means.windows(2) {
            assert!(
                w[1] <= w[0] + 1.5e-3,
                "polynomial displacement rose as the population converged: {means:?}"
            );
        }
        assert!(
            means[means.len() - 1] < means[0] * 0.8,
            "displacement did not materially shrink across the converging run: {means:?}"
        );
    }

    #[test]
    fn test_default_operators_match_explicit_blend_polynomial() {
        // Only unset behavior changes: a run relying on the defaults and a
        // run passing BLX-alpha(0.5) + Polynomial(20) explicitly must be
        // identical on the same seed.
        let run = |explicit: bool| -> Vec<f64> {
            let fitness = fitness_fn(|g: &RealGenome| g.genes().iter().map(|x| x * x).sum::<f64>());
            let config = GaConfig::builder()
                .population_size(30)
                .genome_length(6)
                .generations(40)
                .seed(1234)
                .build()
                .unwrap();
            let mut ga = GeneticAlgorithm::new(config, fitness).unwrap();
            if explicit {
                ga = ga
                    .with_crossover(CrossoverOperator::Real(RealCrossover::Blend(0.5)))
                    .with_mutation(MutationOperator::Real(RealMutation::Polynomial(20.0)));
            }
            ga.run().fitness_history
        };

        assert_eq!(run(false), run(true));
    }

    #[test]
    fn test_spread_gaussian_stays_within_bounds() {
        let lower = vec![-10.0; 5];
        let upper = vec![10.0; 5];
        let mut rng = crate::rng::create_rng(Some(7));

        for edge in [-10.0, 0.0, 9.999] {
            for _ in 0..500 {
                let mut genome = RealGenome::new(vec![edge; 5]);
                RealMutation::SpreadGaussian(1.0).mutate(
                    &mut genome,
                    1.0,
                    &lower,
                    &upper,
                    &mut rng,
                );
                for &gene in genome.genes() {
                    assert!(
                        (-10.0..=10.0).contains(&gene),
                        "gene {gene} escaped bounds at edge {edge}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_spread_resolution_shrinks_with_convergence() {
        let lower = vec![-10.0; 4];
        let upper = vec![10.0; 4];

        let make_population = |centers: Vec<f64>| {
            Population::from_individuals(
                centers
                    .into_iter()
                    .map(|offset| RealGenome::new(vec![offset; 4]))
                    .map(Individual::new)
                    .collect(),
            )
        };

        let spread_out = make_population((-25..=25).map(|i| f64::from(i) * 0.4).collect());
        let converged = make_population((0..51).map(|i| (f64::from(i) - 25.0) * 1e-9).collect());

        let resolved = |population: &Population<RealGenome>| {
            resolve_spread_mutation(
                &MutationOperator::Real(RealMutation::SpreadGaussian(1.0)),
                population,
                &lower,
                &upper,
            )
        };

        let MutationOperator::Real(RealMutation::Gaussian(wide)) = resolved(&spread_out) else {
            panic!("spread resolution must yield a Gaussian operator");
        };
        let MutationOperator::Real(RealMutation::Gaussian(tight)) = resolved(&converged) else {
            panic!("spread resolution must yield a Gaussian operator");
        };

        assert!(tight < wide, "converged sigma {tight} must be < {wide}");
        // The floor keeps minimum steps available even at exact convergence.
        assert!(tight >= SPREAD_FLOOR * 0.99);
    }

    #[test]
    fn test_spread_resolution_passes_other_operators_through() {
        let population = Population::from_individuals(
            (0..10)
                .map(|i| RealGenome::new(vec![f64::from(i); 3]))
                .map(Individual::new)
                .collect(),
        );
        let lower = vec![-10.0; 3];
        let upper = vec![10.0; 3];

        for op in [
            RealMutation::Gaussian(0.05),
            RealMutation::Polynomial(20.0),
            RealMutation::Uniform,
            RealMutation::Boundary,
        ] {
            let resolved =
                resolve_spread_mutation(&MutationOperator::Real(op), &population, &lower, &upper);
            match (op, resolved) {
                (
                    RealMutation::Gaussian(expected),
                    MutationOperator::Real(RealMutation::Gaussian(actual)),
                )
                | (
                    RealMutation::Polynomial(expected),
                    MutationOperator::Real(RealMutation::Polynomial(actual)),
                ) => assert_eq!(expected, actual),
                (RealMutation::Uniform, MutationOperator::Real(RealMutation::Uniform))
                | (RealMutation::Boundary, MutationOperator::Real(RealMutation::Boundary)) => {}
                (op, resolved) => panic!("{op:?} was altered by spread resolution: {resolved:?}"),
            }
        }
    }
}
