//! Crossover operators for genetic algorithms.
//!
//! Crossover combines genetic material from two parents to create offspring.

use crate::genome::{BinaryGenome, Genome, PermutationGenome, RealGenome};
use crate::population::Individual;
use bitvec::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Trait for crossover operators.
pub trait Crossover<G: Genome> {
    /// Performs crossover between two parents, returning two offspring.
    fn crossover<R: Rng>(&self, parent1: &G, parent2: &G, rng: &mut R) -> (G, G);
}

/// Available crossover methods for real-valued genomes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RealCrossover {
    /// Single-point crossover.
    SinglePoint,

    /// Two-point crossover.
    TwoPoint,

    /// Uniform crossover with given probability.
    Uniform(f64),

    /// Blend crossover (BLX-alpha) for continuous spaces.
    Blend(f64),

    /// Simulated Binary Crossover (SBX) with given distribution index.
    SimulatedBinary(f64),

    /// Arithmetic crossover (weighted average).
    Arithmetic,

    /// Differential-evolution style crossover (best/1-bin shape) with
    /// scaling factor `f`.
    ///
    /// Offspring are `child = x_best + f * (x_r0 - x_r1)` where `x_best` is
    /// the population's best individual and `r0`/`r1` are fresh random
    /// donor draws per child. This arm needs population context, so the GA
    /// step paths (`GeneticAlgorithm::step`, island `evolve_population`)
    /// special-case it and never reach the two-parent [`Crossover`] form.
    Differential { f: f64 },
}

/// Available crossover methods for binary genomes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BinaryCrossover {
    /// Single-point crossover.
    SinglePoint,

    /// Two-point crossover.
    TwoPoint,

    /// Uniform crossover with given probability.
    Uniform(f64),
}

/// Available crossover methods for permutation genomes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PermutationCrossover {
    /// Order crossover (OX1).
    Order,

    /// Partially-mapped crossover (PMX).
    PartiallyMapped,

    /// Cycle crossover (CX).
    Cycle,

    /// Edge recombination crossover.
    EdgeRecombination,
}

/// Generic crossover operator that handles different genome types.
#[derive(Debug, Clone, Copy)]
pub enum CrossoverOperator<G: Genome> {
    /// Crossover for real-valued genomes.
    Real(RealCrossover),

    /// Crossover for binary genomes.
    Binary(BinaryCrossover),

    /// Crossover for permutation genomes.
    Permutation(PermutationCrossover),

    /// Phantom data to satisfy the type system.
    #[doc(hidden)]
    _Phantom(std::marker::PhantomData<G>),
}

impl<G: Genome> Default for CrossoverOperator<G> {
    fn default() -> Self {
        // BLX-alpha is the refinement-capable default for real-valued genomes:
        // blending contracts with the population while the alpha-hull retains
        // exploration breadth, unlike segment-swap crossovers whose offspring
        // are bounded by parental alleles. The operator sweep
        // (benchmarks/results/sweep.csv, 2026-11-30) measured BLX-0.5 +
        // polynomial mutation as the most robust configuration across
        // sphere/rastrigin/rosenbrock/ackley at 10-D and 30-D; SBX eta=20
        // showed constraint-boundary stalls under spread-scaled mutation.
        // Binary/permutation defaults are unchanged.
        Self::Real(RealCrossover::Blend(0.5))
    }
}

impl Crossover<RealGenome> for CrossoverOperator<RealGenome> {
    fn crossover<R: Rng>(
        &self,
        parent1: &RealGenome,
        parent2: &RealGenome,
        rng: &mut R,
    ) -> (RealGenome, RealGenome) {
        match self {
            Self::Real(op) => op.crossover(parent1, parent2, rng),
            _ => RealCrossover::TwoPoint.crossover(parent1, parent2, rng),
        }
    }
}

impl Crossover<BinaryGenome> for CrossoverOperator<BinaryGenome> {
    fn crossover<R: Rng>(
        &self,
        parent1: &BinaryGenome,
        parent2: &BinaryGenome,
        rng: &mut R,
    ) -> (BinaryGenome, BinaryGenome) {
        match self {
            Self::Binary(op) => op.crossover(parent1, parent2, rng),
            _ => BinaryCrossover::TwoPoint.crossover(parent1, parent2, rng),
        }
    }
}

impl Crossover<PermutationGenome> for CrossoverOperator<PermutationGenome> {
    fn crossover<R: Rng>(
        &self,
        parent1: &PermutationGenome,
        parent2: &PermutationGenome,
        rng: &mut R,
    ) -> (PermutationGenome, PermutationGenome) {
        match self {
            Self::Permutation(op) => op.crossover(parent1, parent2, rng),
            _ => PermutationCrossover::Order.crossover(parent1, parent2, rng),
        }
    }
}

impl Crossover<RealGenome> for RealCrossover {
    fn crossover<R: Rng>(
        &self,
        parent1: &RealGenome,
        parent2: &RealGenome,
        rng: &mut R,
    ) -> (RealGenome, RealGenome) {
        let len = parent1.len().min(parent2.len());
        if len == 0 {
            return (RealGenome::default(), RealGenome::default());
        }

        match self {
            Self::SinglePoint => {
                let point = rng.gen_range(0..=len);
                let mut child1 = Vec::with_capacity(len);
                let mut child2 = Vec::with_capacity(len);

                for i in 0..len {
                    if i < point {
                        child1.push(parent1.genes()[i]);
                        child2.push(parent2.genes()[i]);
                    } else {
                        child1.push(parent2.genes()[i]);
                        child2.push(parent1.genes()[i]);
                    }
                }

                (RealGenome::new(child1), RealGenome::new(child2))
            }

            Self::TwoPoint => {
                let mut p1 = rng.gen_range(0..=len);
                let mut p2 = rng.gen_range(0..=len);
                if p1 > p2 {
                    std::mem::swap(&mut p1, &mut p2);
                }

                let mut child1 = Vec::with_capacity(len);
                let mut child2 = Vec::with_capacity(len);

                for i in 0..len {
                    if i < p1 || i >= p2 {
                        child1.push(parent1.genes()[i]);
                        child2.push(parent2.genes()[i]);
                    } else {
                        child1.push(parent2.genes()[i]);
                        child2.push(parent1.genes()[i]);
                    }
                }

                (RealGenome::new(child1), RealGenome::new(child2))
            }

            Self::Uniform(prob) => {
                let mut child1 = Vec::with_capacity(len);
                let mut child2 = Vec::with_capacity(len);

                for i in 0..len {
                    if rng.gen::<f64>() < *prob {
                        child1.push(parent2.genes()[i]);
                        child2.push(parent1.genes()[i]);
                    } else {
                        child1.push(parent1.genes()[i]);
                        child2.push(parent2.genes()[i]);
                    }
                }

                (RealGenome::new(child1), RealGenome::new(child2))
            }

            Self::Blend(alpha) => {
                let mut child1 = Vec::with_capacity(len);
                let mut child2 = Vec::with_capacity(len);

                for i in 0..len {
                    let p1 = parent1.genes()[i];
                    let p2 = parent2.genes()[i];
                    let diff = (p2 - p1).abs();
                    if diff < f64::EPSILON || diff.is_nan() {
                        child1.push(p1);
                        child2.push(p1);
                    } else {
                        let min_val = p1.min(p2) - alpha * diff;
                        let max_val = p1.max(p2) + alpha * diff;
                        child1.push(rng.gen_range(min_val..=max_val));
                        child2.push(rng.gen_range(min_val..=max_val));
                    }
                }

                (RealGenome::new(child1), RealGenome::new(child2))
            }

            Self::SimulatedBinary(eta) => {
                let mut child1 = Vec::with_capacity(len);
                let mut child2 = Vec::with_capacity(len);

                for i in 0..len {
                    let p1 = parent1.genes()[i];
                    let p2 = parent2.genes()[i];

                    let u: f64 = rng.gen();
                    let beta = if u <= 0.5 {
                        (2.0 * u).powf(1.0 / (eta + 1.0))
                    } else {
                        (1.0 / (2.0 * (1.0 - u))).powf(1.0 / (eta + 1.0))
                    };

                    child1.push(0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2));
                    child2.push(0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2));
                }

                (RealGenome::new(child1), RealGenome::new(child2))
            }

            Self::Arithmetic => {
                let alpha: f64 = rng.gen();
                let mut child1 = Vec::with_capacity(len);
                let mut child2 = Vec::with_capacity(len);

                for i in 0..len {
                    let p1 = parent1.genes()[i];
                    let p2 = parent2.genes()[i];
                    child1.push(alpha * p1 + (1.0 - alpha) * p2);
                    child2.push((1.0 - alpha) * p1 + alpha * p2);
                }

                (RealGenome::new(child1), RealGenome::new(child2))
            }

            // DE-style difference crossover needs population context (a best
            // base plus fresh random donors); the GA step paths special-case
            // the arm and never reach this two-parent form. Here it
            // degenerates to extrapolation along the parental difference.
            Self::Differential { f } => {
                let child1 =
                    differential_offspring(parent1.genes(), parent1.genes(), parent2.genes(), *f);
                let child2 =
                    differential_offspring(parent2.genes(), parent2.genes(), parent1.genes(), *f);
                (RealGenome::new(child1), RealGenome::new(child2))
            }
        }
    }
}

/// Computes a differential-evolution trial genome: `best + f * (r0 - r1)`
/// per gene.
fn differential_offspring(best: &[f64], r0: &[f64], r1: &[f64], f: f64) -> Vec<f64> {
    debug_assert_eq!(best.len(), r0.len());
    debug_assert_eq!(best.len(), r1.len());
    best.iter()
        .zip(r0)
        .zip(r1)
        .map(|((&b, &a), &c)| b + f * (a - c))
        .collect()
}

/// Produces two DE best/1-bin offspring from a population snapshot.
///
/// The base is the population's best individual (fitness is maximized); each
/// child draws a fresh donor pair `(r0, r1)` of distinct random population
/// members. The caller applies bounds clamping afterwards, exactly as for
/// the two-parent crossover arms.
///
/// # Panics
///
/// Only via the internal `best_individual` lookup, which cannot fire: the
/// empty-population case returns early above it. `differential_offspring`
/// debug-asserts equal genome lengths.
pub fn differential_children<G: Genome, R: Rng>(
    individuals: &[Individual<G>],
    f: f64,
    rng: &mut R,
) -> (G, G) {
    if individuals.is_empty() {
        return (G::default(), G::default());
    }

    let best_idx = individuals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.fitness
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&b.fitness.unwrap_or(f64::NEG_INFINITY))
        })
        .map(|(i, _)| i)
        .expect("non-empty population has a best individual");
    let best = individuals[best_idx].genome.as_f64_vec();

    let n = individuals.len();
    let child = |rng: &mut R| -> G {
        // A fresh donor pair per child; the modulo shift keeps the two
        // donors distinct without a resample loop.
        let (i0, i1) = if n == 1 {
            (0, 0)
        } else {
            let i0 = rng.gen_range(0..n);
            let mut i1 = rng.gen_range(0..n - 1);
            if i1 >= i0 {
                i1 += 1;
            }
            (i0, i1)
        };
        let r0 = individuals[i0].genome.as_f64_vec();
        let r1 = individuals[i1].genome.as_f64_vec();
        G::from_f64_vec(differential_offspring(&best, &r0, &r1, f))
    };

    (child(rng), child(rng))
}

impl Crossover<BinaryGenome> for BinaryCrossover {
    fn crossover<R: Rng>(
        &self,
        parent1: &BinaryGenome,
        parent2: &BinaryGenome,
        rng: &mut R,
    ) -> (BinaryGenome, BinaryGenome) {
        let len = parent1.len().min(parent2.len());
        if len == 0 {
            return (BinaryGenome::default(), BinaryGenome::default());
        }

        match self {
            Self::SinglePoint => {
                let point = rng.gen_range(0..=len);
                let mut child1: BitVec<u64, Lsb0> = BitVec::with_capacity(len);
                let mut child2: BitVec<u64, Lsb0> = BitVec::with_capacity(len);

                for i in 0..len {
                    if i < point {
                        child1.push(parent1.bits()[i]);
                        child2.push(parent2.bits()[i]);
                    } else {
                        child1.push(parent2.bits()[i]);
                        child2.push(parent1.bits()[i]);
                    }
                }

                (BinaryGenome::new(child1), BinaryGenome::new(child2))
            }

            Self::TwoPoint => {
                let mut p1 = rng.gen_range(0..=len);
                let mut p2 = rng.gen_range(0..=len);
                if p1 > p2 {
                    std::mem::swap(&mut p1, &mut p2);
                }

                let mut child1: BitVec<u64, Lsb0> = BitVec::with_capacity(len);
                let mut child2: BitVec<u64, Lsb0> = BitVec::with_capacity(len);

                for i in 0..len {
                    if i < p1 || i >= p2 {
                        child1.push(parent1.bits()[i]);
                        child2.push(parent2.bits()[i]);
                    } else {
                        child1.push(parent2.bits()[i]);
                        child2.push(parent1.bits()[i]);
                    }
                }

                (BinaryGenome::new(child1), BinaryGenome::new(child2))
            }

            Self::Uniform(prob) => {
                let mut child1: BitVec<u64, Lsb0> = BitVec::with_capacity(len);
                let mut child2: BitVec<u64, Lsb0> = BitVec::with_capacity(len);

                for i in 0..len {
                    if rng.gen::<f64>() < *prob {
                        child1.push(parent2.bits()[i]);
                        child2.push(parent1.bits()[i]);
                    } else {
                        child1.push(parent1.bits()[i]);
                        child2.push(parent2.bits()[i]);
                    }
                }

                (BinaryGenome::new(child1), BinaryGenome::new(child2))
            }
        }
    }
}

impl Crossover<PermutationGenome> for PermutationCrossover {
    fn crossover<R: Rng>(
        &self,
        parent1: &PermutationGenome,
        parent2: &PermutationGenome,
        rng: &mut R,
    ) -> (PermutationGenome, PermutationGenome) {
        let len = parent1.len().min(parent2.len());
        if len < 2 {
            return (parent1.clone(), parent2.clone());
        }

        match self {
            Self::Order => order_crossover(parent1, parent2, rng),
            Self::PartiallyMapped => pmx_crossover(parent1, parent2, rng),
            Self::Cycle => cycle_crossover(parent1, parent2),
            Self::EdgeRecombination => edge_recombination(parent1, parent2, rng),
        }
    }
}

/// Order Crossover (OX1) for permutations.
#[allow(clippy::items_after_statements)]
fn order_crossover<R: Rng>(
    parent1: &PermutationGenome,
    parent2: &PermutationGenome,
    rng: &mut R,
) -> (PermutationGenome, PermutationGenome) {
    let len = parent1.len();
    let mut p1 = rng.gen_range(0..len);
    let mut p2 = rng.gen_range(0..len);
    if p1 > p2 {
        std::mem::swap(&mut p1, &mut p2);
    }

    let mut child1 = vec![usize::MAX; len];
    let mut child2 = vec![usize::MAX; len];

    // Copy the segment
    for i in p1..=p2 {
        child1[i] = parent1[i];
        child2[i] = parent2[i];
    }

    // Fill remaining positions
    fn fill_remaining(child: &mut [usize], parent: &PermutationGenome, _p1: usize, p2: usize) {
        let len = child.len();
        let mut pos = (p2 + 1) % len;

        for i in 0..len {
            let idx = (p2 + 1 + i) % len;
            let gene = parent[idx];

            if !child.contains(&gene) {
                child[pos] = gene;
                pos = (pos + 1) % len;
            }
        }
    }

    fill_remaining(&mut child1, parent2, p1, p2);
    fill_remaining(&mut child2, parent1, p1, p2);

    let mut g1 = PermutationGenome::new(child1);
    let mut g2 = PermutationGenome::new(child2);
    g1.repair();
    g2.repair();

    (g1, g2)
}

/// Partially Mapped Crossover (PMX) for permutations.
fn pmx_crossover<R: Rng>(
    parent1: &PermutationGenome,
    parent2: &PermutationGenome,
    rng: &mut R,
) -> (PermutationGenome, PermutationGenome) {
    let len = parent1.len();
    let mut p1 = rng.gen_range(0..len);
    let mut p2 = rng.gen_range(0..len);
    if p1 > p2 {
        std::mem::swap(&mut p1, &mut p2);
    }

    pmx_with_segment(parent1, parent2, p1, p2)
}

/// PMX with an explicit mapping segment `p1..=p2`.
#[allow(clippy::items_after_statements)]
fn pmx_with_segment(
    parent1: &PermutationGenome,
    parent2: &PermutationGenome,
    p1: usize,
    p2: usize,
) -> (PermutationGenome, PermutationGenome) {
    let len = parent1.len();

    let mut child1 = vec![usize::MAX; len];
    let mut child2 = vec![usize::MAX; len];

    // Copy segments
    for i in p1..=p2 {
        child1[i] = parent1[i];
        child2[i] = parent2[i];
    }

    // Build mapping
    let mut map1: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut map2: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();

    for i in p1..=p2 {
        map1.insert(parent2[i], parent1[i]);
        map2.insert(parent1[i], parent2[i]);
    }

    // Fill remaining positions
    fn fill_position(
        child: &mut [usize],
        parent: &PermutationGenome,
        map: &std::collections::HashMap<usize, usize>,
        p1: usize,
        p2: usize,
    ) {
        let len = child.len();
        // The mapping is a bijection over the segment, so a colliding gene resolves
        // in at most one step per segment position. The bound keeps the chase finite
        // even if the mapping is ever wired up in the wrong direction.
        let max_steps = p2 - p1 + 1;
        for i in 0..len {
            if i >= p1 && i <= p2 {
                continue;
            }

            let mut gene = parent[i];
            for _ in 0..max_steps {
                if !child[p1..=p2].contains(&gene) {
                    break;
                }
                match map.get(&gene) {
                    Some(&mapped) => gene = mapped,
                    None => break,
                }
            }
            child[i] = gene;
        }
    }

    // `child1` carries parent1's segment, so a gene taken from parent2 that collides
    // with that segment must be replaced via parent1 -> parent2 (`map2`), and vice versa.
    fill_position(&mut child1, parent2, &map2, p1, p2);
    fill_position(&mut child2, parent1, &map1, p1, p2);

    let mut g1 = PermutationGenome::new(child1);
    let mut g2 = PermutationGenome::new(child2);
    g1.repair();
    g2.repair();

    (g1, g2)
}

/// Cycle Crossover (CX) for permutations.
fn cycle_crossover(
    parent1: &PermutationGenome,
    parent2: &PermutationGenome,
) -> (PermutationGenome, PermutationGenome) {
    let len = parent1.len();
    let mut child1 = vec![usize::MAX; len];
    let mut child2 = vec![usize::MAX; len];
    let mut cycle_num = 0;

    let pos1: std::collections::HashMap<usize, usize> = parent1
        .order()
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i))
        .collect();

    let mut used = vec![false; len];

    for start in 0..len {
        if used[start] {
            continue;
        }

        // Find cycle
        let mut cycle = Vec::new();
        let mut pos = start;

        loop {
            cycle.push(pos);
            used[pos] = true;
            let val = parent2[pos];
            pos = *pos1.get(&val).unwrap();

            if pos == start {
                break;
            }
        }

        // Alternate which parent each cycle comes from
        for &idx in &cycle {
            if cycle_num % 2 == 0 {
                child1[idx] = parent1[idx];
                child2[idx] = parent2[idx];
            } else {
                child1[idx] = parent2[idx];
                child2[idx] = parent1[idx];
            }
        }

        cycle_num += 1;
    }

    (
        PermutationGenome::new(child1),
        PermutationGenome::new(child2),
    )
}

/// Edge Recombination Crossover for permutations.
#[allow(clippy::items_after_statements)]
fn edge_recombination<R: Rng>(
    parent1: &PermutationGenome,
    parent2: &PermutationGenome,
    rng: &mut R,
) -> (PermutationGenome, PermutationGenome) {
    // Simplified version: just use order crossover for second child
    let len = parent1.len();

    // Build edge table
    let mut edges = vec![std::collections::BTreeSet::new(); len];

    fn add_edges(edges: &mut [std::collections::BTreeSet<usize>], parent: &PermutationGenome) {
        let len = parent.len();
        for i in 0..len {
            let curr = parent[i];
            let prev = parent[(i + len - 1) % len];
            let next = parent[(i + 1) % len];
            edges[curr].insert(prev);
            edges[curr].insert(next);
        }
    }

    add_edges(&mut edges, parent1);
    add_edges(&mut edges, parent2);

    // Build child
    let mut child = Vec::with_capacity(len);
    let mut current = parent1[0];
    let mut remaining: std::collections::BTreeSet<usize> = (0..len).collect();

    while child.len() < len {
        child.push(current);
        remaining.remove(&current);

        // Remove current from all edge lists
        for edge_set in &mut edges {
            edge_set.remove(&current);
        }

        if remaining.is_empty() {
            break;
        }

        // Choose next: prefer neighbor with fewest edges
        let valid_neighbors: Vec<_> = edges[current]
            .iter()
            .filter(|n| remaining.contains(n))
            .copied()
            .collect();

        current = if valid_neighbors.is_empty() {
            // Pick random remaining
            let index = rng.gen_range(0..remaining.len());
            *remaining.iter().nth(index).unwrap()
        } else {
            // Pick neighbor with fewest edges
            *valid_neighbors
                .iter()
                .min_by_key(|&&n| edges[n].len())
                .unwrap()
        };
    }

    let child1 = PermutationGenome::new(child);
    let child2 = order_crossover(parent1, parent2, rng).1;

    (child1, child2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_real_single_point() {
        let p1 = RealGenome::new(vec![1.0, 2.0, 3.0, 4.0]);
        let p2 = RealGenome::new(vec![5.0, 6.0, 7.0, 8.0]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = RealCrossover::SinglePoint.crossover(&p1, &p2, &mut rng);
        assert_eq!(c1.len(), 4);
        assert_eq!(c2.len(), 4);
    }

    #[test]
    fn test_blend_crossover() {
        let p1 = RealGenome::new(vec![0.0, 0.0]);
        let p2 = RealGenome::new(vec![10.0, 10.0]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = RealCrossover::Blend(0.5).crossover(&p1, &p2, &mut rng);
        assert_eq!(c1.len(), 2);
        assert_eq!(c2.len(), 2);
    }

    #[test]
    fn test_binary_crossover() {
        let p1 = BinaryGenome::from_bools(&[true, true, true, true]);
        let p2 = BinaryGenome::from_bools(&[false, false, false, false]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = BinaryCrossover::TwoPoint.crossover(&p1, &p2, &mut rng);
        assert_eq!(c1.len(), 4);
        assert_eq!(c2.len(), 4);
    }

    #[test]
    fn test_order_crossover() {
        let p1 = PermutationGenome::new(vec![0, 1, 2, 3, 4]);
        let p2 = PermutationGenome::new(vec![4, 3, 2, 1, 0]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = PermutationCrossover::Order.crossover(&p1, &p2, &mut rng);
        assert_eq!(c1.len(), 5);
        assert_eq!(c2.len(), 5);

        // Verify valid permutations
        let mut sorted1: Vec<_> = c1.order().to_vec();
        let mut sorted2: Vec<_> = c2.order().to_vec();
        sorted1.sort_unstable();
        sorted2.sort_unstable();
        assert_eq!(sorted1, vec![0, 1, 2, 3, 4]);
        assert_eq!(sorted2, vec![0, 1, 2, 3, 4]);
    }

    fn assert_is_permutation(genome: &PermutationGenome, len: usize) {
        let mut sorted: Vec<_> = genome.order().to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..len).collect::<Vec<_>>());
    }

    #[test]
    fn test_pmx_crossover_returns() {
        let p1 = PermutationGenome::new(vec![0, 1, 2, 3]);
        let p2 = PermutationGenome::new(vec![2, 3, 0, 1]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = PermutationCrossover::PartiallyMapped.crossover(&p1, &p2, &mut rng);
        assert_is_permutation(&c1, 4);
        assert_is_permutation(&c2, 4);
    }

    #[test]
    fn test_pmx_preserves_segments_for_every_segment() {
        let p1 = PermutationGenome::new(vec![0, 1, 2, 3]);
        let p2 = PermutationGenome::new(vec![2, 3, 0, 1]);

        for start in 0..4 {
            for end in start..4 {
                let (c1, c2) = pmx_with_segment(&p1, &p2, start, end);
                assert_is_permutation(&c1, 4);
                assert_is_permutation(&c2, 4);
                assert_eq!(
                    &c1.order()[start..=end],
                    &p1.order()[start..=end],
                    "child1 lost parent1's segment {start}..={end}"
                );
                assert_eq!(
                    &c2.order()[start..=end],
                    &p2.order()[start..=end],
                    "child2 lost parent2's segment {start}..={end}"
                );
            }
        }
    }

    #[test]
    fn test_pmx_sweep_over_random_parents_and_segments() {
        let mut rng = crate::rng::create_rng(Some(7));

        for len in 2..=8usize {
            for _ in 0..200 {
                let g1 = PermutationGenome::random(&mut rng, len, &[], &[]);
                let g2 = PermutationGenome::random(&mut rng, len, &[], &[]);
                let a = rng.gen_range(0..len);
                let b = rng.gen_range(0..len);
                let (start, end) = if a <= b { (a, b) } else { (b, a) };

                let (c1, c2) = pmx_with_segment(&g1, &g2, start, end);
                assert_is_permutation(&c1, len);
                assert_is_permutation(&c2, len);
                assert_eq!(&c1.order()[start..=end], &g1.order()[start..=end]);
                assert_eq!(&c2.order()[start..=end], &g2.order()[start..=end]);
            }
        }
    }

    #[test]
    fn test_edge_recombination_is_reproducible() {
        let p1 = PermutationGenome::new(vec![0, 1, 2, 3, 4, 5, 6, 7]);
        let p2 = PermutationGenome::new(vec![0, 7, 3, 4, 2, 6, 5, 1]);
        let mut rng1 = crate::rng::create_rng(Some(42));
        let mut rng2 = crate::rng::create_rng(Some(42));

        let children1 = PermutationCrossover::EdgeRecombination.crossover(&p1, &p2, &mut rng1);
        let children2 = PermutationCrossover::EdgeRecombination.crossover(&p1, &p2, &mut rng2);

        assert_eq!(children1.0.order(), children2.0.order());
        assert_eq!(children1.1.order(), children2.1.order());
        assert_eq!(children1.0.order(), &[0, 1, 5, 4, 2, 3, 7, 6]);
    }

    #[test]
    fn test_edge_recombination_produces_valid_permutations() {
        let p1 = PermutationGenome::new(vec![0, 1, 2, 3, 4, 5, 6, 7]);
        let p2 = PermutationGenome::new(vec![0, 7, 3, 4, 2, 6, 5, 1]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (child1, child2) =
            PermutationCrossover::EdgeRecombination.crossover(&p1, &p2, &mut rng);

        assert_is_permutation(&child1, 8);
        assert_is_permutation(&child2, 8);
    }

    #[test]
    // The alpha is set from a literal in the default, so exact comparison is safe.
    #[allow(clippy::float_cmp)]
    fn test_default_real_crossover_is_blend() {
        let CrossoverOperator::Real(RealCrossover::Blend(alpha)) =
            CrossoverOperator::<RealGenome>::default()
        else {
            panic!("default real crossover is not BLX")
        };
        assert_eq!(alpha, 0.5);
    }

    #[test]
    fn test_sbx_identical_parents_yield_parents() {
        let p = RealGenome::new(vec![2.5, -3.0, 7.25, 0.0]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = RealCrossover::SimulatedBinary(20.0).crossover(&p, &p, &mut rng);
        assert_eq!(c1.genes(), p.genes());
        assert_eq!(c2.genes(), p.genes());
    }

    #[test]
    fn test_sbx_eta20_offspring_near_parental_hull() {
        // SBX extrapolates beyond the parental interval with a polynomial
        // tail whose width is controlled by eta. At eta=20 the tail is thin,
        // so offspring overshoot of the parental hull stays a small fraction
        // of the parental gap.
        let mut rng = crate::rng::create_rng(Some(7));
        let mut max_overshoot = 0.0f64;
        for _ in 0..4_000 {
            let p1 = RealGenome::new(vec![
                rng.gen_range(-10.0..=10.0),
                rng.gen_range(-10.0..=10.0),
            ]);
            let p2 = RealGenome::new(vec![
                rng.gen_range(-10.0..=10.0),
                rng.gen_range(-10.0..=10.0),
            ]);
            let (c1, c2) = RealCrossover::SimulatedBinary(20.0).crossover(&p1, &p2, &mut rng);

            for child in [c1, c2] {
                for i in 0..2 {
                    let lo = p1.genes()[i].min(p2.genes()[i]);
                    let hi = p1.genes()[i].max(p2.genes()[i]);
                    let gap = (hi - lo).max(1e-12);
                    let overshoot =
                        ((child.genes()[i] - hi).max(lo - child.genes()[i])).max(0.0) / gap;
                    max_overshoot = max_overshoot.max(overshoot);
                }
            }
        }

        assert!(
            max_overshoot < 1.0,
            "SBX(20) offspring strayed too far from the parental hull: max overshoot {max_overshoot}"
        );
    }

    #[test]
    fn test_sbx_higher_eta_shrinks_offspring_dispersion() {
        let mean_dispersion = |eta: f64| -> f64 {
            let mut rng = crate::rng::create_rng(Some(3));
            let p1 = RealGenome::new(vec![-4.0; 500]);
            let p2 = RealGenome::new(vec![4.0; 500]);
            let mut total = 0.0f64;
            for _ in 0..200 {
                let (c1, _) = RealCrossover::SimulatedBinary(eta).crossover(&p1, &p2, &mut rng);
                total += c1.genes().iter().map(|g| (g + 4.0).abs()).sum::<f64>();
            }
            total / (200.0 * 500.0)
        };

        let low_eta = mean_dispersion(2.0);
        let high_eta = mean_dispersion(50.0);
        assert!(
            high_eta < low_eta,
            "expected tighter offspring at higher eta: eta=2 {low_eta}, eta=50 {high_eta}"
        );
        // The parental gap is 8; at eta=50 offspring should stay well inside it.
        assert!(
            high_eta < 4.0,
            "eta=50 offspring dispersion {high_eta} is not concentrated near the parents"
        );
    }

    // Donor math is fixed: best + f * (r0 - r1) per gene.
    #[test]
    fn test_differential_offspring_known_f() {
        let best = [1.0, 2.0, 3.0];
        let r0 = [3.0, 4.0, 5.0];
        let r1 = [1.0, 0.0, 1.0];

        let child = differential_offspring(&best, &r0, &r1, 0.5);
        assert_eq!(child, vec![2.0, 4.0, 5.0]);

        // Negative f extrapolates the other way.
        let child = differential_offspring(&best, &r0, &r1, -1.0);
        assert_eq!(child, vec![-1.0, -2.0, -1.0]);
    }

    #[test]
    fn test_differential_two_parent_form_extrapolates() {
        let p1 = RealGenome::new(vec![0.0, 0.0]);
        let p2 = RealGenome::new(vec![10.0, 10.0]);
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = RealCrossover::Differential { f: 0.5 }.crossover(&p1, &p2, &mut rng);
        assert_eq!(c1.genes(), &[-5.0, -5.0]);
        assert_eq!(c2.genes(), &[15.0, 15.0]);
    }

    fn fixture_individuals() -> Vec<Individual<RealGenome>> {
        (0..5)
            .map(|i| {
                let mut ind = Individual::new(RealGenome::new(vec![f64::from(i); 3]));
                ind.fitness = Some(f64::from(i));
                ind
            })
            .collect()
    }

    // With f = 0 the donor difference vanishes and every offspring is a
    // copy of the population's best individual (fitness maximized).
    #[test]
    fn test_differential_children_f_zero_yields_best() {
        let individuals = fixture_individuals();
        let mut rng = crate::rng::create_rng(Some(42));

        let (c1, c2) = differential_children(&individuals, 0.0, &mut rng);
        assert_eq!(c1.genes(), &[4.0, 4.0, 4.0]);
        assert_eq!(c2.genes(), &[4.0, 4.0, 4.0]);
    }

    // child - best must be the difference of two population rows (the
    // donor pair), here exercised at f = 1 with a small tolerance for the
    // float round-trip through from_f64_vec.
    #[test]
    fn test_differential_children_track_donor_difference() {
        let individuals = fixture_individuals();
        let best = individuals
            .iter()
            .max_by(|a, b| {
                a.fitness
                    .unwrap_or(f64::NEG_INFINITY)
                    .total_cmp(&b.fitness.unwrap_or(f64::NEG_INFINITY))
            })
            .unwrap()
            .genome
            .clone();
        let mut rng = crate::rng::create_rng(Some(7));

        for _ in 0..50 {
            let (c1, _) = differential_children(&individuals, 1.0, &mut rng);
            let delta: Vec<f64> = c1
                .genes()
                .iter()
                .zip(best.genes())
                .map(|(a, b)| a - b)
                .collect();
            let found = individuals.iter().any(|r0| {
                individuals.iter().any(|r1| {
                    r0.genome
                        .genes()
                        .iter()
                        .zip(r1.genome.genes())
                        .zip(&delta)
                        .all(|((&a, &b), &d)| (a - b - d).abs() < 1e-9)
                })
            });
            assert!(found, "child delta {delta:?} is not a donor difference");
        }
    }

    // Donors are drawn fresh per child, so repeated runs with distinct
    // seeds spread over the donor space; a fixed seed must reproduce.
    #[test]
    fn test_differential_children_are_reproducible() {
        let individuals = fixture_individuals();

        let mut rng1 = crate::rng::create_rng(Some(42));
        let mut rng2 = crate::rng::create_rng(Some(42));
        let (a1, a2) = differential_children(&individuals, 0.7, &mut rng1);
        let (b1, b2) = differential_children(&individuals, 0.7, &mut rng2);
        assert_eq!(a1.genes(), b1.genes());
        assert_eq!(a2.genes(), b2.genes());
    }
}
