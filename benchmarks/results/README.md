# D3 benchmark evidence: default pinning, startup timing, library comparison

All numbers below were produced on one machine and protocol, from the
`task/d3-benchmark-sweep-default-pinning-start-5hOLygKJ` branch on top of
`8cc014c` (D1 + D2 merged). Raw data is committed beside this file.

## Protocol (applies to every table here)

- Machine: x86-64 Linux container, 8 vCPU.
- Python 3.13, numpy 2.5.5, pymoo 0.6.2, DEAP 1.4, pygad 3.9.2, scipy 1.17.1.
- parga built in release mode via maturin from this checkout (no PyPI wheel exists).
- Fitness functions: sphere / rastrigin / rosenbrock / ackley, 10-D and 30-D,
  bounds `[-10, 10]`.
- Budget: 20k evaluations per run (population 100 → 200 generations), all
  sign-fixed to minimization.
- Seeds: 9 per cell (`range(9)`) for every library and configuration; tables
  report medians.

## 1. Operator sweep — what pinned the defaults

`benchmarks/results/sweep.csv` (576 rows; 8 candidate configs x 4 functions
x 2 dims x 9 seeds), produced by `benchmarks/operator_sweep.py`:

```
python3 benchmarks/operator_sweep.py --out benchmarks/results/sweep.csv
```

Candidate matrix: crossover ∈ {SBX(20), BLX-α(0.5)} x mutation ∈
{polynomial(20), spread-scaled Gaussian} x mutation rate ∈ {0.01, 1/n}.

**Result: `blx+poly+rate=0.01` is the sweep winner and is what ships.** It is
never worse than 4th of 8 in any cell and 1st on rastrigin-30-D and
rosenbrock-30-D — the only configuration with no weak cell. Spread-scaled
Gaussian wins individual smooth cells (sphere, ackley) but collapses on
multimodal and boundary-crowded cells (rastrigin/ackley at 1/n, up to 7e4
on rosenbrock-30-D). SBX configurations trail the matching BLX ones on most
cells of this suite. The shipped defaults cite this CSV: BLX-α(0.5)
crossover + polynomial(20) mutation at rate 0.01.

## 2. Outcome gate: default ParGA vs default pymoo / DEAP

Median best value at 20k evals, 9 seeds (`benchmarks/results/comparison.csv`,
936 rows — every library and config at 9 seeds per cell):

| dim | function | parga default | deap default | pymoo default | parga beats both |
|---|---|---|---|---|---|
| 10 | sphere | 9.324e-20 | 2.036e-04 | 2.504e-05 | yes |
| 10 | rastrigin | 0.9951 | 4.7807 | 0.0025 | NO |
| 10 | rosenbrock | 7.1424 | 6.9988 | 2.8676 | NO |
| 10 | ackley | 2.818e-08 | 0.0178 | 0.0049 | yes |
| 30 | sphere | 3.442e-05 | 0.0022 | 0.0020 | yes |
| 30 | rastrigin | 17.3775 | 31.3211 | 1.3930 | NO |
| 30 | rosenbrock | 29.5411 | 28.1574 | 81.2472 | NO |
| 30 | ackley | 0.0017 | 0.0393 | 0.0300 | yes |

Outcome gates: **10-D ≥3/4 — FAILED (2/4)**; **30-D ≥2/4 — PASSED (2/4)**.

Failing functions and gaps at 10-D: rastrigin (pymoo 0.0025 vs best ParGA
config 0.084, a 34x gap) and rosenbrock (pymoo 2.87 vs best ParGA config
4.47, a 1.6x gap; scipy_de is ahead of both at 0.76). Critically, **no
candidate configuration in the sweep beats pymoo on those two cells** —
the gate is unreachable by any default pinning on this suite. The gap is
operator-structural (pymoo's default GA and SciPy's DE refine these
landscapes better than any of ParGA's blending or spread-based real
operators at this budget), not a defaults choice. Per the spec's failure
path, this is recorded and the decision returns to the orchestrator; the
pinned default is still the best configuration the sweep could select
(no other pinning passes the 10-D gate either).

| cell | best ParGA config (median) | pymoo default (median) |
|---|---|---|
| rastrigin 10-D | sbx+poly+rate=1/n: 0.0843 | 0.0025 |
| rosenbrock 10-D | sbx+poly+rate=1/n: 4.4720 | 2.8676 |

## 3. Full comparison

`benchmarks/results/comparison.csv` (936 rows; 8 ParGA candidate configs +
library-default rows for parga/pymoo/deap/pygad/scipy_de per cell, 9 seeds
each), produced by:

```
python3 benchmarks/operator_sweep.py --competitors --out benchmarks/results/comparison.csv
```

Median best over 9 seeds (see the CSV for per-seed values and run seconds;
`parga:default` below is the shipped `blx+poly+rate=0.01` pin):

- sphere 10-D: parga:blx+spread+0.01 3.6e-23, parga:default 9.3e-20 | scipy_de 1.5e-12, pymoo 2.5e-5, deap 2.0e-4, pygad 1.8e-1
- sphere 30-D: parga:blx+spread+1/n 2.1e-9, parga:blx+spread+0.01 1.7e-8, parga:default 3.4e-5 | pymoo 2.0e-3, deap 2.2e-3, scipy_de 2.4e-3, pygad 21
- rastrigin 10-D: pymoo 2.5e-3 < parga best (sbx+poly+1/n) 8.4e-2 < parga:default 1.0e0 < deap 4.8e0 < pygad 5.2e0 < scipy_de 16
- rastrigin 30-D: pymoo 1.4e0 < parga:default 1.7e1 < deap 3.1e1 < pygad 1.3e2 < scipy_de 1.9e2
- rosenbrock 10-D: scipy_de 0.76 < pymoo 2.9e0 < parga best 4.5e0 < deap 7.0e0 < parga:default 7.1e0 < pygad 6.3e1
- rosenbrock 30-D: deap 2.8e1 < parga:default 3.0e1 < scipy_de 3.0e1 < pymoo 8.1e1 < pygad 7.3e3
- ackley 10-D: parga:blx+spread+0.01 2.0e-11, parga:default 2.8e-8 | scipy_de 1.1e-6, pymoo 4.9e-3, deap 1.8e-2
- ackley 30-D: parga:blx+spread+1/n 3.4e-5, parga:default 1.7e-3 | pymoo 3.0e-2, deap 3.9e-2, scipy_de 4.5e-2

## 4. Startup timing recipe (construction flat in generations)

`benchmarks/timing_startup.py` sweeps `GA(...)` construction on a trivial
fitness over `generations` 100 → 100000. On this branch (release build):

| generations | construction median |
|---|---|
| 1000 | 8 µs |
| 10000 | 8 µs |
| 100000 | 8 µs |

Median(100k)/median(100) ratio **1.00** (gate: ≤2) — construction is flat in
`generations`. The same recipe at `db12f93` gave ratios 0.94 and 1.00. The
previously reported ~46 µs/generation "startup" cost is confirmed to be
evolved-loop time, not construction scaling; evolved-loop cost here measures
70–82 µs/generation (population 100, trivial fitness).

## 5. Engine-overhead regression gate vs db12f93

db12f93 evolved-loop timing: 71–82 µs/generation. This branch: 70–82
µs/generation — **no regression** (gate: ≤ +10%). The BLX-α default does not
change per-evaluation engine cost.

## 6. Parallel pool startup: cold lazy / warm reuse / pre-D2 eager

`benchmarks/pool_startup.py`: pop 100 x 9 evolutions (~1000 evaluations),
2 ms/eval busy-wait fitness, 10 workers, median over 5 runs:

| mode | wall-clock median |
|---|---|
| pre-D2 (eager pool, D1 build `912a880`) | 1.224 s |
| D2 cold (lazy boot, one run) | 1.374 s |
| D2 warm (`reuse_pool=True`, boot amortized) | 0.361 s |

On this boot-dominated shape (fixed pool startup ~1 s on this container vs
~0.2 s of actual evaluation work), the lazy cold path overlaps worker boot
with the in-process generation 0 and lands within ~12% of the pre-D2 eager
path — the measurable win is the warm-reuse path, which removes the fixed
cost entirely (-70% vs pre-D2). Absolute magnitudes are machine-specific
(spec's 0.80 s → 0.55 s gate was calibrated on the M4 container); the
ordering — warm ≪ pre-D2 ≈ cold — is the machine-independent result, and the
cold number the spec asked to be evidenced is recorded above.
