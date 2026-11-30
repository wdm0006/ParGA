# ParGA benchmarks

- `compare_libs.py` — wall-clock + final-fitness comparison of ParGA against
  DEAP and pymoo (uv script; builds parga from this checkout).
- `operator_sweep.py` — operator sweep (crossover x mutation x mutation rate)
  on sphere/rastrigin/rosenbrock/ackley at 10-D/30-D; `--competitors` adds
  library-default rows for pymoo, DEAP, PyGAD and SciPy DE. Writes CSV.
- `f2_differential_gate.py` — A/B of the opt-in `CrossoverMethod.differential`
  arms against the shipped default (spec F2 gate). Writes CSV.
- `f3_pattern_search_gate.py` — A/B of the `local_search_iters` pattern-search
  polish arms against the shipped default at a shared 20k-eval budget (spec F3
  gate). Writes CSV.
- `pool_startup.py` — parallel pool startup cost: cold lazy boot vs
  `reuse_pool=True` warm reuse, 2 ms/eval fitness, 10 workers.
- `timing_startup.py` — `GA(...)` construction time vs configured
  `generations` (flat; see results README).

Results, protocol, and the evidence behind the shipped defaults live in
`results/README.md` (raw CSVs beside it). The defaults pinned in
`src/operators/crossover.rs` and `python/parga/parallel.py` — BLX-α(0.5)
crossover, polynomial(20) mutation, rate 0.01 — cite
`results/sweep.csv`.
