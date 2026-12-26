# Experiment guide

[RULER](../README.md) / Experiments

## Run a benchmark

The repository includes four problem–solver settings and ten [baselines](#baselines).
After the [quick start](../README.md#quick-start), run all 63 TSP GA instances
in terminal 2:

```bash
python run.py tsp_ga --output runs/tsp_ga
python verify.py runs/tsp_ga
```

Replace `tsp_ga` with another benchmark name from the table and use a new output directory.

| Benchmark | Solver | Instances | Budget per candidate per round |
| --- | --- | ---: | --- |
| `tsp_ga` | TSP GA + 2-opt | 63 | 120 evaluations |
| `tsp_sa` | TSP SA | 15 | 50 moves per node |
| `cvrp_pso` | CVRP PSO + ILS | 11 | 60 evaluations and 30 ILS iterations |
| `cvrp_sa` | CVRP SA + ILS | 11 | 20 moves per customer and 300 ILS iterations |

RULER starts each benchmark with empty rule memory. Between instances, it
resets the solver and carries the rules forward. Use `--limit N` to run the
first N instances in benchmark order.

In each of eight rounds, RULER evaluates three candidates from the same
checkpoint with the same random seed. To assess an edit, GA and SA compare
its cost with the median candidate cost for that round. PSO compares it
with the cost of continuing under the unchanged configuration. The selected
PSO trial continues for 180 evaluations and 90 ILS iterations.

## Baselines

The nine traditional baselines use the same solvers as RULER and evaluate
three candidates per round. They run on CPU without a model server.

Install the baseline dependencies once:

```bash
python -m pip install -r requirements/baselines.txt
```

**Compare against Sobol-QMC.** Use the same four TSP GA instances as the
quick start. The last command compares final costs and counts wins, ties
and losses for RULER.

```bash
python run.py tsp_ga --method qmc --limit 4 --output runs/ga_qmc
python verify.py runs/example --baseline runs/ga_qmc
```

| Family | Method | `--method` |
| --- | --- | --- |
| Control | Fixed configuration | `default` |
| Sampling | Random-HPO, LHS, Sobol-QMC | `random`, `lhs`, `qmc` |
| Model-based | TPE, SMBO, SMAC3 | `tpe`, `smbo`, `smac3` |
| Evolutionary | DE, NSGA-II | `de`, `nsgaii` |

**Run all nine baselines** on all four benchmarks:

```bash
python run_baselines.py --output runs/baselines
```

The suite writes `runs/baselines/summary.csv` and one directory per benchmark
and method. To run a subset, add `--algorithms tsp_sa cvrp_sa --methods tpe smbo smac3`.

### Point-LLM

Point-LLM uses Qwen3-8B to propose one configuration per round from the
current state, current configuration and the previous round's selected trial.
In terminal 1, stop the 4B server and start the 8B server:

```bash
.venv-service/bin/python serve.py --method point_llm --weights /path/to/Qwen3-8B --gpu 0 --port 18161
```

In terminal 2, run Point-LLM on all four benchmarks:

```bash
python run_baselines.py --methods point_llm --port 18161 --output runs/point
```

## Output files

| File | Contents |
| --- | --- |
| `config.json` | Benchmark, method, model, seeds and sampling temperature |
| `llm_calls.jsonl` | Model requests and responses for LLM-based methods |
| `cases.jsonl` | Trial configurations, search states, selected candidates and final routes |
| `summary.json` | Number of completed instances and mean gap |

To inspect one round, open `cases.jsonl` and group the entries in an instance's
`history` by `decision`.
`evaluation_parent` identifies the starting state, `config` gives each proposal,
and `selected` marks the winner. For PSO, `selected_state_commit` records the
additional search after selection.

`verify.py` checks trial budgets, state continuity and model settings, then
recomputes solution costs from the routes and instance files. The benchmark
score is the mean of `100 * (cost - reference) / reference` across instances.
Reference costs: [TSP GA](../experiments/protocols/tsp_ga_full.py),
[TSP SA](../experiments/protocols/tsp_sa.py) and [CVRP](../experiments/cvrp_panel.py).

## Environment

The [service profiles](../ruler_core/service_profiles.json) set model precision,
context length and GPU memory use. The [RULER client](../ruler_core/ruler_runtime.py)
uses seed 0 with temperature 0.1 for PSO and 0 for GA and both SA benchmarks.
The server and runner must use the same `--port` (default: 18163).

The benchmark data come from TSPLIB and CVRPLIB. The datasets, dependencies
and model weights are subject to their respective distribution terms.
