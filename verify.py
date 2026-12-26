"""Recompute solution costs and check evaluation budgets from a completed run."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import fmean
from urllib.parse import urlparse

from experiments.cvrp_panel import cvrp_pso_main11_panel, cvrp_sa_main11_panel
from experiments.protocols import RULER_IDS
from experiments.protocols.tsp_ga_full import TSP_FULL_KNOWN_OPTIMA
from experiments.protocols.tsp_sa import TSP_SA_MAIN_KNOWN_OPTIMA
from experiments.routing_online_core import phase_seed
from ruler_core.benchmarks import tsp_path
from ruler_core.methods.baselines import METHODS, TRADITIONAL
from ruler_core.solvers.cvrp_sa import load_cvrplib, route_loads
from ruler_core.solvers.tsp_sa import load_tsplib, tour_length


def benchmark(algorithm):
    """Use the same ordered instances and best-known costs as the runner."""
    if algorithm in ("tsp_ga", "tsp_sa"):
        optima = TSP_FULL_KNOWN_OPTIMA if algorithm == "tsp_ga" else TSP_SA_MAIN_KNOWN_OPTIMA
        return [(name, tsp_path(name), cost) for name, cost in optima.items()]
    panel = {"cvrp_pso": cvrp_pso_main11_panel, "cvrp_sa": cvrp_sa_main11_panel}
    return [(case.name, case.path, case.bks) for case in panel[algorithm]()]


def solution_cost(row, algorithm, path):
    """Measure the submitted routes using the original instance distances."""
    if algorithm.startswith("tsp"):
        instance = load_tsplib(path)
        tour = row["best_tour"]
        if sorted(tour) != list(range(instance.dimension)):
            raise ValueError(f"{instance.name}: expected one visit per city")
        return tour_length(instance.distance_matrix, tour)

    instance = load_cvrplib(path)
    routes = row["best_routes"]
    depot = instance.depot_index
    customers = sorted(node for route in routes for node in route)
    if customers != [i for i in range(instance.dimension) if i != depot] or not all(routes):
        raise ValueError(f"{instance.name}: invalid customer coverage")
    if max(route_loads(instance, routes)) > instance.capacity:
        raise ValueError(f"{instance.name}: vehicle capacity exceeded")
    if (algorithm == "cvrp_pso" and not instance.name.startswith("X-")
            and instance.declared_vehicles and len(routes) > instance.declared_vehicles):
        raise ValueError(f"{instance.name}: vehicle count exceeded")
    return sum(tour_length(instance.distance_matrix, [depot, *route]) for route in routes)


def check_budget(row, algorithm, width):
    """Check the main protocol in solver units, including work outside the probes."""
    initial = row["history"][0]["state_before"]
    ils = None
    trial_ils = None
    unit = "phase_iterations"
    if algorithm == "tsp_ga":
        from experiments.protocols.tsp_ga_full import TSP_GA_FULL_PROTOCOL
        from dataclasses import replace
        protocol = replace(TSP_GA_FULL_PROTOCOL, branch_width=width)
        purchased, selected = protocol.purchased_evaluations, protocol.selected_evaluations
        unit, trial_budget = "phase_evaluations", protocol.phase_evaluations
    elif algorithm == "cvrp_pso":
        from experiments.protocols.cvrp_pso import MAIN11_R8_PROTOCOL as p
        probe, commit = p.probe_evaluations, p.selected_commit_evaluations
        start = row["history"][0]["evaluation_parent"]["evaluations"]
        purchased = start + p.decisions * (width * probe + commit)
        selected = start + p.decisions * (probe + commit)
        unit, trial_budget = "phase_evaluations", probe
        trial_ils = round(probe * p.pso_intensifier_ratio)
        commit_ils = round(commit * p.pso_intensifier_ratio)
        ils = p.decisions * (width * trial_ils + commit_ils)
    else:
        if algorithm == "tsp_sa":
            from experiments.protocols.tsp_sa import TSP_SA_MAIN_PROTOCOL as p
            trial_budget = p.phase_iterations(initial["dimension"])
        else:
            from experiments.protocols.cvrp_sa import CVRP_SA_PROTOCOL as p
            trial_budget = p.phase_iterations(initial["customer_count"])
            trial_ils = p.intensifier_iterations_per_lane
            ils = p.decisions * width * trial_ils
        selected = p.decisions * trial_budget
        purchased = width * selected
    for trial in row["history"]:
        metrics = trial["phase_metrics"]
        label = f"{row['instance']} round {trial['decision']} candidate {trial['candidate_id']}"
        if metrics.get(unit) != trial_budget:
            raise ValueError(f"{label}: expected {trial_budget} {unit}")
        if trial_ils is not None and metrics.get("intensifier_iterations") != trial_ils:
            raise ValueError(f"{label}: expected {trial_ils} ILS iterations")
        if algorithm == "cvrp_pso" and trial["selected"]:
            continuation = trial["selected_state_commit"]
            measured = continuation["commit_phase_metrics"]
            if (continuation.get("probe_evaluations") != probe
                    or continuation.get("commit_evaluations") != commit
                    or measured.get("phase_evaluations") != commit
                    or measured.get("intensifier_iterations") != commit_ils):
                raise ValueError(f"{label}: inconsistent PSO continuation budget")
    if (row["branch_width"], row["purchased_iterations"], row["selected_iterations"],
            row.get("purchased_intensifier_iterations")) != (width, purchased, selected, ils):
        raise ValueError(f"{row['instance']}: solver budget differs from the main protocol")


def check_rounds(row, algorithm, width):
    """Follow the selected trajectory, including PSO's extra work after each probe."""
    objective = row["initial_objective"]
    pso = algorithm == "cvrp_pso"
    field = "best_length" if algorithm.startswith("tsp") else "best_cost"
    for start in range(0, len(row["history"]), width):
        group = row["history"][start:start+width]
        parent = group[0]["evaluation_parent"]
        seed = phase_seed(row["seed"], start // width)
        label = f"{row['instance']} round {start // width}"
        if any(t["evaluation_parent"] != parent for t in group):
            raise ValueError(f"{label}: siblings disagree on parent or seed")
        if parent["best_objective"] != objective:
            raise ValueError(f"{label}: parent objective differs from previous winner")
        if parent.get("phase_seed") != seed:
            raise ValueError(f"{label}: unexpected phase seed")
        winner = next(t for t in group if t["selected"])
        objective = winner["state_after"][field]
        if pso:
            commit = winner["selected_state_commit"]
            if (commit["commit_seed"] != seed + 97 or commit["probe_best_cost"] != objective
                    or commit["probe_candidate_id"] != winner["candidate_id"]):
                raise ValueError(f"{label}: commit does not match the selected probe or seed")
            objective = commit["committed_best_cost"]
    if objective != row["best_objective"]:
        raise ValueError(f"{row['instance']}: final objective differs from the last winner")


def check_case(row, algorithm, method, case):
    name, path, ref = case
    if row["instance"] != name:
        raise ValueError(f"Expected {name}, found {row['instance']}")
    expected_method = RULER_IDS[algorithm] if method == "ruler" else method
    if row["method"] != expected_method:
        raise ValueError(f"{name}: expected method {expected_method}, found {row['method']}")
    history = row["history"]
    width = 1 if method == "point_llm" else 3
    if (len(history) != 8 * width
            or any(int(item["decision"]) != i // width for i, item in enumerate(history))
            or any(sum(bool(t["selected"]) for t in history[i:i+width]) != 1
                   for i in range(0, len(history), width))):
        raise ValueError(f"{name}: expected 8 rounds of {width} candidates with 1 winner each")
    check_budget(row, algorithm, width)
    check_rounds(row, algorithm, width)
    cost = solution_cost(row, algorithm, path)
    if cost != row["best_objective"]:
        raise ValueError(f"{name}: solution cost {cost} differs from reported objective")
    if row.get("reference_objective", row.get("reference")) != ref:
        raise ValueError(f"{name}: recorded reference differs from the benchmark")
    gap = (cost - ref) / ref
    if not isclose(gap, row["relative_gap"], abs_tol=1e-10):
        raise ValueError(f"{name}: inconsistent reference gap")
    return 100 * gap


def check(path):
    """Validate a run and retain only the final costs for paired comparisons."""
    summary = json.loads((path / "summary.json").read_text())
    config = json.loads((path / "config.json").read_text())
    if config != {k: v for k, v in summary.items() if k not in ("count", "mean_gap_percent")}:
        raise ValueError(f"{path}: config and summary disagree")
    name = summary["algorithm"]
    method = summary.get("method", "ruler")
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    cases = benchmark(name)[:summary["limit"]]
    size = len(cases)
    gaps = []
    costs = {}
    with (path / "cases.jsonl").open() as stream:
        for i, (line, case) in enumerate(zip(stream, cases, strict=True)):
            row = json.loads(line)
            seed = i if name in ("tsp_ga", "cvrp_pso") else 0
            if summary["solver_seed"] != 0 or row["seed"] != seed:
                raise ValueError(f"{path}: unexpected solver seed for {case[0]}")
            gaps.append(check_case(row, name, method, case))
            costs[row["instance"]] = row["best_objective"]
    mean = fmean(gaps)
    if summary["count"] != size or not isclose(mean, summary["mean_gap_percent"], abs_tol=1e-9):
        raise ValueError(f"{path}: inconsistent summary")
    calls = errors = 0
    log = path / "llm_calls.jsonl"
    if log.exists():
        with log.open() as stream:
            for line in stream:
                request = json.loads(line)
                model = "qwen3-8b-local" if method == "point_llm" else "qwen3-4b-awq-local"
                port = urlparse(request["endpoint"]).port
                if request["model"] != model or summary["model"] != f"{model}-{port}":
                    raise ValueError(f"{path}: model or service port differs from summary")
                if (request["request_seed"], request["temperature"]) != (summary["llm_seed"], summary["temperature"]):
                    raise ValueError(f"{path}: request settings differ from summary")
                calls += 1
                errors += bool(request["error"])
    cold_only = method == "ruler" and name == "tsp_ga" and size <= 3
    if (errors or (method in TRADITIONAL and calls)
            or (method not in TRADITIONAL and not cold_only and not calls)
            or (method == "point_llm" and calls != 8 * size)):
        raise ValueError(f"{path}: check model service ({calls} calls, {errors} errors)")
    print(f"{name}/{method} n={size}: mean gap {mean:.6f}%, calls {calls}")
    return name, method, costs


def win_tie_loss(run, baseline):
    """Compare final objectives before rounding gaps for display."""
    algorithm, method, costs = run
    other_algorithm, other_method, other = baseline
    if method != "ruler" or other_method == "ruler":
        raise ValueError("Expected a RULER run followed by a baseline")
    if algorithm != other_algorithm or list(costs) != list(other):
        raise ValueError("Both runs must use the same solver and ordered instances")
    differences = [cost - other[name] for name, cost in costs.items()]
    wins = sum(d < -1e-9 for d in differences)
    ties = sum(abs(d) <= 1e-9 for d in differences)
    return wins, ties, len(costs) - wins - ties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--baseline", nargs="+", type=Path,
                        help="compare one RULER run with each baseline directory")
    args = parser.parse_args()
    if not args.baseline:
        for path in args.runs:
            check(path)
        return
    if len(args.runs) != 1:
        parser.error("provide one RULER run before --baseline")
    run = check(args.runs[0])
    for path in args.baseline:
        baseline = check(path)
        wins, ties, losses = win_tie_loss(run, baseline)
        print(f"RULER vs {baseline[1]}: {wins} wins, {ties} ties, {losses} losses")


if __name__ == "__main__":
    main()
