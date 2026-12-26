"""CVRP-PSO trial execution and state transitions, independent of CLI/reporting."""
from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import random
import time

from ruler_core.benchmarks import Benchmark
from ruler_core.solvers.cvrp_sa import route_loads
from ruler_core.solvers.pso import (
    initialize_cvrp_online_pso,
    run_cvrp_online_pso_phase,
    summarize_cvrp_online_pso_state,
)
from experiments.protocols.cvrp_pso import CVRPPSOProtocol, MAIN11_R8_PROTOCOL
from experiments.routing_online_core import (
    _append_history, _budget_state, _candidate_row, _clean_selected,
    _decision_line, _propose, _realized_branch_width, _select_candidate, phase_seed, score_from_start,
)


CVRP_PSO_TASK = (
    "Tune a fixed CVRP PSO-2opt solver. The solver represents each particle as "
    "a customer permutation, decodes routes by capacity, updates with inertia, "
    "personal-best and global-best swap moves, then optionally applies bounded "
    "local search. Minimize route cost."
)


def _timed_pso_probe(*args, **kwargs):
    """Measure solver work separately from the planning that can overlap it."""
    started = time.perf_counter()
    child, metrics = run_cvrp_online_pso_phase(*args, **kwargs)
    return child, metrics, started, time.perf_counter()


def _propose_with_anchor(*, probe_args, probe_kwargs, overlap_anchor, **kwargs):
    """Run the unchanged parent during planning; charge its probe exactly once."""
    if not overlap_anchor:
        started = time.perf_counter()
        proposals = _propose(**kwargs)
        return proposals, time.perf_counter() - started, None, 0.0
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_timed_pso_probe, *probe_args, **probe_kwargs)
        started = time.perf_counter()
        proposals = _propose(**kwargs)
        finished = time.perf_counter()
        anchor = future.result()
    anchor_index = next((index for index, proposal in enumerate(proposals)
                         if proposal.get("purpose") == "parent_anchor"
                         and proposal["config"] == kwargs["current_config"]), None)
    if anchor_index is None:
        raise RuntimeError("Overlapped execution requires the declared incumbent anchor")
    overlap_s = max(0.0, min(finished, anchor[3]) - max(started, anchor[2]))
    return proposals, finished - started, (anchor_index, anchor), overlap_s


def run_cvrp_pso_instance(
    *,
    controller,
    method_name: str,
    benchmark: Benchmark,
    instance_name: str,
    instance,
    instance_index: int,
    seed: int,
    protocol: CVRPPSOProtocol = MAIN11_R8_PROTOCOL,
    overlap_anchor: bool = False,
) -> dict:
    run_started = time.perf_counter()
    initialization_started = time.perf_counter()
    current_config = dict(benchmark.default_config)
    state = initialize_cvrp_online_pso(
        instance,
        current_config,
        seed=seed,
        intensifier=protocol.pso_intensifier,
        intensifier_bootstrap_iterations=(
            protocol.pso_intensifier_bootstrap_iterations
        ),
    )
    initialization_elapsed_s = time.perf_counter() - initialization_started
    evaluation_root_state = state.clone()
    best_observed_state = state.clone()
    best_observed_config = dict(current_config)
    best_observed_decision = -1
    history = []
    selection_rng = random.Random(seed)
    decision_summaries = []
    purchased_evaluations = int(state.evaluations)
    purchased_intensifier_iterations = int(state.intensifier_iterations)
    selection_scale = float(state.initial_best_cost)
    controller_decision_elapsed_s = 0.0
    solver_probe_elapsed_s = 0.0
    solver_commit_elapsed_s = 0.0
    controller_anchor_overlap_s = 0.0

    for decision in range(protocol.decisions):
        decision_started = time.perf_counter()
        decision_probe_elapsed_s = 0.0
        parent_state = (
            state.clone()
            if protocol.carry_solver_state
            else evaluation_root_state.clone()
        )
        parent_config = dict(current_config)
        prompt_state = cvrp_pso_prompt_state(
            instance,
            instance_name,
            parent_state,
            instance_index,
            decision,
        )
        prompt_state["evaluation_parent_protocol"] = (
            protocol.evaluation_state_protocol
        )
        budget_state = _budget_state(protocol, decision, purchased_evaluations)
        budget_state["phase_evaluations"] = protocol.probe_evaluations
        budget_state["selected_commit_evaluations"] = (
            protocol.selected_commit_evaluations
        )
        probe_intensifier_iterations = int(round(
            protocol.pso_intensifier_ratio * protocol.probe_evaluations
        ))
        commit_intensifier_iterations = int(round(
            protocol.pso_intensifier_ratio
            * protocol.selected_commit_evaluations
        ))
        budget_state["planned_intensifier_iterations"] = (
            probe_intensifier_iterations
        )
        budget_state["planned_commit_intensifier_iterations"] = commit_intensifier_iterations
        probe_seed = phase_seed(seed, decision)
        # The winner continues with a fresh stream, outside the candidate offsets.
        commit_seed = probe_seed + 97
        proposals, decision_controller_elapsed_s, anchor_probe, overlap_s = _propose_with_anchor(
            probe_args=(instance, parent_state, dict(current_config)),
            probe_kwargs={
                "phase_evaluations": protocol.probe_evaluations,
                "seed": probe_seed,
                "intensifier_iterations": probe_intensifier_iterations,
            },
            overlap_anchor=(
                overlap_anchor and protocol.pso_common_random_numbers
                and protocol.pso_include_parent_anchor and protocol.branch_width > 1
            ),
            controller=controller,
            history=history,
            batch_size=protocol.branch_width,
            state=prompt_state,
            current_config=current_config,
            config_space=benchmark.config_space,
            budget_state=budget_state,
            task_description=CVRP_PSO_TASK,
            benchmark=benchmark,
            parent_config=parent_config,
            include_parent_anchor=(
                protocol.pso_include_parent_anchor
                and protocol.branch_width > 1
                and not method_name.startswith("ruler_cvrp_pso")
            ),
        )
        controller_decision_elapsed_s += decision_controller_elapsed_s
        controller_anchor_overlap_s += overlap_s
        if len(proposals) != protocol.branch_width:
            raise RuntimeError(
                f"{method_name} returned {len(proposals)} configurations; "
                f"expected {protocol.branch_width}"
            )
        candidates = []
        for candidate_id, proposal in enumerate(proposals):
            evaluation_parent = parent_state
            trial_seed = probe_seed if protocol.pso_common_random_numbers else probe_seed + candidate_id
            if anchor_probe is not None and candidate_id == anchor_probe[0]:
                child_state, phase_metrics, probe_started, probe_finished = anchor_probe[1]
            else:
                child_state, phase_metrics, probe_started, probe_finished = _timed_pso_probe(
                    instance,
                    evaluation_parent,
                    proposal["config"],
                    phase_evaluations=protocol.probe_evaluations,
                    seed=trial_seed,
                    intensifier_iterations=probe_intensifier_iterations,
                )
            candidate_probe_elapsed_s = probe_finished - probe_started
            decision_probe_elapsed_s += candidate_probe_elapsed_s
            solver_probe_elapsed_s += candidate_probe_elapsed_s
            candidate_score = score_from_start(child_state.global_best_cost, selection_scale)
            purchased_evaluations += max(
                0, int(child_state.evaluations - evaluation_parent.evaluations)
            )
            purchased_intensifier_iterations += max(
                0,
                int(
                    child_state.intensifier_iterations
                    - evaluation_parent.intensifier_iterations
                ),
            )
            candidate = _candidate_row(
                decision,
                candidate_id,
                parent_config,
                proposal,
                candidate_score,
                prompt_phase_metrics(phase_metrics),
                cvrp_pso_prompt_state(instance, instance_name, child_state, instance_index, decision + 1),
                child_state,
                context={
                    "domain": "cvrp_pso",
                    "problem": "CVRP",
                    "algorithm": "pso_2opt",
                    "instance": instance_name,
                    "instance_index": int(instance_index),
                },
            )
            candidate["state_before"] = deepcopy(prompt_state)
            candidate["evaluation_parent"] = {
                "protocol": protocol.evaluation_state_protocol,
                "evaluations": int(evaluation_parent.evaluations),
                "best_objective": float(evaluation_parent.global_best_cost),
                "phase_seed": trial_seed,
            }
            candidates.append(candidate)
        _attach_pso_anchor_responses(
            candidates,
            common_random_numbers=protocol.pso_common_random_numbers,
        )
        selected = _select_candidate(
            candidates,
            tie_break_mode="pso_probe_commit",
            rng=selection_rng,
        )
        _append_history(history, candidates, selected)
        commit_started = time.perf_counter()
        commit_state, commit_metrics = run_cvrp_online_pso_phase(
            instance,
            selected["_state"],
            selected["config"],
            phase_evaluations=protocol.selected_commit_evaluations,
            seed=commit_seed,
            intensifier_iterations=commit_intensifier_iterations,
        )
        decision_commit_elapsed_s = time.perf_counter() - commit_started
        solver_commit_elapsed_s += decision_commit_elapsed_s
        purchased_evaluations += max(
            0,
            int(commit_state.evaluations - selected["_state"].evaluations),
        )
        purchased_intensifier_iterations += max(
            0,
            int(
                commit_state.intensifier_iterations
                - selected["_state"].intensifier_iterations
            ),
        )
        commit_score = score_from_start(commit_state.global_best_cost, selection_scale)
        committed = _candidate_row(
            decision,
            selected["candidate_id"],
            parent_config,
            {
                **selected["proposal"],
                "config": dict(selected["config"]),
                "allocation_role": "selected_state_commit",
                "proposal_origin": "fixed_commit_scheduler",
            },
            commit_score,
            prompt_phase_metrics(commit_metrics),
            cvrp_pso_prompt_state(
                instance,
                instance_name,
                commit_state,
                instance_index,
                decision + 1,
            ),
            commit_state,
            context=dict(selected.get("context") or {}),
        )
        commit_summary = {
            "probe_candidate_id": int(selected["candidate_id"]),
            "probe_best_cost": int(selected["_state"].global_best_cost),
            "committed_best_cost": int(commit_state.global_best_cost),
            "commit_best_cost_delta": int(
                selected["_state"].global_best_cost
                - commit_state.global_best_cost
            ),
            "probe_evaluations": int(protocol.probe_evaluations),
            "commit_evaluations": int(protocol.selected_commit_evaluations),
            "commit_seed": commit_seed,
            "commit_phase_metrics": prompt_phase_metrics(commit_metrics),
        }
        for history_row in reversed(history):
            if (
                history_row.get("decision") == decision
                and history_row.get("selected")
            ):
                history_row["selected_state_commit"] = commit_summary
                break
        incumbent_score = score_from_start(state.global_best_cost, selection_scale)
        state, current_config, selected_summary = _advance_selected_pso_state(
            committed,
            incumbent_score,
        )
        if best_observed_decision < 0 or state.global_best_cost < best_observed_state.global_best_cost:
            best_observed_state = state.clone()
            best_observed_config = dict(current_config)
            best_observed_decision = decision
        selected_summary["evaluation_state_protocol"] = (
            protocol.evaluation_state_protocol
        )
        selected_summary["accepted_as_next_parent"] = bool(
            protocol.carry_solver_state
        )
        selected_summary["selected_as_next_controller_reference"] = True
        selected_summary["selected_state_commit"] = commit_summary
        selected_summary["wall_time_breakdown"] = {
            "controller_s": float(decision_controller_elapsed_s),
            "solver_probes_s": float(decision_probe_elapsed_s),
            "solver_selected_commit_s": float(decision_commit_elapsed_s),
            "controller_anchor_overlap_s": float(overlap_s),
            "round_total_s": float(time.perf_counter() - decision_started),
        }
        decision_summaries.append(selected_summary)
        print(_decision_line(decision, committed, "best_cost_delta", state.global_best_cost))

    if not protocol.carry_solver_state:
        state = best_observed_state
        current_config = best_observed_config
    final_state = summarize_cvrp_online_pso_state(instance, state)
    final_rule_state = cvrp_pso_prompt_state(
        instance, instance_name, state, instance_index, protocol.decisions
    )
    final_rule_state["evaluation_parent_protocol"] = protocol.evaluation_state_protocol
    terminal_memory_started = time.perf_counter()
    if hasattr(controller, "observe_instance"):
        controller.observe_instance(
            history=history,
            state=final_rule_state,
            task_description=CVRP_PSO_TASK,
            config_space=benchmark.config_space,
        )
    terminal_memory_elapsed_s = time.perf_counter() - terminal_memory_started
    solution_validation = _validate_solution(instance, state)
    probe_iterations = max(0, purchased_evaluations - state.evaluations)
    width = _realized_branch_width(history) or protocol.branch_width
    score = score_from_start(state.global_best_cost, selection_scale)
    record = {
        **protocol.metadata(),
        "domain": "cvrp_pso",
        "method": method_name,
        "instance": instance_name,
        "seed": int(seed),
        "branch_width": width,
        "multiple_candidates": width > 1,
        "selection_objective": "minimum_observed_incumbent",
        "score": score,
        "score_selected": score,
        "initial_objective": selection_scale,
        "best_objective": float(state.global_best_cost),
        "improvement_ratio": final_state["improvement_ratio"],
        "selected_iterations": int(state.evaluations),
        "purchased_iterations": int(purchased_evaluations),
        "probe_iterations": int(probe_iterations),
        "probe_overhead_ratio": probe_iterations / max(1, state.evaluations),
        "candidate_evaluations": len(history),
        "final_config": current_config,
        "final_state": final_state,
        "decision_summaries": decision_summaries,
        "history": history,
    }
    record["anchor_execution"] = (
        "overlapped_with_controller" if controller_anchor_overlap_s > 0 else "serial"
    )
    record["best_observed_decision"] = int(best_observed_decision)
    record["purchased_intensifier_iterations"] = int(purchased_intensifier_iterations)
    record["best_routes"] = [list(route) for route in state.global_best_routes]
    record["solution_validation"] = solution_validation
    measured_total_s = time.perf_counter() - run_started
    measured_components_s = (
        initialization_elapsed_s
        + controller_decision_elapsed_s
        + solver_probe_elapsed_s
        + solver_commit_elapsed_s
        + terminal_memory_elapsed_s
        - controller_anchor_overlap_s
    )
    record["wall_time_breakdown"] = {
        "initialization_s": float(initialization_elapsed_s),
        "controller_decisions_s": float(controller_decision_elapsed_s),
        "solver_probes_s": float(solver_probe_elapsed_s),
        "solver_selected_commits_s": float(solver_commit_elapsed_s),
        "terminal_memory_summary_s": float(terminal_memory_elapsed_s),
        "controller_anchor_overlap_s": float(controller_anchor_overlap_s),
        "measured_components_s": float(measured_components_s),
        "unattributed_runner_s": float(max(0.0, measured_total_s - measured_components_s)),
        "instance_run_s": float(measured_total_s),
    }
    return record


def _advance_selected_pso_state(selected, incumbent_score: float):
    """Continue the chosen swarm even when its archived best is unchanged."""
    selected_score = float(selected["candidate_score"])
    summary = _clean_selected(selected)
    summary["evaluation_state_protocol"] = "paired_probe_then_selected_state_commit"
    summary["accepted_as_incumbent"] = bool(
        selected_score > round(float(incumbent_score), 10) + 1e-10
    )
    summary["selected_state_advanced"] = True
    summary["incumbent_score_before"] = float(incumbent_score)
    summary["incumbent_score_after"] = float(selected_score)
    return selected["_state"], dict(selected["config"]), summary


def _validate_solution(instance, state) -> dict:
    routes = [list(route) for route in state.global_best_routes if route]
    return _validate_routes(instance, routes, int(state.global_best_cost))


def _validate_routes(instance, routes: list[list[int]], stored_cost: int) -> dict:
    customers = [node for route in routes for node in route]
    expected = [
        node for node in range(instance.dimension)
        if node != instance.depot_index
    ]
    loads = route_loads(instance, routes)
    matrix = instance.distance_matrix
    depot = int(instance.depot_index)
    recomputed_cost = 0
    for route in routes:
        recomputed_cost += int(matrix[depot][route[0]])
        recomputed_cost += sum(
            int(matrix[left][right])
            for left, right in zip(route, route[1:])
        )
        recomputed_cost += int(matrix[route[-1]][depot])
    checks = {
        "all_customers_exactly_once": (
            sorted(customers) == expected and len(customers) == len(set(customers))
        ),
        "capacity_feasible": all(load <= instance.capacity for load in loads),
        "cost_matches_recomputation": int(recomputed_cost) == int(stored_cost),
        "fleet_feasible": bool(
            instance.name.upper().startswith("X-")
            or instance.declared_vehicles is None
            or len(routes) <= instance.declared_vehicles
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(
            f"invalid final CVRP solution for {instance.name}: {checks}, "
            f"stored={stored_cost}, recomputed={recomputed_cost}"
        )
    return {
        "valid": True,
        **checks,
        "distance_metric": "CVRPLIB_EUC_2D_nearest_integer",
        "recomputed_cost": int(recomputed_cost),
        "route_count": len(routes),
        "nominal_k_from_instance_name": instance.declared_vehicles,
        "fleet_semantics": (
            "minimum_capacity_bound"
            if instance.name.upper().startswith("X-")
            else "maximum_available_vehicles"
        ),
        "max_route_load": max(loads, default=0),
        "capacity": int(instance.capacity),
        "customer_count": len(customers),
    }


def cvrp_pso_prompt_state(instance, instance_name: str, state, instance_index: int, decision: int) -> dict:
    out = summarize_cvrp_online_pso_state(instance, state)
    total_demand = sum(
        int(instance.demands[node])
        for node in range(instance.dimension)
        if node != instance.depot_index
    )
    minimum_capacity_routes = (
        total_demand + int(instance.capacity) - 1
    ) // int(instance.capacity)
    out.update({
        "domain": "cvrp_pso",
        "problem": "CVRP",
        "solver": "pso_2opt",
        "config_profile": "cvrp_pso_incumbent_ils",
        "instance": instance_name,
        "instance_index": int(instance_index),
        "dimension": int(instance.dimension),
        "customer_count": int(instance.customer_count),
        "capacity": int(instance.capacity),
        "declared_vehicles": instance.declared_vehicles,
        "nominal_vehicles_from_name": instance.declared_vehicles,
        "minimum_capacity_routes": int(minimum_capacity_routes),
        "mean_capacity_fraction": float(
            total_demand
            / max(1, instance.customer_count * int(instance.capacity))
        ),
        "decision": int(decision),
        "objective": "minimize route cost",
    })
    return out


def prompt_phase_metrics(metrics: dict) -> dict:
    fields = (
        "phase_evaluations",
        "particle_updates",
        "resize_evaluations",
        "particle_count_requested",
        "particle_count_effective",
        "best_objective_delta",
        "best_cost_delta",
        "best_cost_delta_ratio",
        "paired_best_cost_delta",
        "paired_best_cost_delta_ratio",
        "paired_personal_best_mean_gap_delta",
        "paired_outcome",
        "paired_reference_candidate_id",
        "paired_common_random_numbers",
        "paired_randomization_protocol",
        "best_improvements",
        "recent_improvement_rate",
        "personal_best_improvements",
        "personal_best_improvement_rate",
        "stagnation_fraction",
        "local_search_applications",
        "local_search_application_rate",
        "local_search_improvements",
        "local_search_success_rate",
        "local_search_cost_gain",
        "local_search_mean_gain_ratio",
        "intensifier",
        "intensifier_iterations",
        "ils_history_length_effective",
        "ils_no_improvement_horizon",
        "intensifier_to_history_ratio",
        "intensifier_to_no_improvement_horizon_ratio",
        "intensifier_applications",
        "intensifier_start_mode",
        "intensifier_effective_start_mode",
        "intensifier_start_mode_fallback",
        "intensifier_incumbent_applications",
        "intensifier_restart_applications",
        "intensifier_cost_gain",
        "intensifier_gain_ratio",
        "intensifier_runtime_ms",
        "mean_velocity_length",
        "mean_velocity_length_ratio",
        "zero_velocity_fraction",
        "unique_position_ratio",
        "unique_personal_best_ratio",
        "personal_best_mean_gap_ratio",
        "personal_best_mean_gap_delta",
        "route_count_delta",
    )
    return {name: metrics[name] for name in fields if name in metrics}


def _attach_pso_anchor_responses(
    candidates: list[dict],
    *,
    common_random_numbers: bool,
) -> None:
    """Attach child-versus-anchor effects for attributable rule evidence."""

    anchor = next(
        (
            row
            for row in candidates
            if str((row.get("proposal") or {}).get("purpose") or "")
            == "parent_anchor"
        ),
        None,
    )
    if anchor is None:
        return
    anchor_state = anchor.get("state_after") or {}
    anchor_metrics = anchor.get("phase_metrics") or {}
    anchor_best = anchor_state.get("best_cost")
    if anchor_best is None:
        return
    anchor_best = float(anchor_best)
    anchor_population_delta = float(
        anchor_metrics.get("personal_best_mean_gap_delta", 0.0) or 0.0
    )
    parent_best = anchor_best + float(anchor_metrics.get("best_cost_delta", 0.0) or 0.0)
    scale = max(1.0, parent_best)
    anchor_id = int(anchor.get("candidate_id", -1))

    for row in candidates:
        state_after = row.get("state_after") or {}
        best_cost = state_after.get("best_cost")
        if best_cost is None:
            continue
        paired_delta = anchor_best - float(best_cost)
        if paired_delta > 1e-9:
            outcome = "better"
        elif paired_delta < -1e-9:
            outcome = "worse"
        else:
            outcome = "tied"
        metrics = row.setdefault("phase_metrics", {})
        population_delta = float(
            metrics.get("personal_best_mean_gap_delta", 0.0) or 0.0
        )
        metrics.update({
            "paired_best_cost_delta": float(paired_delta),
            "paired_best_cost_delta_ratio": float(paired_delta / scale),
            "paired_personal_best_mean_gap_delta": float(
                population_delta - anchor_population_delta
            ),
            "paired_outcome": outcome,
            "paired_reference_candidate_id": anchor_id,
            "paired_common_random_numbers": bool(common_random_numbers),
            "paired_randomization_protocol": (
                "matched_phase_seed"
                if common_random_numbers
                else "candidate_specific_phase_seed"
            ),
        })


def _attach_posthoc_reference(record: dict, reference: float) -> None:
    scale = max(1.0, abs(float(reference)))
    gap = (float(record["best_objective"]) - float(reference)) / scale
    record["selection_score"] = float(record.get("score", 0.0))
    record["reference"] = float(reference)
    record["relative_gap"] = float(gap)
    record["opt_gap_pct"] = float(100.0 * gap)
    record["posthoc_reference_kind"] = "official_cvrplib_bks"
    record["score"] = -gap
    final_state = record.get("final_state")
    if isinstance(final_state, dict):
        final_state["relative_gap"] = float(gap)
        final_state["opt_gap_pct"] = float(100.0 * gap)


def prepare_controller(
    controller,
    instance_name: str,
    instance,
    instance_index: int,
    *,
    config_profile: str,
):
    if not hasattr(controller, "prepare_for_state"):
        return None
    return controller.prepare_for_state({
        "domain": "cvrp_pso",
        "problem": "CVRP",
        "solver": "pso_2opt",
        "config_profile": str(config_profile),
        "instance": instance_name,
        "instance_index": int(instance_index),
        "dimension": int(instance.dimension),
        "customer_count": int(instance.customer_count),
        "capacity": int(instance.capacity),
        "declared_vehicles": instance.declared_vehicles,
        "decision": 0,
        "objective": "minimize route cost",
    })


def controller_seed(seed: int, instance_idx: int, scope: str) -> int:
    if scope == "method":
        return seed * 10000 + 8000
    if scope == "domain":
        return seed * 10000 + 8100
    return seed * 10000 + 8100 + instance_idx
