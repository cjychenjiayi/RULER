"""TSP-only cumulative online-GA state transition and record construction."""
from __future__ import annotations

from copy import deepcopy
import time
from typing import Any

from experiments.routing_online_core import (
    _append_history,
    _budget_state,
    _candidate_row,
    _clean_selected,
    _decision_line,
    _propose,
    _select_candidate,
    median_responses,
    phase_seed,
    score_from_start,
)
from ruler_core.solvers.ga import (
    initialize_tsp_online_ga,
    run_tsp_online_ga_phase,
    summarize_tsp_online_ga_state,
)


TSP_GA_TASK = (
    "Tune a TSP permutation population GA with crossover, mutation, immigrants, "
    "elitism, and fixed exhaustive 2-opt. The evaluation_parent_protocol specifies "
    "whether trials start from the selected child or the fixed initialized root."
)


def _evaluation_config(config, protocol):
    evaluated = dict(config)
    evaluated.update({
        "population_size": 80.0,
        "offspring_count": 80.0,
        "local_search_rate": 1.0,
        "tournament_size": 5.0,
        "crossover_mode": "order",
        "mutation_mode": "inversion",
    })
    evaluated["tsp_initialization_profile"] = protocol.tsp_initialization_profile
    evaluated["local_search_mode"] = protocol.tsp_local_search_backend
    return evaluated


def _attach_batch_responses(candidates):
    lengths = [float((row.get("state_after") or {})["best_length"]) for row in candidates]
    for row, (delta, ratio) in zip(candidates, median_responses(lengths)):
        row.setdefault("phase_metrics", {}).update({
            "paired_best_length_delta": delta,
            "paired_best_length_delta_ratio": ratio,
            "paired_outcome": "better" if delta > 1e-9 else "worse" if delta < -1e-9 else "tied",
            "paired_reference": "same_parent_same_rng_batch_median",
            "paired_common_random_numbers": True,
            "paired_randomization_protocol": "matched_phase_seed",
        })


def prepare_controller(controller, *, instance_name, instance, protocol):
    if not hasattr(controller, "prepare_for_state"):
        return None
    return controller.prepare_for_state({
        "domain": "tsp",
        "problem": "TSP",
        "solver": "population_ga",
        "instance": instance_name,
        "dimension": int(instance.dimension),
        "decision": 0,
        "objective": "minimize tour length",
        "tsp_action_profile": protocol.tsp_action_profile,
        "evaluation_parent_protocol": protocol.evaluation_state_protocol,
    })


def run_tsp_ga_cumulative_instance(
    *, controller, method_name, benchmark, instance_name, instance,
    known_optimum, seed, protocol,
) -> dict[str, Any]:
    instance_started = time.perf_counter()
    current_config = dict(benchmark.default_config)
    state = initialize_tsp_online_ga(
        instance,
        _evaluation_config(current_config, protocol),
        seed=seed,
    )
    initial_objective = float(state.initial_best_length)
    evaluation_root_state = state.clone()
    best_observed_state = state.clone()
    best_observed_config = dict(current_config)
    best_observed_decision = -1
    history: list[dict[str, Any]] = []
    decisions = []
    purchased = int(state.evaluations)
    wall_time_trace: list[dict[str, float | int]] = []

    for decision in range(protocol.decisions):
        decision_started = time.perf_counter()
        parent_state = (
            state.clone()
            if protocol.carry_solver_state
            else evaluation_root_state.clone()
        )
        parent_config = dict(current_config)
        parent_evaluations = int(parent_state.evaluations)
        features = summarize_tsp_online_ga_state(parent_state, reference_length=None)
        features.update({
            "domain": "tsp",
            "problem": "TSP",
            "solver": "population_ga",
            "instance": instance_name,
            "dimension": int(instance.dimension),
            "decision": decision,
            "objective": "minimize tour length",
            "fixed_local_search_backend": protocol.tsp_local_search_backend,
            "tsp_action_profile": protocol.tsp_action_profile,
            "evaluation_parent_protocol": protocol.evaluation_state_protocol,
        })
        budget = _budget_state(protocol, decision, purchased)
        budget["phase_evaluations"] = protocol.phase_evaluations
        proposals = _propose(
            controller=controller,
            history=history,
            batch_size=protocol.branch_width,
            state=features,
            current_config=current_config,
            config_space=benchmark.config_space,
            budget_state=budget,
            task_description=TSP_GA_TASK,
            benchmark=benchmark,
            parent_config=parent_config,
            include_parent_anchor=False,
        )
        if len(proposals) != protocol.branch_width:
            raise RuntimeError(
                f"{method_name} returned {len(proposals)} configurations; "
                f"expected {protocol.branch_width}"
            )

        trial_seed = phase_seed(seed, decision)
        candidates = []
        for candidate_id, proposal in enumerate(proposals):
            child, metrics = run_tsp_online_ga_phase(
                instance,
                parent_state,
                _evaluation_config(proposal["config"], protocol),
                phase_evaluations=protocol.phase_evaluations,
                seed=trial_seed,
            )
            purchased += int(child.evaluations - parent_state.evaluations)
            candidate = _candidate_row(
                decision,
                candidate_id,
                parent_config,
                proposal,
                score_from_start(child.best_length, initial_objective),
                metrics,
                summarize_tsp_online_ga_state(child, reference_length=None),
                child,
                context={
                    "domain": "tsp",
                    "instance": instance_name,
                    "problem": "TSP",
                    "dimension": int(instance.dimension),
                },
            )
            candidate["state_before"] = deepcopy(features)
            candidate["evaluation_parent"] = {
                "protocol": protocol.evaluation_state_protocol,
                "evaluations": parent_evaluations,
                "best_objective": float(parent_state.best_length),
                "phase_seed": trial_seed,
            }
            candidates.append(candidate)

        _attach_batch_responses(candidates)
        selected = _select_candidate(candidates, tie_break_mode="legacy")
        _append_history(history, candidates, selected)
        state = selected["_state"]
        current_config = dict(selected["config"])
        if best_observed_decision < 0 or state.best_length < best_observed_state.best_length:
            best_observed_state = state.clone()
            best_observed_config = dict(current_config)
            best_observed_decision = decision
        summary = _clean_selected(selected)
        summary.update({
            "evaluation_state_protocol": protocol.evaluation_state_protocol,
            "accepted_as_next_parent": bool(protocol.carry_solver_state),
            "selected_as_next_controller_reference": True,
            "parent_evaluations": parent_evaluations,
            "child_evaluations": int(state.evaluations),
            "wall_time_decision_s": float(time.perf_counter() - decision_started),
            "wall_time_completed_s": float(time.perf_counter() - instance_started),
        })
        decisions.append(summary)
        wall_time_trace.append({
            "decision": int(decision),
            "elapsed_s": float(time.perf_counter() - instance_started),
            "round_selected_objective": float(state.best_length),
            "best_objective": float(best_observed_state.best_length),
        })
        print(_decision_line(decision, selected, "best_objective_delta", state.best_length), flush=True)

    if not protocol.carry_solver_state:
        state = best_observed_state
        current_config = best_observed_config
    final_state = summarize_tsp_online_ga_state(state, reference_length=None)
    rule_state = dict(final_state)
    rule_state.update({
        "domain": "tsp",
        "problem": "TSP",
        "solver": "population_ga",
        "instance": instance_name,
        "dimension": int(instance.dimension),
        "decision": protocol.decisions,
        "objective": "minimize tour length",
        "fixed_local_search_backend": protocol.tsp_local_search_backend,
        "tsp_action_profile": protocol.tsp_action_profile,
        "evaluation_parent_protocol": protocol.evaluation_state_protocol,
    })
    if hasattr(controller, "observe_instance"):
        controller.observe_instance(
            history=history,
            state=rule_state,
            task_description=TSP_GA_TASK,
            config_space=benchmark.config_space,
        )

    selected_evaluations = int(state.evaluations)
    if purchased != protocol.purchased_evaluations:
        raise AssertionError(f"purchased={purchased}, expected={protocol.purchased_evaluations}")
    if selected_evaluations != protocol.selected_evaluations:
        raise AssertionError(
            f"selected={selected_evaluations}, expected={protocol.selected_evaluations}"
        )
    reference = float(known_optimum)
    objective = float(state.best_length)
    score = score_from_start(objective, initial_objective)
    return {
        "method": method_name,
        "domain": "tsp",
        "instance": instance_name,
        "seed": int(seed),
        "protocol_label": protocol.protocol_label,
        "controller_scope": protocol.controller_scope,
        "rule_memory_protocol": "inherited_domain_scope" if protocol.controller_scope == "domain" else "instance_scope",
        "reference_blind_planning": True,
        "planner_reference_visibility": "hidden_posthoc_only",
        "known_reference_usage": "posthoc_reporting_only",
        "reference_objective": reference,
        "best_tour": list(state.best_tour),
        "relative_gap": (objective - reference) / reference,
        "selection_objective": "minimum_observed_incumbent",
        "evaluation_state_protocol": protocol.evaluation_state_protocol,
        "paired_branch_rng": True,
        "branch_width": protocol.branch_width,
        "score": float(score),
        "score_selected": float(score),
        "initial_objective": initial_objective,
        "best_objective": objective,
        "improvement_ratio": (initial_objective - objective) / max(1.0, initial_objective),
        "selected_iterations": selected_evaluations,
        "purchased_iterations": purchased,
        "probe_iterations": purchased - selected_evaluations,
        "best_observed_decision": int(best_observed_decision),
        "final_config": deepcopy(current_config),
        "final_state": final_state,
        "decision_summaries": decisions,
        "wall_time_trace": wall_time_trace,
        "history": history,
    }


__all__ = ["prepare_controller", "run_tsp_ga_cumulative_instance"]
