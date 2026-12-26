"""Cumulative, common-random-number execution for TSP simulated annealing."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import time
from typing import Any

from experiments.protocols.tsp_sa import TSPSAProtocol
from experiments.routing_online_core import (
    _append_history, _candidate_row, _clean_selected, _decision_line,
    median_responses, phase_seed, score_from_start,
)
from experiments.sa_common import sa_proposals, sa_record
from ruler_core.solvers.sa import (
    initialize_tsp_online_sa,
    run_tsp_online_phase,
    summarize_tsp_online_state,
)


TSP_SA_TASK = (
    "Control a TSP simulated annealer with a fixed nearest-neighbour "
    "initial tour and fixed size-adaptive nearest-neighbour move proposals. Select "
    "temperature, cooling, reheating, and move mixture from reference-free trajectory "
    "responses. Minimize tour length."
)


@dataclass(frozen=True)
class TSPSARunContext:
    controller: Any
    method: str
    benchmark: Any
    instance_name: str
    known_optimum: float
    seed: int
    case_index: int
    protocol: TSPSAProtocol

    @property
    def instance(self):
        return self.benchmark.instances[self.instance_name]


def prepare_controller(controller, context: TSPSARunContext):
    if not hasattr(controller, "prepare_for_state"):
        return None
    return controller.prepare_for_state(_state_features(context, None, 0))


def run_tsp_sa_instance(context: TSPSARunContext) -> dict[str, Any]:
    run_started = time.perf_counter()
    protocol = context.protocol
    instance = context.instance
    current_config = dict(context.benchmark.default_config)
    initialization_started = time.perf_counter()
    state = initialize_tsp_online_sa(
        instance,
        _evaluation_config(current_config, protocol, instance.dimension),
        seed=context.seed,
    )
    initialization_s = time.perf_counter() - initialization_started
    evaluation_root_state = state.clone()
    best_observed_state = state.clone()
    best_observed_config = dict(current_config)
    best_observed_decision = -1
    proposal_s = 0.0
    solver_s = 0.0
    initial = float(state.initial_length)
    phase_iterations = protocol.phase_iterations(instance.dimension)
    horizon = phase_iterations * protocol.decisions
    history: list[dict[str, Any]] = []
    decisions = []
    purchased = 0

    for decision in range(protocol.decisions):
        parent = (
            state.clone()
            if protocol.carry_solver_state
            else evaluation_root_state.clone()
        )
        parent_config = dict(current_config)
        trial_seed = phase_seed(context.seed, decision)
        features = _state_features(context, parent, decision)
        proposal_started = time.perf_counter()
        proposals = sa_proposals(
            controller=context.controller,
            history=history,
            batch_size=protocol.branch_width,
            state=features,
            current_config=current_config,
            config_space=context.benchmark.config_space,
            budget_state={
                "decision": decision,
                "remaining_decisions": protocol.decisions - decision,
                "phase_iterations": phase_iterations,
                "moves_per_node": protocol.moves_per_node_per_round,
                "purchased_iterations_so_far": purchased,
            },
            task_description=TSP_SA_TASK,
            method_name=context.method,
            benchmark=context.benchmark,
            parent_config=parent_config,
        )
        proposal_s += time.perf_counter() - proposal_started
        if len(proposals) != protocol.branch_width:
            raise RuntimeError(f"{context.method} returned {len(proposals)} proposals; expected {protocol.branch_width}")
        candidates = []
        for candidate_id, proposal in enumerate(proposals):
            solver_started = time.perf_counter()
            child, metrics = run_tsp_online_phase(
                instance,
                parent,
                _evaluation_config(proposal["config"], protocol, instance.dimension),
                phase_iterations=phase_iterations,
                seed=trial_seed,
                schedule_mode=protocol.schedule_mode,
                reheat_horizon_iterations=horizon,
            )
            solver_s += time.perf_counter() - solver_started
            purchased += phase_iterations
            candidate = _candidate_row(
                decision,
                candidate_id,
                parent_config,
                proposal,
                score_from_start(child.best_length, initial),
                metrics,
                summarize_tsp_online_state(child, reference_length=None),
                child,
                context={
                    "domain": "tsp",
                    "solver": "simulated_annealing",
                    "dimension": int(instance.dimension),
                    "case_context": f"tsp-sa-{context.case_index}",
                },
            )
            candidate["state_before"] = deepcopy(features)
            candidate["evaluation_parent"] = {
                "protocol": protocol.evaluation_state_protocol,
                "iterations": int(parent.iterations),
                "best_objective": float(parent.best_length),
                "phase_seed": trial_seed,
            }
            candidates.append(candidate)
        _attach_paired_responses(candidates, "best_length")
        selected = min(
            candidates,
            key=lambda row: (
                row["state_after"]["best_length"],
                row["state_after"]["current_length"],
                row["candidate_id"],
            ),
        )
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
            "parent_iterations": int(parent.iterations),
            "child_iterations": int(state.iterations),
        })
        decisions.append(summary)
        print(_decision_line(decision, selected, "best_length_delta", state.best_length), flush=True)

    if not protocol.carry_solver_state:
        state = best_observed_state
        current_config = best_observed_config
    terminal_started = time.perf_counter()
    rule_state = _state_features(context, state, protocol.decisions)
    if hasattr(context.controller, "observe_instance"):
        context.controller.observe_instance(
            history=history,
            state=rule_state,
            task_description=TSP_SA_TASK,
            config_space=context.benchmark.config_space,
        )
    terminal_update_s = time.perf_counter() - terminal_started
    record = sa_record(
        context, state, current_config, history, decisions, purchased, initial,
        float(state.best_length), domain="tsp",
        final_state=summarize_tsp_online_state(state, reference_length=None),
    )
    record["best_tour"] = list(state.best_tour)
    record["wall_time_breakdown"] = {
        "scope": "inside_run_tsp_sa_instance",
        "initialization_s": float(initialization_s),
        "controller_proposal_s": float(proposal_s),
        "solver_evaluation_s": float(solver_s),
        "terminal_controller_update_s": float(terminal_update_s),
        "total_s": float(time.perf_counter() - run_started),
    }
    record["best_observed_decision"] = int(best_observed_decision)
    return record


def _evaluation_config(config, protocol, dimension):
    return {
        **config,
        "initial_solution": protocol.initial_solution,
        "candidate_neighbor_count": protocol.candidate_neighbor_count(
            dimension
        ),
        "candidate_move_probability": protocol.candidate_move_probability(
            dimension
        ),
    }


def _state_features(context, state, decision):
    features = summarize_tsp_online_state(state, reference_length=None) if state else {}
    features.update({
        "domain": "tsp",
        "problem": "TSP",
        "solver": "simulated_annealing",
        "dimension": int(context.instance.dimension),
        "decision": int(decision),
        "case_context": f"tsp-sa-{context.case_index}",
        "initial_solution": context.protocol.initial_solution,
        "evaluation_parent_protocol": context.protocol.evaluation_state_protocol,
    })
    return features


def _attach_paired_responses(candidates, field):
    values = [float(row["state_after"][field]) for row in candidates]
    for row, (delta, ratio) in zip(candidates, median_responses(values)):
        row["phase_metrics"].update({
            "paired_best_objective_delta": delta,
            "paired_best_objective_delta_ratio": ratio,
            "paired_outcome": "better" if delta > 0 else "worse" if delta < 0 else "tied",
            "paired_common_random_numbers": True,
            "paired_randomization_protocol": "same_parent_same_phase_seed",
        })


__all__ = ["TSPSARunContext", "TSP_SA_TASK", "prepare_controller", "run_tsp_sa_instance"]
