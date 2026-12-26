"""Cumulative, common-random-number execution for CVRP simulated annealing."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import time
from typing import Any

from experiments.protocols.cvrp_sa import CVRPSAProtocol
from experiments.routing_online_core import (
    _append_history, _candidate_row, _clean_selected, _decision_line,
    median_responses, phase_seed, score_from_start,
)
from experiments.sa_common import sa_proposals, sa_record
from ruler_core.solvers.sa import initialize_cvrp_online_sa, run_cvrp_online_phase, summarize_cvrp_online_state
from ruler_core.methods.cvrp_sa_ruler_memory import MIN_TRANSFER_RESPONSE


CVRP_SA_TASK = (
    "Control a CVRP simulated annealer over a capacity-feasible giant tour "
    "with fixed nearest-neighbour move proposals and a fixed-budget incumbent ILS after "
    "each evaluated phase. Select temperature, cooling, route splitting, and move mixture "
    "from reference-free trajectory responses. Minimize route cost."
)


@dataclass(frozen=True)
class CVRPSARunContext:
    controller: Any
    method: str
    benchmark: Any
    instance_name: str
    known_optimum: float
    seed: int
    case_index: int
    protocol: CVRPSAProtocol

    @property
    def instance(self):
        return self.benchmark.instances[self.instance_name]


def prepare_controller(controller, context: CVRPSARunContext):
    if not hasattr(controller, "prepare_for_state"):
        return None
    return controller.prepare_for_state(_state_features(context, None, 0))


def run_cvrp_sa_instance(context: CVRPSARunContext) -> dict[str, Any]:
    run_started = time.perf_counter()
    protocol, instance = context.protocol, context.instance
    current_config = dict(context.benchmark.default_config)
    initialization_started = time.perf_counter()
    state = initialize_cvrp_online_sa(
        instance,
        _evaluation_config(current_config, protocol),
        seed=context.seed,
        intensifier=protocol.intensifier,
        intensifier_bootstrap_iterations=protocol.intensifier_bootstrap_iterations,
    )
    initialization_s = time.perf_counter() - initialization_started
    evaluation_root_state = state.clone()
    best_observed_state = state.clone()
    best_observed_config = dict(current_config)
    best_observed_decision = -1
    proposal_s = 0.0
    solver_s = 0.0
    initial = float(state.initial_cost)
    phase_iterations = protocol.phase_iterations(instance.customer_count)
    horizon = phase_iterations * protocol.decisions
    history: list[dict[str, Any]] = []
    decisions, purchased = [], 0
    purchased_intensifier_iterations = int(state.intensifier_iterations)
    for decision in range(protocol.decisions):
        decision_started = time.perf_counter()
        decision_solver_s = 0.0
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
                "moves_per_customer": protocol.moves_per_customer_per_round,
                "purchased_iterations_so_far": purchased,
            },
            task_description=CVRP_SA_TASK,
            method_name=context.method,
            benchmark=context.benchmark,
            parent_config=parent_config,
        )
        decision_proposal_s = time.perf_counter() - proposal_started
        proposal_s += decision_proposal_s
        if len(proposals) != protocol.branch_width:
            raise RuntimeError(f"{context.method} returned {len(proposals)} proposals; expected {protocol.branch_width}")
        candidates = []
        for candidate_id, proposal in enumerate(proposals):
            solver_started = time.perf_counter()
            child, metrics = run_cvrp_online_phase(
                instance,
                parent,
                _evaluation_config(proposal["config"], protocol),
                phase_iterations=phase_iterations,
                seed=trial_seed,
                schedule_mode=protocol.schedule_mode,
                reheat_horizon_iterations=horizon,
                intensifier_iterations=protocol.intensifier_iterations_per_lane,
            )
            candidate_solver_s = time.perf_counter() - solver_started
            decision_solver_s += candidate_solver_s
            solver_s += candidate_solver_s
            purchased += phase_iterations
            purchased_intensifier_iterations += int(
                metrics.get("intensifier_iterations", 0)
            )
            candidate = _candidate_row(
                decision,
                candidate_id,
                parent_config,
                proposal,
                score_from_start(child.best_cost, initial),
                metrics,
                summarize_cvrp_online_state(instance, child, reference_cost=None),
                child,
                context={
                    "domain": "cvrp",
                    "solver": "simulated_annealing",
                    "dimension": int(instance.dimension),
                    "customer_count": int(instance.customer_count),
                    "case_context": f"cvrp-sa-{context.case_index}",
                },
            )
            candidate["state_before"] = deepcopy(features)
            candidate["evaluation_parent"] = {
                "protocol": protocol.evaluation_state_protocol,
                "iterations": int(parent.iterations),
                "best_objective": float(parent.best_cost),
                "phase_seed": trial_seed,
            }
            candidates.append(candidate)
        _attach_paired_responses(candidates)
        selectable = _guard_memory_activations(candidates, method=context.method)
        selected = min(
            selectable,
            key=lambda row: (
                row["state_after"]["best_cost"],
                (row.get("phase_metrics") or {}).get(
                    "pre_intensifier_best_cost",
                    row["state_after"]["best_cost"],
                ),
                row["state_after"]["current_cost"],
                row["candidate_id"],
            ),
        )
        _append_history(history, candidates, selected)
        state, current_config = selected["_state"], dict(selected["config"])
        if best_observed_decision < 0 or state.best_cost < best_observed_state.best_cost:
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
            "wall_time_breakdown": {
                "controller_s": float(decision_proposal_s),
                "solver_candidates_s": float(decision_solver_s),
                "round_total_s": float(time.perf_counter() - decision_started),
            },
        })
        decisions.append(summary)
        print(_decision_line(decision, selected, "best_cost_delta", state.best_cost), flush=True)
    if not protocol.carry_solver_state:
        state = best_observed_state
        current_config = best_observed_config
    terminal_started = time.perf_counter()
    rule_state = _state_features(context, state, protocol.decisions)
    if hasattr(context.controller, "observe_instance"):
        context.controller.observe_instance(history=history, state=rule_state, task_description=CVRP_SA_TASK, config_space=context.benchmark.config_space)
    terminal_update_s = time.perf_counter() - terminal_started
    record = sa_record(
        context, state, current_config, history, decisions, purchased, initial,
        float(state.best_cost), domain="cvrp",
        final_state=summarize_cvrp_online_state(instance, state, reference_cost=None),
    )
    record["best_routes"] = [list(route) for route in state.best_routes]
    record["selected_intensifier_iterations"] = int(state.intensifier_iterations)
    record["purchased_intensifier_iterations"] = int(
        purchased_intensifier_iterations
    )
    record["wall_time_breakdown"] = {
        "scope": "inside_run_cvrp_sa_instance",
        "initialization_s": float(initialization_s),
        "controller_proposal_s": float(proposal_s),
        "solver_evaluation_s": float(solver_s),
        "terminal_controller_update_s": float(terminal_update_s),
        "total_s": float(time.perf_counter() - run_started),
    }
    record["best_observed_decision"] = int(best_observed_decision)
    return record


def _evaluation_config(config, protocol):
    return {
        **config,
        "initial_solution": protocol.initial_solution,
        "candidate_neighbor_count": protocol.candidate_neighbor_count,
        "candidate_move_probability": protocol.candidate_move_probability,
    }


def _state_features(context, state, decision):
    instance = context.instance
    features = summarize_cvrp_online_state(instance, state, reference_cost=None) if state else {}
    features.update({
        "domain": "cvrp",
        "problem": "CVRP",
        "solver": "simulated_annealing",
        "dimension": int(instance.dimension),
        "customer_count": int(instance.customer_count),
        "capacity": int(instance.capacity),
        "declared_vehicles": instance.declared_vehicles,
        "decision": int(decision),
        "case_context": f"cvrp-sa-{context.case_index}",
        "initial_solution": context.protocol.initial_solution,
        "evaluation_parent_protocol": context.protocol.evaluation_state_protocol,
    })
    return features


def _attach_paired_responses(candidates):
    values = [float(row["state_after"]["best_cost"]) for row in candidates]
    pre_values = [
        float(
            (row.get("phase_metrics") or {}).get(
                "pre_intensifier_best_cost",
                row["state_after"]["best_cost"],
            )
        )
        for row in candidates
    ]
    # ILS can make distinct SA trajectories tie. Only then consult the pre-ILS signal.
    for row, (delta, final_response), (pre_delta, pre_response) in zip(
        candidates, median_responses(values), median_responses(pre_values)
    ):
        controller_response = (
            final_response if abs(final_response) > 1e-12 else pre_response
        )
        row["phase_metrics"].update({
            "paired_best_objective_delta": delta,
            "paired_best_objective_delta_ratio": final_response,
            "paired_outcome": "better" if delta > 0 else "worse" if delta < 0 else "tied",
            "paired_pre_intensifier_best_cost_delta": pre_delta,
            "paired_pre_intensifier_best_cost_delta_ratio": pre_response,
            "controller_evidence_delta_ratio": controller_response,
            "controller_evidence_source": (
                "post_intensifier_objective"
                if abs(final_response) > 1e-12
                else "pre_intensifier_tiebreak"
            ),
            "paired_common_random_numbers": True,
            "paired_randomization_protocol": "same_parent_same_phase_seed",
        })


def _guard_memory_activations(candidates, *, method):
    """Keep unproven transfer tests as evidence without propagating them."""
    if not str(method).startswith("ruler_cvrp_sa"):
        return candidates
    selectable = []
    for row in candidates:
        proposal = row.get("proposal") or {}
        metrics = row.get("phase_metrics") or {}
        response = float(
            metrics.get("paired_best_objective_delta_ratio", 0.0) or 0.0
        )
        is_memory_activation = proposal.get("role") == "memory_validation"
        accepted = not is_memory_activation or response >= MIN_TRANSFER_RESPONSE
        row.setdefault("phase_metrics", {})["memory_activation_guard"] = (
            "accepted" if accepted
            else "contradicted_not_propagated" if response <= -MIN_TRANSFER_RESPONSE
            else "unproven_not_propagated"
        )
        if accepted:
            selectable.append(row)
    if not selectable:
        raise RuntimeError("CVRP-SA guard rejected every candidate lane")
    return selectable


__all__ = [
    "CVRPSARunContext",
    "CVRP_SA_TASK",
    "_guard_memory_activations",
    "prepare_controller",
    "run_cvrp_sa_instance",
]
