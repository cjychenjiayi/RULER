"""Shared SA accounting. Each runner owns its moves, evidence and selection rule."""
from copy import deepcopy

from experiments.routing_online_core import _propose, score_from_start


def sa_proposals(*, method_name, controller, **kwargs):
    """Fixed controls repeat by design; do not replace them with random candidates."""
    if method_name == "default":
        config = dict(kwargs["current_config"])
        return [
            {"config": dict(config), "purpose": "fixed_default_control", "reason": "fixed protocol default"}
            for _ in range(int(kwargs["batch_size"]))
        ]
    return _propose(controller=controller, **kwargs)


def sa_record(
    context, state, config, history, decisions, purchased, initial, objective, *, domain, final_state,
):
    """Separate work paid for across all trials from work carried by the winner."""
    reference = float(context.known_optimum)
    selected = int(state.iterations)
    return {
        "method": context.method,
        "domain": domain,
        "solver": "simulated_annealing",
        "instance": context.instance_name,
        "seed": int(context.seed),
        "protocol_label": context.protocol.protocol_label,
        "reference_blind_planning": True,
        "known_reference_usage": "posthoc_reporting_only",
        "reference_objective": reference,
        "relative_gap": (objective - reference) / reference,
        "initial_objective": initial,
        "best_objective": objective,
        "improvement_ratio": (initial - objective) / max(1.0, initial),
        "score": score_from_start(objective, initial),
        "evaluation_state_protocol": context.protocol.evaluation_state_protocol,
        "paired_branch_rng": True,
        "branch_width": context.protocol.branch_width,
        "selected_iterations": selected,
        "purchased_iterations": int(purchased),
        "probe_iterations": int(purchased - selected),
        "final_config": deepcopy(config),
        "final_state": final_state,
        "decision_summaries": decisions,
        "history": history,
    }
