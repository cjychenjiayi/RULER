"""Shared proposal handling, trial scoring and selection for routing experiments."""
from __future__ import annotations

from collections import Counter
from typing import Any


def phase_seed(seed: int, decision: int) -> int:
    """Give sibling trials the same stream, with separate offsets for PSO commits."""
    return int(seed) * 1000 + int(decision) * 100


def score_from_start(best: float, initial: float) -> float:
    """Rank trials relative to the initial solution, before the benchmark gap is known."""
    return -(float(best) - float(initial)) / max(1.0, abs(float(initial)))


def _propose(
    *, controller, history, batch_size, state, current_config, config_space,
    budget_state, task_description, benchmark, parent_config,
    include_parent_anchor=False,
):
    reserved_slots = int(bool(include_parent_anchor))
    controller_batch_size = max(0, int(batch_size) - reserved_slots)
    planner_budget_state = dict(budget_state or {})
    if include_parent_anchor:
        planner_budget_state["reserved_parent_anchor"] = {
            "enabled": True,
            "config": dict(parent_config or {}),
            "instruction": "do not duplicate this separately evaluated control",
        }
    proposals = []
    if controller_batch_size > 0:
        proposals = controller.propose(
            history=history,
            batch_size=controller_batch_size,
            state=state,
            current_config=current_config,
            config_space=config_space,
            budget_state=planner_budget_state,
            task_description=task_description,
        )
    proposals = list(proposals or [])[:controller_batch_size]
    if include_parent_anchor:
        proposals.append(_parent_anchor_proposal(parent_config))
    identity_bearing_batch = any(
        isinstance(proposal, dict)
        and (
            proposal.get("ruler_lane") is not None
            or str(proposal.get("purpose") or "").startswith("rule_")
            or proposal.get("rule_id") is not None
        )
        for proposal in proposals
    )
    proposals, duplicate_count = _dedupe_proposals(
        proposals,
        benchmark,
        parent_config,
        # A repeated control must remain the same experiment after validation.
        allow_duplicates=bool(
            getattr(controller, "preserve_proposal_identity", False)
            or identity_bearing_batch
        ),
    )
    if getattr(controller, "role_structured_planning_enabled", True) is False:
        structured_fields = (
            "allocation_role",
            "allocation_slot",
            "allocation_hint_policy",
            "allocation_reason",
            "package_stage",
            "validation_role",
        )
        for proposal in proposals:
            for field in structured_fields:
                proposal.pop(field, None)
            proposal["role_structured_planning_enabled"] = False
            proposal.setdefault(
                "proposal_origin",
                "runner_control"
                if proposal.get("purpose") in {"parent_anchor", "fallback"}
                else "controller",
            )
    if duplicate_count:
        for proposal in proposals:
            proposal.setdefault("duplicate_proposals_replaced", duplicate_count)
    return proposals


def _parent_anchor_proposal(parent_config):
    return {
        "config": dict(parent_config),
        "purpose": "parent_anchor",
        "control_mode": "independent_root_control",
        "reason": "re-evaluate the incumbent configuration from the common instance root",
    }


def _budget_state(args, decision: int, purchased_iterations: int) -> dict[str, Any]:
    return {
        "decision": int(decision),
        "decisions": int(args.decisions),
        "remaining_decisions": int(args.decisions - decision),
        "phase_iterations": int(args.phase_iterations),
        "branch_width": int(args.branch_width),
        "purchased_iterations_so_far": int(purchased_iterations),
    }


def median_responses(values):
    """Positive means lower cost than the middle trial from this checkpoint."""
    reference = sorted(values)[len(values) // 2]
    scale = max(1.0, reference)
    for value in values:
        delta = reference - value
        yield delta, delta / scale


def _candidate_row(
    decision,
    candidate_id,
    parent_config,
    proposal,
    candidate_score,
    phase_metrics,
    state_after,
    child_state,
    context=None,
):
    config = proposal["config"]
    parameter_edits = [
        {
            "param": name,
            "from": parent_config.get(name),
            "to": value,
        }
        for name, value in config.items()
        if parent_config.get(name) != value
    ]
    return {
        "decision": int(decision),
        "candidate_id": int(candidate_id),
        "context": dict(context or {}),
        "parent_config": parent_config,
        "config": config,
        "param_edits": parameter_edits,
        "proposal": proposal,
        "candidate_score": float(candidate_score),
        "phase_metrics": phase_metrics,
        "state_after": state_after,
        "_state": child_state,
    }


def _select_candidate(candidates, *, tie_break_mode: str = "legacy", rng=None):
    if tie_break_mode == "pso_probe_commit" and rng is not None:
        # Equal short probes leave the long-horizon response unknown.
        keys = [_candidate_selection_key(item, tie_break_mode=tie_break_mode)[:-1]
                for item in candidates]
        best = max(keys)
        return rng.choice([item for item, key in zip(candidates, keys) if key == best])
    return max(candidates, key=lambda item: _candidate_selection_key(item, tie_break_mode=tie_break_mode))


def _candidate_selection_key(item: dict[str, Any], *, tie_break_mode: str = "legacy"):
    score = round(float(item["candidate_score"]), 10)
    metrics = item.get("phase_metrics", {}) or {}
    primary_delta = max(
        float(metrics.get(name, 0.0) or 0.0)
        for name in [
            "best_objective_delta",
            "best_length_delta",
            "best_cost_delta",
            "best_y_delta",
        ]
    )
    proposal = item.get("proposal", {}) or {}
    purpose = str(proposal.get("purpose") or "")
    allocation_role = str(proposal.get("allocation_role") or "")
    stage = str(proposal.get("package_stage") or "")
    boundary_score = float(proposal.get("boundary_score") or 0.0)
    history_distance = float(proposal.get("min_history_distance") or 0.0)
    state_quality = 0.0
    incumbent_priority = 0
    if tie_break_mode == "current_gap":
        state_quality = -max(0.0, float(metrics.get("current_best_gap_ratio") or 0.0))
    elif tie_break_mode == "incumbent_guard":
        incumbent_priority = int(
            purpose in {"incumbent_continuation", "parent_anchor"}
            or str(proposal.get("guard_kind") or "") == "incumbent_continuation"
        )
    elif tie_break_mode == "pso_progress":
        # Global-best improvements are sparse in short PSO probes. When those
        # tie, retain the unchanged parent before consulting population proxy
        # metrics. A proxy-only tie must not cause unsupported config drift.
        incumbent_priority = int(purpose == "parent_anchor")
        state_quality = (
            float(metrics.get("personal_best_mean_gap_delta") or 0.0),
            float(metrics.get("personal_best_improvement_rate") or 0.0),
            float(metrics.get("local_search_mean_gain_ratio") or 0.0),
        )
    elif tie_break_mode == "pso_probe_commit":
        # Compare measured progress before allocating a tied long-horizon trial.
        state_quality = (
            float(metrics.get("personal_best_mean_gap_delta") or 0.0),
            float(metrics.get("personal_best_improvement_rate") or 0.0),
        )
    elif tie_break_mode == "plain_ga_progress":
        # Plain GA best-length ties are common. Prefer the child population that
        # made measurable progress and wasted fewer duplicate offspring.
        state_quality = (
            float(metrics.get("population_mean_delta_ratio") or 0.0),
            float(metrics.get("accepted_child_fraction") or 0.0),
            -float(metrics.get("duplicate_rejection_rate") or 0.0),
        )
    elif tie_break_mode != "legacy":
        raise ValueError(f"unknown candidate tie-break mode: {tie_break_mode!r}")
    diversity_priority = 0.0
    if primary_delta > 0.0:
        if purpose == "boundary_sweep" or allocation_role == "boundary_sweep":
            diversity_priority += 1.0
        diversity_priority += 0.10 * max(0.0, min(1.0, boundary_score))
        diversity_priority += 0.05 * max(0.0, min(1.0, history_distance))
    role_priority = 1
    if stage == "output" or proposal.get("production_prompt"):
        role_priority = 3
    elif purpose in {"exploration", "exploitation", "recovery", "balance", "portfolio_point"}:
        role_priority = 3
    elif purpose.startswith("rule") or stage in {"contrast", "verify", "refine"}:
        role_priority = 1
    elif stage == "discovery" or purpose == "package_discovery":
        role_priority = 0
    return (
        score,
        primary_delta,
        incumbent_priority,
        state_quality,
        diversity_priority,
        role_priority,
        -int(item.get("candidate_id", 0)),
    )


def _append_history(history, candidates, selected):
    """Retain every measured outcome, but leave mutable solver states out of memory."""
    for row in candidates:
        row["selected"] = bool(row is selected)
        clean = dict(row)
        clean.pop("_state", None)
        history.append(clean)


def _realized_branch_width(history) -> int:
    counts = Counter(int(row.get("decision", -1)) for row in history or [])
    return max(counts.values(), default=0)


def _clean_selected(selected):
    clean = dict(selected)
    clean.pop("_state", None)
    return clean


def _decision_line(decision: int, selected: dict[str, Any], delta_key: str, best_value: float) -> str:
    metrics = selected.get("phase_metrics", {})
    return (
        f"    decision {decision}: selected branch {selected['candidate_id']} "
        f"score={selected['candidate_score']:.4f}, "
        f"delta={float(metrics.get(delta_key, 0.0)):.3f}, "
        f"best={float(best_value):.3f}"
    )


def _dedupe_proposals(proposals, benchmark, base_config, *, allow_duplicates: bool) -> tuple[list[dict[str, Any]], int]:
    clean = []
    seen = set()
    key_to_index = {}
    replaced = 0
    if not isinstance(proposals, list):
        proposals = []
    for proposal in proposals:
        raw_config = proposal.get("config", {}) if isinstance(proposal, dict) else {}
        repaired, notes = benchmark.config_space.clip_or_repair(raw_config, base=base_config)
        key = _config_key(repaired)
        if key in seen and not allow_duplicates:
            duplicate_index = key_to_index[key]
            duplicate = clean[duplicate_index]
            if _duplicate_priority(proposal) > _duplicate_priority(duplicate):
                replacement = _duplicate_replacement(
                    duplicate,
                    benchmark=benchmark,
                    base_config=base_config,
                    seen=seen,
                    forbidden_key=key,
                )
                clean[duplicate_index] = replacement
                replacement_key = _config_key(replacement["config"])
                key_to_index.pop(key, None)
                key_to_index[replacement_key] = duplicate_index
                seen.discard(key)
                seen.add(replacement_key)
                replaced += 1
            else:
                proposal = _duplicate_replacement(
                    proposal,
                    benchmark=benchmark,
                    base_config=base_config,
                    seen=seen,
                    forbidden_key=None,
                )
                repaired = proposal["config"]
                key = _config_key(repaired)
                replaced += 1
        item = dict(proposal)
        item["config"] = repaired
        item["repair_notes"] = list(item.get("repair_notes") or []) + notes
        clean.append(item)
        seen.add(key)
        key_to_index[key] = len(clean) - 1
    return clean, replaced


def _is_incumbent_control(proposal) -> bool:
    if not isinstance(proposal, dict):
        return False
    return bool(
        str(proposal.get("purpose") or "") in {"incumbent_continuation", "parent_anchor"}
        or str(proposal.get("guard_kind") or "") == "incumbent_continuation"
    )


def _is_grounded_rule_control(proposal) -> bool:
    if not isinstance(proposal, dict):
        return False
    hint_ids = proposal.get("rule_hint_ids")
    has_hint = bool(isinstance(hint_ids, list) and any(hint_ids))
    rule_id = str(proposal.get("rule_id") or "").strip()
    has_rule_id = bool(rule_id and rule_id != "NEW")
    role = str(proposal.get("allocation_role") or proposal.get("purpose") or "")
    return bool((has_hint or has_rule_id) and role in {"rule_exploit", "rule_validate", "rule_package"})


def _duplicate_priority(proposal) -> int:
    if _is_incumbent_control(proposal):
        return 3
    if _is_grounded_rule_control(proposal):
        return 2
    return 1


def _duplicate_replacement(proposal, *, benchmark, base_config, seen, forbidden_key):
    original = proposal if isinstance(proposal, dict) else {}
    interface = original.get("ruler_interface") or {}
    action_families = interface.get("action_families") or {}
    action_family = str(original.get("action_family") or "")
    scoped_parameters = action_families.get(action_family) or []
    repaired = None
    for _ in range(32):
        sampled = benchmark.sample_config()
        if scoped_parameters:
            candidate = dict(base_config)
            for name in scoped_parameters:
                if name in sampled:
                    candidate[name] = sampled[name]
        else:
            candidate = sampled
        candidate_key = _config_key(candidate)
        if candidate_key not in seen and candidate_key != forbidden_key:
            repaired = candidate
            break
    if repaired is None:
        repaired = benchmark.sample_config()
    replacement = {
        "config": repaired,
        "purpose": "fallback",
        "reason": "duplicate online branch replaced with random config",
        "repair_notes": [],
        "duplicate_replaced": True,
    }
    grounded_rule_replaced = _is_grounded_rule_control(original)
    for meta_key in [
        "rulebase_mode",
        "active_rules",
        "rulebase_size",
        "rule_strategy",
        "node_allocation_policy",
        "allocation_context",
        "point_mode",
        "baseline_protocol",
        "control_mode",
        "solver_profile",
        "ruler_interface",
        "action_family",
        "discarded_action_families",
    ]:
        if meta_key in original:
            replacement[meta_key] = original[meta_key]
    if grounded_rule_replaced:
        replacement.update({
            "rule_hint_ids": [],
            "allocation_role": "exploration",
            "rule_contract_replaced_by_dedupe": True,
        })
    else:
        for meta_key in ["rule_id", "target_metric", "allocation_role"]:
            if meta_key in original:
                replacement[meta_key] = original[meta_key]
    if original:
        replacement["duplicate_replaced_from"] = {
            key: original.get(key)
            for key in ["purpose", "rulebase_mode", "rule_id", "target_metric", "allocation_role"]
            if original.get(key) is not None
        }
    return replacement


def _config_key(config):
    items = []
    for key in sorted(config):
        value = config[key]
        if isinstance(value, float):
            value = round(value, 6)
        items.append((key, value))
    return tuple(items)
