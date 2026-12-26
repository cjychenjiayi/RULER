"""Point-LLM prompt fields, configuration validation and fallback."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import numpy as np


_PRIVATE_PROMPT_KEYS = {
    "benchmark",
    "candidate_score",
    "controller_cache_key",
    "dataset",
    "domain",
    "instance",
    "instance_name",
    "problem",
    "reference_cost",
    "reference_length",
    "reference_objective",
    "reference_y",
    "relative_gap",
    "relative_gap_delta",
    "solver",
}


def public_prompt_view(value: Any) -> Any:
    """Return a JSON-safe view without benchmark identity or oracle fields."""
    if isinstance(value, dict):
        return {
            str(key): public_prompt_view(item)
            for key, item in value.items()
            if str(key) not in _PRIVATE_PROMPT_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [public_prompt_view(item) for item in value]
    return value


def config_schema(config_space: Any) -> str:
    if hasattr(config_space, "json_schema_template"):
        return str(config_space.json_schema_template())
    return "<complete configuration JSON object>"


def target_metrics(config_space: Any) -> str:
    """Describe observable responses without importing RULER task profiles."""
    names = set(getattr(config_space, "names", ()))
    profile = str(getattr(config_space, "profile_name", "") or "")
    if profile == "cvrp_pso":
        return "best_cost_delta_ratio | personal_best_improvement_rate | stagnation_fraction"
    if {"crossover_rate", "local_search_rate"}.issubset(names):
        return "best_objective_delta | population_mean_delta | unique_ratio | stagnation_fraction"
    if "mutation_rate" in names:
        return "best_y_delta | unique_ratio | stagnation_fraction"
    if "move_mix" in names:
        return "best_cost_delta | accepted_rate | stagnation_fraction"
    if "two_opt_bias" in names:
        return "best_length_delta | accepted_rate | stagnation_fraction"
    return "score_delta | score | stagnation_fraction"


def metric_signs(config_space: Any) -> str:
    metrics = target_metrics(config_space)
    return f"higher primary improvement is better; lower stagnation is better; observed metrics: {metrics}"


def sanitize_proposals(
    payload: Any,
    *,
    batch_size: int,
    config_space: Any,
    base: dict[str, Any],
    rng: np.random.RandomState,
    fallback_reason: str,
) -> list[dict[str, Any]]:
    """Repair untrusted LLM JSON and always return the requested width."""
    width = max(1, int(batch_size))
    proposals = _proposal_list(payload)
    clean: list[dict[str, Any]] = []
    for index, proposal in enumerate(proposals):
        if len(clean) >= width or not isinstance(proposal, dict):
            break
        raw_config = proposal.get("config", proposal)
        if not isinstance(raw_config, dict):
            continue
        repaired, notes = config_space.clip_or_repair(raw_config, base=base)
        item = dict(proposal)
        item["config"] = repaired
        item["raw_config"] = deepcopy(raw_config)
        item["repair_notes"] = list(item.get("repair_notes") or ()) + list(notes)
        item.setdefault("purpose", item.get("control_mode") or "control")
        item.setdefault("reason", f"online proposal {index}")
        clean.append(item)
    clean.extend(
        fallback_proposals(
            width - len(clean),
            config_space=config_space,
            base=base,
            rng=rng,
            reason=fallback_reason,
        )
    )
    return clean[:width]


def call_and_sanitize(
    call: Callable[..., Any],
    prompt: str,
    *,
    model: str | None,
    batch_size: int,
    config_space: Any,
    base: dict[str, Any],
    rng: np.random.RandomState,
    fallback_reason: str,
) -> list[dict[str, Any]]:
    try:
        payload = call(prompt, model=model)
    except Exception as exc:
        payload = []
        fallback_reason = f"{fallback_reason}: {exc}"
    return sanitize_proposals(
        payload,
        batch_size=batch_size,
        config_space=config_space,
        base=base,
        rng=rng,
        fallback_reason=fallback_reason,
    )


def fallback_proposals(
    count: int,
    *,
    config_space: Any,
    base: dict[str, Any],
    rng: np.random.RandomState,
    reason: str,
) -> list[dict[str, Any]]:
    """Use valid random configs, retaining the current config as the final guard."""
    count = max(0, int(count))
    if count == 0:
        return []
    repaired_base, base_notes = config_space.clip_or_repair(base)
    rows: list[dict[str, Any]] = []
    for _ in range(max(0, count - 1)):
        rows.append({
            "config": config_space.sample(rng),
            "purpose": "fallback",
            "reason": reason,
            "repair_notes": [],
            "fallback_kind": "random_fill",
        })
    rows.append({
        "config": repaired_base,
        "purpose": "fallback",
        "reason": f"{reason}; continue current config",
        "repair_notes": list(base_notes),
        "fallback_kind": "continue_current",
    })
    return rows


def _proposal_list(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in ("configurations", "proposals", "configs", "results"):
        if isinstance(payload.get(key), list):
            return payload[key]
    return [payload]
