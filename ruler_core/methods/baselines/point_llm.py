"""Stateless point-proposal LLM controller."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np

from ...client import CodeOwnedLLMConfig, DEFAULT_MODEL, call_llm_json
from .point_support import (
    call_and_sanitize,
    config_schema,
    metric_signs,
    public_prompt_view,
    target_metrics,
)


POINT_LLM_8B_RUNTIME = CodeOwnedLLMConfig(
    base_url="http://127.0.0.1:18151/v1",
    api_key="local-vllm",
    model="qwen3-8b-local",
    temperature=0.0,
    timeout=90.0,
    max_tokens=512,
    max_retries=2,
    seed=0,
)


class OnlinePointLLMController:
    name = "point_llm"

    def __init__(
        self,
        model=DEFAULT_MODEL,
        seed: int = 0,
        force_single_child: bool = False,
        runtime: CodeOwnedLLMConfig | None = None,
    ):
        self.model = model
        self.rng = np.random.RandomState(seed)
        self.force_single_child = bool(force_single_child)
        self.runtime = runtime

    def propose(
        self,
        *,
        history,
        batch_size,
        state,
        current_config,
        config_space,
        budget_state,
        task_description,
    ):
        width = 1 if self.force_single_child else max(1, int(batch_size))
        budget = dict(budget_state)
        if self.force_single_child:
            budget.update(requested_branch_width=int(batch_size), branch_width=1)
        prompt = _render_prompt(
            width=width,
            state=state,
            current_config=current_config,
            config_space=config_space,
            budget=budget,
            task_description=task_description,
            previous_trial=_previous_selected_trial(history),
        )
        proposals = call_and_sanitize(
            self._call,
            prompt,
            model=self.model,
            batch_size=width,
            config_space=config_space,
            base=current_config,
            rng=self.rng,
            fallback_reason="point_llm online fallback",
        )
        mode = "single_chain" if self.force_single_child else "branch_batch"
        for proposal in proposals:
            proposal.setdefault("point_mode", mode)
        return proposals

    def _call(self, prompt, *, model=None):
        if self.runtime is not None:
            return call_llm_json(prompt, runtime=self.runtime)
        return call_llm_json(prompt, model=model)


class PointLLM8BController(OnlinePointLLMController):
    """One local-8B proposal per round from the latest selected point only."""

    name = "point_llm_8b"

    def __init__(self, seed: int = 0, port: int = 18163):
        super().__init__(
            model=POINT_LLM_8B_RUNTIME.model,
            seed=seed,
            force_single_child=True,
            runtime=replace(POINT_LLM_8B_RUNTIME, base_url=f"http://127.0.0.1:{port}/v1"),
        )

    def snapshot(self):
        return {
            "name": self.name,
            "model": self.runtime.model,
            "baseline_protocol": "point_llm_single_point_8b",
            "force_single_child": True,
            "learned_memory": False,
        }


__all__ = [
    "OnlinePointLLMController",
    "PointLLM8BController",
    "POINT_LLM_8B_RUNTIME",
]


def _render_prompt(
    *,
    width: int,
    state: dict[str, Any],
    current_config: dict[str, Any],
    config_space: Any,
    budget: dict[str, Any],
    task_description: str,
    previous_trial: dict[str, Any] | None,
) -> str:
    return f"""Task: {task_description}

Choose exactly {width} next-phase config(s).
Use only the current state and the immediately previous selected trial. Optimize: {target_metrics(config_space)}.
Metric signs: {metric_signs(config_space)}

Params:
{config_space.description()}

State:
{json.dumps(public_prompt_view(state), indent=2, default=str)}

Current config:
{json.dumps(current_config, indent=2, default=str)}

Previous selected trial:
{json.dumps(public_prompt_view(previous_trial), indent=2, default=str)}

Budget:
{json.dumps(public_prompt_view(budget), indent=2, default=str)}

Rules:
- Return JSON only.
- Config must be complete and within Params.
- Change only parameters needed by the cited metric.
- reason must cite one observed metric.

[
  {{
    "config": {config_schema(config_space)},
    "purpose": "explore | exploit | recover | guard",
    "reason": "short metric-grounded reason",
    "expected_response": "expected state change"
  }}
]"""


def _previous_selected_trial(history) -> dict[str, Any] | None:
    """Return one local feedback point: parameters used and observed response."""
    selected = [
        row for row in history or []
        if isinstance(row, dict) and bool(row.get("selected"))
    ]
    if not selected:
        return None
    row = max(
        selected,
        key=lambda item: (
            int(item.get("decision", -1)),
            int(item.get("candidate_id", -1)),
        ),
    )
    return {
        "decision": row.get("decision"),
        "config": row.get("config") or {},
        "observable_result": row.get("phase_metrics") or {},
        "state_after": row.get("state_after") or {},
    }
