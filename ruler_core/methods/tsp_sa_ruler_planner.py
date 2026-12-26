"""Fixed Qwen planner for cumulative TSP simulated annealing."""
from __future__ import annotations

from copy import deepcopy
import json
import numpy as np

from ruler_core.config_space import FloatParam
from ruler_core.client import call_llm_json, call_llm_json_batch
from ruler_core.ruler_runtime import ruler_runtime
from ruler_core.methods.ruler_role_taxonomy import CANONICAL_RULER_ROLES
from .prompts import tsp_sa as _prompts
from .prompts.tsp_sa import TSP_SA_SYSTEM_PROMPT, TSP_SA_ROLE_SYSTEM_PROMPT


def tsp_sa_model_config(model=None):
    """Use the shared inference settings for TSP-SA planning."""
    return ruler_runtime("tsp_sa", model)


TSP_SA_RULER_METHOD = "ruler_tsp_sa"
TSP_SA_RULER_KEYS = (
    "initial_temperature", "cooling_rate", "markov_chain_factor",
    "reheat_threshold", "reheat_factor", "two_opt_bias",
    "secondary_move", "acceptance_mode",
)
REPORT_ONLY_FIELDS = {
    "instance", "reference", "reference_length", "reference_objective",
    "relative_gap", "known_optimum", "optimum", "oracle",
}


class TSPSARulerPlanner:
    # These starting points contrast regimes before any measured target response.
    COLD_START = (
        ("low_temperature_efficiency", {"initial_temperature": 0.10, "cooling_rate": 0.985, "markov_chain_factor": 0.75, "reheat_threshold": 0.65, "reheat_factor": 2.0, "two_opt_bias": 0.95, "secondary_move": "relocate", "acceptance_mode": "metropolis"}),
        ("medium_temperature_fast_cooling", {"initial_temperature": 2.5, "cooling_rate": 0.952, "markov_chain_factor": 2.7, "reheat_threshold": 0.45, "reheat_factor": 3.0, "two_opt_bias": 0.75, "secondary_move": "relocate", "acceptance_mode": "threshold"}),
        ("broad_acceptance_contrast", {"initial_temperature": 20.0, "cooling_rate": 0.970, "markov_chain_factor": 3.2, "reheat_threshold": 0.25, "reheat_factor": 4.0, "two_opt_bias": 0.78, "secondary_move": "relocate", "acceptance_mode": "threshold"}),
    )

    def __init__(self, *, seed=0, llm_config=None):
        """Use a consistent inference service throughout the experiment."""
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.llm_config = llm_config or ruler_runtime('tsp_sa')

    def cold_start(self, config_space):
        """Compare three initial search regimes before target evidence is available."""
        proposals = []
        for hypothesis, config in self.COLD_START:
            proposal = self._proposal(config_space, config, "ruler_mechanism_prior")
            proposal["role"] = "coverage_exploration"
            proposal["purpose"] = "coverage_exploration"
            proposal["mechanism_hypothesis"] = hypothesis
            proposal["proposal_origin"] = "tsp_sa_ruler_mechanism_prior"
            proposals.append(proposal)
        return proposals

    def adaptive(
        self,
        *,
        state,
        current_config,
        history,
        memory_cards,
        config_space,
        reserved,
        observed_role_counts=None,
    ):
        """Ask for a new configuration and classify its experimental purpose."""
        payload = {
            # Supply observations, tested points, and memory needed for a distinct proposal.
            "state": self._public_state(state),
            "current_config": current_config,
            "recent_trials": self._recent(history),
            "matched_transfer_memory": [
                self._public_card(card) for card in memory_cards
            ][:1],
            "reserved_code_owned_lanes": list(reserved),
            "tested_configurations_key_order": list(TSP_SA_RULER_KEYS),
            "tested_configurations": [
                [row.get("config", {}).get(key) for key in TSP_SA_RULER_KEYS]
                for row in history
                if row.get("config")
            ],
        }
        self.assert_reference_free(payload)
        shared = _prompts.configuration_prompt(json.dumps(payload, sort_keys=True, default=str))
        config_prompts = [
            _prompts.CONFIGURATION_PREFIX + shared,
        ]
        # Classify experiment purpose separately from choosing parameter values.
        role_counts = {
            role: int((observed_role_counts or {}).get(role, 0))
            for role in CANONICAL_RULER_ROLES
        }
        role_context = {
            "state": payload["state"],
            "recent_trials": payload["recent_trials"],
            "matched_transfer_memory": payload["matched_transfer_memory"],
            "observed_role_counts": role_counts,
        }
        role_prompts = [
            _prompts.ROLE_PREFIX + json.dumps(role_context, sort_keys=True, default=str),
        ]
        config_batch = call_llm_json_batch(
            config_prompts,
            system_prompt=TSP_SA_SYSTEM_PROMPT,
            runtime=self.llm_config,
        )
        role_batch = call_llm_json_batch(
            role_prompts,
            system_prompt=TSP_SA_ROLE_SYSTEM_PROMPT,
            runtime=self.llm_config,
        )
        raw = []
        role_raw = []
        errors = []
        for response, error in config_batch:
            raw.extend(self._items(response))
            if error:
                errors.append(error)
        for response, error in role_batch:
            role_raw.append(response)
            if error:
                errors.append(error)
        error = "; ".join(errors) or None
        # Preserve a usable trial when the model supplies no valid distinct candidate.
        proposals = self._sanitize(raw, current_config, history, config_space, reserved)
        fallback_used = not proposals
        while len(proposals) < 1:
            proposals.append(
                self.perturb_config(
                    config_space,
                    current_config,
                    history,
                    reserved + [p["config"] for p in proposals],
                )
            )
        lane_names = ("adaptive_hypothesis",)
        fallback_roles = ("guided_improvement",)
        for index, proposal in enumerate(proposals):
            role, role_reason = self._parse_role(
                role_raw[index] if index < len(role_raw) else None,
                fallback_roles[index],
            )
            proposal.update({
                "role": role,
                "role_reason": role_reason,
                "purpose": role,
                "ruler_lane": f"tsp_sa_{lane_names[index]}",
            })
        return proposals[:1], {
            "prompt": config_prompts[0],
            "prompts": config_prompts,
            "role_prompts": role_prompts,
            "raw_completion": deepcopy(raw),
            "raw_role_completion": deepcopy(role_raw),
            "error": error,
            "fallback_used": fallback_used,
            "parallel_llm_lanes": 2,
        }

    def response_guided(self, config_space, current, history, reserved):
        """Ask for a measured-response improvement without a fixed parameter schedule."""
        return self._response_proposal(
            config_space, current, history, reserved,
            role="guided_improvement",
        )

    def mechanism_contrast(self, config_space, current, history, reserved):
        """Ask the model which alternative search mechanism is worth comparing."""
        return self._response_proposal(
            config_space, current, history, reserved,
            role="mechanism_contrast",
        )

    def _response_proposal(self, config_space, current, history, reserved, *, role):
        """Share evidence preparation and proposal checks across experiment purposes."""
        best = max(
            (row for row in history if row.get("config")),
            key=lambda row: (
                float((row.get("phase_metrics") or {}).get("paired_best_objective_delta_ratio") or 0.0),
                float((row.get("phase_metrics") or {}).get("best_length_delta_ratio") or 0.0),
            ),
            default=None,
        )
        payload = {
            "allocated_role": role,
            "current_config": current,
            "starting_config": best["config"] if best else current,
            "latest_selected_trial": self._recent([
                next((row for row in reversed(history) if row.get("selected")), {})
            ]),
            "recent_trials": self._recent(history),
            "configuration_space": config_space.description(),
            "reserved_configurations": list(reserved),
            "tested_configurations": [row["config"] for row in history if row.get("config")],
        }
        self.assert_reference_free(payload)
        render = (_prompts.guided_improvement_prompt if role == "guided_improvement"
                  else _prompts.mechanism_contrast_prompt)
        prompt = render(json.dumps(payload, sort_keys=True, default=str))
        attempts, proposal = [], None
        feedback = ""
        # Let the model correct an unusable candidate before choosing a replacement.
        for _ in range(2):
            raw, error = None, None
            try:
                raw = call_llm_json(
                    prompt + feedback, system_prompt=TSP_SA_SYSTEM_PROMPT,
                    runtime=self.llm_config,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            candidates = self._sanitize(raw, current, history, config_space, reserved)
            attempts.append({"response": deepcopy(raw), "error": error})
            if candidates:
                proposal = candidates[0]
                break
            feedback = _prompts.guided_improvement_retry(
                json.dumps(self._retry_payload(raw), sort_keys=True, default=str)
            )
        fallback_used = proposal is None
        if fallback_used:
            proposal = self.perturb_config(
                config_space, current, history, reserved,
            )
        proposal.update({
            "purpose": role,
            "ruler_lane": "tsp_sa_response_guided_refinement" if role == "guided_improvement" else "tsp_sa_mechanism_contrast",
            "role": role,
            "proposal_origin": "target_response_fallback" if fallback_used else "target_response_llm",
            "source_evidence_ref": (
                f"d{best.get('decision')}c{best.get('candidate_id')}" if best else None
            ),
            "planning_audit": {"prompt": prompt, "attempts": attempts,
                               "fallback_used": fallback_used},
        })
        return proposal


    def summarize(self, *, state, history, cards):
        """Turn measured evidence into concise hypotheses for later instances."""
        payload = {"final_state": self._public_state(state), "trials": self._recent(history, limit=12), "evidence_cards": [self._public_card(card) for card in cards[:5]]}
        self.assert_reference_free(payload)
        prompt = _prompts.memory_prompt(json.dumps(payload, sort_keys=True, default=str))
        try:
            raw = call_llm_json(prompt, system_prompt=TSP_SA_SYSTEM_PROMPT, runtime=self.llm_config)
        except Exception as exc:
            return [], {"prompt": prompt, "error": f"{type(exc).__name__}: {exc}"}
        hypotheses = self._hypotheses(raw)
        clean = [item for item in hypotheses if isinstance(item, dict)][:2]
        return clean, {"prompt": prompt, "raw_completion": deepcopy(raw), "error": None}

    def perturb_config(self, config_space, current, history, reserved):
        """Replace a repeated candidate with a seeded random change to one control."""
        blocked = {self._fp(c) for c in [current, *reserved, *[r.get("config") for r in history]] if c}
        rng = self.rng
        for _ in range(128):
            config = deepcopy(current)
            param = config_space.params[int(rng.randint(len(config_space.params)))]
            if isinstance(param, FloatParam):
                low, high, value = param.low, param.high, float(config[param.name])
                if param.log:
                    low, high, value = np.log(low), np.log(high), np.log(value)
                value = np.clip(value + rng.normal(0.0, 0.1 * (high - low)), low, high)
                config[param.name] = float(np.exp(value) if param.log else value)
            else:
                choices = [choice for choice in param.choices if choice != config[param.name]]
                if not choices:
                    continue
                config[param.name] = choices[int(rng.randint(len(choices)))]
            config, notes = config_space.clip_or_repair(config, base=current)
            if self._fp(config) not in blocked:
                return {"config": config, "reason": "random perturbation of a repeated candidate",
                        "proposal_origin": "seeded_random_perturbation", "repair_notes": notes}
        raise RuntimeError("TSP-SA could not generate a distinct random perturbation")

    def _sanitize(self, raw, current, history, config_space, reserved):
        """Keep only complete, bounded candidates that add a distinct experiment."""
        blocked = {self._fp(c) for c in [current, *reserved, *[r.get("config") for r in history]] if c}
        out = []
        for item in self._items(raw):
            config = item.get("config") if isinstance(item, dict) else None
            if not isinstance(config, dict) or set(config) != set(TSP_SA_RULER_KEYS):
                continue
            config, notes = config_space.clip_or_repair(config, base=current)
            if self._fp(config) in blocked:
                continue
            out.append({"config": config, "reason": str(item.get("reason") or "LLM trajectory hypothesis"), "repair_notes": notes})
            blocked.add(self._fp(config))
            if len(out) == 2:
                break
        return out

    @staticmethod
    def _retry_payload(raw):
        """Keep repair decisions independent of incidental explanation wording."""
        if isinstance(raw, dict):
            return {key: TSPSARulerPlanner._retry_payload(value)
                    for key, value in raw.items() if key != "reason"}
        if isinstance(raw, list):
            return [TSPSARulerPlanner._retry_payload(value) for value in raw]
        return raw

    @staticmethod
    def _items(raw):
        """Keep complete configurations usable regardless of their JSON envelope."""
        if isinstance(raw, list):
            return [entry for item in raw for entry in TSPSARulerPlanner._items(item)]
        if isinstance(raw, dict) and isinstance(raw.get("proposals"), list):
            return TSPSARulerPlanner._items(raw["proposals"])
        if isinstance(raw, dict) and isinstance(raw.get("config"), dict):
            return [raw]
        keys = set(TSP_SA_RULER_KEYS)
        if isinstance(raw, dict) and keys <= raw.keys() and set(raw) <= keys | {"reason"}:
            return [{"config": {name: raw[name] for name in TSP_SA_RULER_KEYS},
                     "reason": raw.get("reason", "LLM trajectory hypothesis")}]
        return []

    @staticmethod
    def _parse_role(raw, fallback):
        """Keep role allocation within the four shared experiment purposes."""
        if isinstance(raw, list) and len(raw) == 1:
            raw = raw[0]
        if isinstance(raw, dict) and raw.get("role") in CANONICAL_RULER_ROLES:
            return raw["role"], str(raw.get("reason") or "independent role allocation")
        return fallback, "deterministic lane-role fallback"

    @staticmethod
    def _hypotheses(raw):
        """Accept supported summary formats through one parsing path."""
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict) and isinstance(raw.get("hypotheses"), list):
            return raw["hypotheses"]
        return []

    @staticmethod
    def _public_state(state):
        """Give the planner the observations needed to reason about search behavior."""
        allowed = ("dimension", "decision", "iterations", "best_length", "current_length", "accepted_rate", "improving_rate", "uphill_acceptance_fraction", "stagnation_fraction", "temperature_ratio", "current_best_gap_ratio", "candidate_guided_improving_rate", "productive_move_family", "productive_move_gain_ratio_per_attempt")
        return {key: state.get(key) for key in allowed if key in state}

    @staticmethod
    def _recent(history, limit=8):
        """Keep recent measured responses available for the next decision."""
        rows = []
        for row in (history or [])[-limit:]:
            metrics = row.get("phase_metrics") or {}
            rows.append({"decision": row.get("decision"), "config": row.get("config"), "selected": row.get("selected"), "paired_response": metrics.get("paired_best_objective_delta_ratio"), "parent_gain": metrics.get("best_length_delta_ratio"), "accepted_rate": metrics.get("accepted_rate"), "improving_rate": metrics.get("improving_rate"), "uphill_acceptance_fraction": metrics.get("uphill_acceptance_fraction"), "candidate_guided_improving_rate": metrics.get("candidate_guided_improving_rate"), "productive_move_family": metrics.get("productive_move_family")})
        return rows

    @staticmethod
    def _public_card(card):
        """Give the planner a compact view of a memory entry and its evidence."""
        output = {
            key: deepcopy(card.get(key))
            for key in (
                "rule_id", "config", "applicability", "score", "status",
                "hypotheses",
            )
        }
        output["support_context_count"] = len(
            set(card.get("source_contexts") or [])
        )
        output["tested_context_count"] = len(
            set(card.get("tested_contexts") or [])
        )
        output["supporting_evidence_refs"] = [
            item["ref"] for item in list(card.get("supports") or [])[-6:]
        ]
        return output

    @staticmethod
    def _proposal(config_space, raw, reason):
        """Make initial configurations usable by the common trial runner."""
        config, notes = config_space.clip_or_repair(raw)
        return {"config": config, "purpose": reason, "ruler_lane": f"tsp_sa_{reason}", "reason": reason, "repair_notes": notes}

    @staticmethod
    def _fp(config):
        """Give equivalent configurations the same key for duplicate checks."""
        return json.dumps(config, sort_keys=True, default=str)

    @classmethod
    def assert_reference_free(cls, payload):
        """Keep reporting-only fields separate from planning inputs."""
        def walk(value, path="root"):
            """Check nested fields against the planning input contract."""
            if isinstance(value, dict):
                for key, child in value.items():
                    if str(key).lower() in REPORT_ONLY_FIELDS:
                        raise ValueError(f"Report-only field in planner input at {path}.{key}")
                    walk(child, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, child in enumerate(value):
                    walk(child, f"{path}[{index}]")
        walk(payload)


__all__ = ["TSP_SA_RULER_KEYS", "TSP_SA_RULER_METHOD", "TSP_SA_SYSTEM_PROMPT",
           "TSPSARulerPlanner", "tsp_sa_model_config"]
