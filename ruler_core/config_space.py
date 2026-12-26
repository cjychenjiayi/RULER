"""Shared configuration-space utilities for live ruler_core benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class FloatParam:
    name: str
    low: float
    high: float
    default: float
    log: bool = False
    digits: int = 6

    def sample(self, rng: np.random.RandomState) -> float:
        if self.log:
            value = float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))
        else:
            value = float(rng.uniform(self.low, self.high))
        return round(value, self.digits)

    def repair(self, value: Any) -> tuple[float, list[str]]:
        issues = []
        try:
            repaired = float(value)
        except (TypeError, ValueError, OverflowError):
            repaired = self.default
            issues.append(f"{self.name}: non-numeric value {value!r}; using default {self.default}")

        if not isfinite(repaired):
            issues.append(f"{self.name}: non-finite value {repaired}; using default {self.default}")
            repaired = self.default

        if repaired < self.low:
            issues.append(f"{self.name}: clipped {repaired} to lower bound {self.low}")
            repaired = self.low
        elif repaired > self.high:
            issues.append(f"{self.name}: clipped {repaired} to upper bound {self.high}")
            repaired = self.high

        return round(float(repaired), self.digits), issues

    def validate(self, value: Any) -> list[str]:
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return [f"{self.name}: expected float in [{self.low}, {self.high}], got {value!r}"]
        if not isfinite(numeric) or numeric < self.low or numeric > self.high:
            return [f"{self.name}: {numeric} outside [{self.low}, {self.high}]"]
        return []

    def describe(self) -> str:
        scale = " log-scale" if self.log else ""
        return f"- {self.name}: float{scale} in [{self.low}, {self.high}], default {self.default}"


@dataclass(frozen=True)
class CategoricalParam:
    name: str
    choices: tuple[Any, ...]
    default: Any

    def __init__(self, name: str, choices: Iterable[Any], default: Any):
        choices_tuple = tuple(choices)
        if default not in choices_tuple:
            raise ValueError(f"default {default!r} is not in choices for {name}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "choices", choices_tuple)
        object.__setattr__(self, "default", default)

    def sample(self, rng: np.random.RandomState) -> Any:
        idx = int(rng.randint(0, len(self.choices)))
        return self.choices[idx]

    def repair(self, value: Any) -> tuple[Any, list[str]]:
        if value in self.choices:
            return value, []
        as_str = str(value)
        lowered = as_str.strip().lower()
        for choice in self.choices:
            if isinstance(choice, bool) and lowered in {"true", "false"}:
                parsed = lowered == "true"
                if parsed == choice:
                    return choice, [f"{self.name}: coerced {value!r} to {choice!r}"]
            if as_str == str(choice):
                return choice, [f"{self.name}: coerced {value!r} to {choice!r}"]
        return self.default, [f"{self.name}: invalid choice {value!r}; using default {self.default!r}"]

    def validate(self, value: Any) -> list[str]:
        if value in self.choices:
            return []
        return [f"{self.name}: expected one of {list(self.choices)}, got {value!r}"]

    def describe(self) -> str:
        return f"- {self.name}: categorical {list(self.choices)}, default {self.default!r}"


class ConfigSpace:
    """Small typed config space shared by random, LLM, and BO methods."""

    def __init__(self, params: list[FloatParam | CategoricalParam], *, profile_name: str = ""):
        names = [p.name for p in params]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate parameter names: {names}")
        self.params = params
        self._by_name = {p.name: p for p in params}
        self.profile_name = str(profile_name or "")

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    def default_config(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def sample(self, rng: np.random.RandomState) -> dict[str, Any]:
        return {p.name: p.sample(rng) for p in self.params}

    def validate(self, config: dict[str, Any]) -> tuple[bool, list[str]]:
        issues = []
        unknown = sorted(set(config) - set(self._by_name))
        for name in unknown:
            issues.append(f"unknown parameter {name!r}")
        for param in self.params:
            if param.name not in config:
                issues.append(f"missing parameter {param.name!r}")
            else:
                issues.extend(param.validate(config[param.name]))
        return len(issues) == 0, issues

    def clip_or_repair(
        self,
        config: dict[str, Any],
        *,
        base: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
        """Return a complete valid config and a list of repair notes."""
        repaired = {}
        issues = []
        fallback = base or self.default_config()

        unknown = sorted(set(config) - set(self._by_name))
        for name in unknown:
            issues.append(f"removed unknown parameter {name!r}")

        for param in self.params:
            if param.name in config:
                value, value_issues = param.repair(config[param.name])
            elif param.name in fallback:
                value, value_issues = param.repair(fallback[param.name])
                value_issues.append(f"{param.name}: filled missing value from base/default")
            else:
                value, value_issues = param.repair(param.default)
                value_issues.append(f"{param.name}: filled missing value from default")
            repaired[param.name] = value
            issues.extend(value_issues)

        return repaired, issues

    def description(self) -> str:
        lines = ["Configuration space:"]
        lines.extend(p.describe() for p in self.params)
        return "\n".join(lines)

    def json_schema_template(self) -> str:
        """Return a compact JSON-shaped template for LLM proposal prompts."""
        lines = ["{"]
        for idx, param in enumerate(self.params):
            suffix = "," if idx < len(self.params) - 1 else ""
            if isinstance(param, FloatParam):
                value = "<float>"
            elif isinstance(param, CategoricalParam):
                value = " | ".join(f'"{choice}"' for choice in param.choices)
            else:
                value = "<value>"
            lines.append(f'  "{param.name}": {value}{suffix}')
        lines.append("}")
        return "\n".join(lines)

    def to_optuna_trial(self, trial) -> dict[str, Any]:
        config = {}
        for param in self.params:
            if isinstance(param, FloatParam):
                config[param.name] = trial.suggest_float(
                    param.name,
                    param.low,
                    param.high,
                    log=param.log,
                )
            elif isinstance(param, CategoricalParam):
                config[param.name] = trial.suggest_categorical(param.name, list(param.choices))
        return config


def tsp_ga_exhaustive_config_space() -> ConfigSpace:
    """Algorithm-specific controls for GA with exhaustive 2-opt on every child."""
    return ConfigSpace([
        FloatParam("crossover_rate", low=0.4, high=0.95, default=0.7, digits=3),
        FloatParam("mutation_rate", low=0.02, high=0.6, default=0.2, digits=3),
        FloatParam("immigrant_fraction", low=0.0, high=0.2, default=0.05, digits=3),
        FloatParam("elite_fraction", low=0.02, high=0.2, default=0.08, digits=3),
    ], profile_name="tsp_ga_exhaustive")


def cvrp_pso_incumbent_ils_config_space() -> ConfigSpace:
    """PSO-2opt controls with fixed incumbent-start ILS continuation."""
    return ConfigSpace([
        FloatParam("inertia_rate", low=0.0, high=1.0, default=0.55, digits=3),
        FloatParam("cognitive_rate", low=0.0, high=1.0, default=0.65, digits=3),
        FloatParam("social_rate", low=0.0, high=1.0, default=0.8, digits=3),
        FloatParam("random_swap_rate", low=0.0, high=0.6, default=0.18, digits=3),
        FloatParam("local_search_rate", low=0.05, high=0.9, default=0.35, digits=3),
        FloatParam("velocity_limit", low=4.0, high=80.0, default=24.0, digits=0),
        FloatParam("perturbation_strength", low=0.0, high=0.25, default=0.05, digits=3),
        FloatParam("ils_history_length", low=20.0, high=600.0, default=300.0, digits=0),
        FloatParam("ils_num_neighbours", low=8.0, high=100.0, default=50.0, digits=0),
        CategoricalParam("ils_exhaustive_on_best", choices=[True, False], default=True),
    ], profile_name="cvrp_pso_incumbent_ils")
