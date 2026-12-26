"""Pure helpers shared by non-LLM online baselines."""
from __future__ import annotations

import numpy as np

from ...config_space import CategoricalParam, FloatParam


_DUPLICATE_REPLACEMENT_REASON = "duplicate online branch replaced with random config"


def _tell_optuna_trial(study, trial, row) -> None:
    proposal = row.get("proposal", {}) if isinstance(row, dict) else {}
    if (
        isinstance(proposal, dict)
        and proposal.get("purpose") == "fallback"
        and proposal.get("reason") == _DUPLICATE_REPLACEMENT_REASON
    ):
        from optuna.trial import TrialState

        # The evaluated replacement is not the configuration stored in this trial.
        study.tell(trial, state=TrialState.FAIL)
        return
    study.tell(trial, float(row.get("candidate_score", 0.0)))


def _encode_config(config, config_space):
    values = []
    for param in getattr(config_space, "params", []):
        value = config.get(param.name, getattr(param, "default", 0.0))
        choices = getattr(param, "choices", None)
        if choices:
            values.append(float(list(choices).index(value)) if value in choices else 0.0)
        else:
            low = float(getattr(param, "low", 0.0))
            high = float(getattr(param, "high", 1.0))
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = float(getattr(param, "default", low))
            values.append((numeric - low) / max(1e-12, high - low))
    return values


def _config_to_unit_vector(config, config_space) -> np.ndarray:
    values = []
    for param in getattr(config_space, "params", []):
        if isinstance(param, FloatParam):
            values.append(_float_to_unit(config.get(param.name, param.default), param))
        elif isinstance(param, CategoricalParam):
            choices = list(param.choices)
            value = config.get(param.name, param.default)
            index = choices.index(value) if value in choices else choices.index(param.default)
            values.append(float(index) / max(1.0, float(len(choices) - 1)))
        else:
            values.append(0.0)
    return np.array(values, dtype=float)


def _unit_vector_to_config(vector, config_space) -> dict:
    vector = np.asarray(vector, dtype=float)
    config = {}
    for idx, param in enumerate(getattr(config_space, "params", [])):
        unit = float(vector[idx]) if idx < len(vector) else 0.0
        unit = min(1.0, max(0.0, unit))
        if isinstance(param, FloatParam):
            config[param.name] = _unit_to_float(unit, param)
        elif isinstance(param, CategoricalParam):
            choices = list(param.choices)
            choice_idx = int(round(unit * max(0, len(choices) - 1)))
            config[param.name] = choices[min(max(choice_idx, 0), len(choices) - 1)]
    return config


def _float_to_unit(value, param: FloatParam) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = float(param.default)
    low = float(param.low)
    high = float(param.high)
    numeric = min(high, max(low, numeric))
    if bool(param.log) and low > 0.0 and high > 0.0:
        low_t = float(np.log(low))
        high_t = float(np.log(high))
        value_t = float(np.log(max(low, numeric)))
    else:
        low_t = low
        high_t = high
        value_t = numeric
    return min(1.0, max(0.0, (value_t - low_t) / max(1e-12, high_t - low_t)))


def _unit_to_float(unit: float, param: FloatParam) -> float:
    low = float(param.low)
    high = float(param.high)
    if bool(param.log) and low > 0.0 and high > 0.0:
        value = float(np.exp(np.log(low) + unit * (np.log(high) - np.log(low))))
    else:
        value = low + unit * (high - low)
    return round(float(value), int(param.digits))


def _config_space_signature(config_space) -> tuple:
    items = []
    for param in getattr(config_space, "params", []):
        if isinstance(param, FloatParam):
            items.append((
                "float",
                param.name,
                float(param.low),
                float(param.high),
                bool(param.log),
                int(param.digits),
            ))
        elif isinstance(param, CategoricalParam):
            items.append(("cat", param.name, tuple(str(choice) for choice in param.choices)))
        else:
            items.append(("unknown", getattr(param, "name", repr(param))))
    return tuple(items)


def _to_smac_configspace(config_space, *, seed: int):
    from ConfigSpace import Categorical, ConfigurationSpace, Float, Integer

    smac_space = ConfigurationSpace(seed=seed)
    params = []
    for param in getattr(config_space, "params", []):
        if isinstance(param, FloatParam):
            low = float(param.low)
            high = float(param.high)
            default = float(param.default)
            if int(param.digits) == 0:
                params.append(Integer(param.name, (int(round(low)), int(round(high))), default=int(round(default))))
            else:
                params.append(Float(param.name, (low, high), default=default, log=bool(param.log)))
        elif isinstance(param, CategoricalParam):
            choices = [_smac_choice_value(choice) for choice in param.choices]
            default = _smac_choice_value(param.default)
            params.append(Categorical(param.name, choices, default=default))
    smac_space.add(params)
    return smac_space


def _smac_choice_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return str(value)
    return value


def _configuration_to_dict(configuration) -> dict:
    output = {}
    for key, value in dict(configuration).items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, str) and value in {"True", "False"}:
            value = value == "True"
        output[key] = value
    return output


def _local_jitter_configs(base, config_space, rng, *, n):
    return [_jitter_config(dict(base), config_space, rng, scale=0.25) for _ in range(int(n))]


def _jitter_config(config, config_space, rng, *, scale):
    for param in getattr(config_space, "params", []):
        choices = getattr(param, "choices", None)
        if choices:
            if rng.rand() < scale:
                config[param.name] = choices[int(rng.randint(0, len(choices)))]
            continue
        low = float(getattr(param, "low", 0.0))
        high = float(getattr(param, "high", 1.0))
        current = float(config.get(param.name, getattr(param, "default", low)))
        span = high - low
        config[param.name] = current + float(rng.normal(0.0, scale * span))
    repaired, _ = config_space.clip_or_repair(config, base=config)
    return repaired
