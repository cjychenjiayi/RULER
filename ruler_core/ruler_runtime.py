"""Inference settings for the four RULER controllers."""
from __future__ import annotations

from dataclasses import replace
import os

from .client import CodeOwnedLLMConfig, DEFAULT_MODEL


TOKEN_LIMITS = {"tsp_ga": 2048, "tsp_sa": 512, "cvrp_pso": 512, "cvrp_sa": 512}
PRIMARY_PORTS = {"tsp_ga": 18162, "tsp_sa": 18160, "cvrp_pso": 18160, "cvrp_sa": 18162}


def ruler_runtime(algorithm, model=None):
    """A port suffix selects a local replica, not a different model."""
    port = PRIMARY_PORTS[algorithm]
    if model and model != DEFAULT_MODEL:
        endpoints = {f"{DEFAULT_MODEL}-{p}": p for p in range(18160, 18164)}
        if model not in endpoints:
            raise ValueError(f"unsupported {algorithm} RULER model: {model}")
        port = endpoints[model]

    pso = algorithm == "cvrp_pso"
    return CodeOwnedLLMConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="local" if algorithm == "tsp_ga" else "local-vllm",
        model=DEFAULT_MODEL,
        temperature=0.1 if pso else 0.0,
        timeout=90.0,
        max_tokens=TOKEN_LIMITS[algorithm],
        max_retries=1 if pso else 3,
        seed=0,
    )


def secondary_runtime(runtime):
    """Share the primary endpoint unless a replica is explicitly configured."""
    replica = os.environ.get("RULER_SECONDARY_BASE_URL", "").strip()
    return replace(runtime, base_url=replica) if replica else runtime
