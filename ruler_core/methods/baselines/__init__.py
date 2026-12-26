"""Main-table baselines. Each instance starts a new optimizer."""
from dataclasses import replace
from functools import partial

TRADITIONAL = ("default", "random", "lhs", "qmc", "tpe", "smbo", "smac3", "de", "nsgaii")
METHODS = ("ruler", *TRADITIONAL, "point_llm")


def protocol_for(protocol, method):
    """Keep the solver budget per trial; Point-LLM proposes one trial per round."""
    if method == "ruler":
        return protocol
    changes = {"controller_scope": "instance"} if hasattr(protocol, "controller_scope") else {}
    if method == "point_llm":
        changes.update(branch_width=1, protocol_label=protocol.protocol_label + "_single_point_llm")
        if hasattr(protocol, "pso_include_parent_anchor"):
            changes["pso_include_parent_anchor"] = False
    return replace(protocol, **changes)


def build(method, seed, port):
    # Delay imports until the experiment has configured its numerical runtime.
    from .default import OnlineDefaultController
    from .differential_evolution import OnlineDifferentialEvolutionController
    from .lhs import OnlineLHSController
    from .optuna_sampler import OnlineOptunaSamplerController
    from .qmc import OnlineQMCController
    from .random import OnlineRandomController
    from .smac import OnlineSMACController
    from .smbo import OnlineSMBOController

    if method == "point_llm":
        from .point_llm import PointLLM8BController
        return PointLLM8BController(seed=seed, port=port)
    if method == "default":
        return OnlineDefaultController()

    # The eight-round study used the short initial designs for TPE, SMBO and SMAC.
    factories = {
        "random": OnlineRandomController,
        "lhs": OnlineLHSController,
        "qmc": OnlineQMCController,
        "tpe": partial(OnlineOptunaSamplerController, sampler_name="tpe"),
        "smbo": partial(OnlineSMBOController, pool_size=240, min_observations=6),
        "smac3": partial(OnlineSMACController, n_initial_configs=6),
        "de": OnlineDifferentialEvolutionController,
        "nsgaii": partial(OnlineOptunaSamplerController, sampler_name="nsgaii"),
    }
    return factories[method](seed=seed)
