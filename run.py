"""Run one or all ordered main benchmarks with a fresh controller per panel."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from urllib.request import urlopen

from experiments.protocols import RULER_IDS
from ruler_core.methods.baselines import METHODS, TRADITIONAL, build, protocol_for

ROOT = Path(__file__).resolve().parent


def tsp_ga(limit, model, method="ruler", port=18163):
    from experiments import tsp_ga_cumulative_helper as helper
    from experiments.protocols.tsp_ga_full import (
        TSP_FULL_INSTANCES, TSP_FULL_KNOWN_OPTIMA, TSP_GA_FULL_PROTOCOL,
    )
    from ruler_core.benchmarks import Benchmark
    from ruler_core.config_space import tsp_ga_exhaustive_config_space
    from ruler_core.methods.tsp_ga_ruler import TSPGARulerController

    protocol = protocol_for(TSP_GA_FULL_PROTOCOL, method)
    panel = Benchmark.tsp(TSP_FULL_INSTANCES[:limit], tsp_ga_exhaustive_config_space())
    shared = TSPGARulerController(seed=0, model=model) if method == "ruler" else None
    for index, name in enumerate(TSP_FULL_INSTANCES[:limit]):
        controller = shared or build(method, index, port)
        instance = panel.instances[name]
        helper.prepare_controller(controller, instance_name=name, instance=instance, protocol=protocol)
        yield helper.run_tsp_ga_cumulative_instance(
            controller=controller, method_name=RULER_IDS["tsp_ga"] if shared else method, benchmark=panel,
            instance_name=name, instance=instance, known_optimum=TSP_FULL_KNOWN_OPTIMA[name],
            seed=index, protocol=protocol,
        )


def tsp_sa(limit, model, method="ruler", port=18163):
    from experiments import tsp_sa_helper as helper
    from experiments.protocols.tsp_sa import (
        TSP_SA_MAIN_INSTANCES, TSP_SA_MAIN_KNOWN_OPTIMA, TSP_SA_MAIN_PROTOCOL,
        TSP_SA_INSTANCE_INDEX, tsp_sa_control_space,
    )
    from ruler_core.benchmarks import Benchmark
    from ruler_core.methods.tsp_sa_ruler import TSPSARulerController

    panel = Benchmark.tsp(TSP_SA_MAIN_INSTANCES[:limit], tsp_sa_control_space())
    protocol = protocol_for(TSP_SA_MAIN_PROTOCOL, method)
    shared = TSPSARulerController(seed=0, model=model) if method == "ruler" else None
    for name in TSP_SA_MAIN_INSTANCES[:limit]:
        controller = shared or build(method, 0, port)
        context = helper.TSPSARunContext(
            controller, RULER_IDS["tsp_sa"] if shared else method, panel, name, TSP_SA_MAIN_KNOWN_OPTIMA[name],
            0, TSP_SA_INSTANCE_INDEX[name], protocol,
        )
        helper.prepare_controller(controller, context)
        yield helper.run_tsp_sa_instance(context)


def cvrp_sa(limit, model, method="ruler", port=18163):
    from experiments import cvrp_sa_helper as helper
    from experiments.cvrp_panel import cvrp_sa_main11_panel
    from experiments.protocols.cvrp_sa import (
        CVRP_SA_INSTANCE_INDEX, CVRP_SA_PROTOCOL, cvrp_sa_control_space,
    )
    from ruler_core.benchmarks import Benchmark
    from ruler_core.methods.cvrp_sa_ruler import CVRPSARulerController

    protocol = protocol_for(CVRP_SA_PROTOCOL, method)
    shared = CVRPSARulerController(seed=0, model=model) if method == "ruler" else None
    for case in cvrp_sa_main11_panel()[:limit]:
        panel = Benchmark.cvrp([case], cvrp_sa_control_space())
        controller = shared or build(method, 0, port)
        context = helper.CVRPSARunContext(
            controller, RULER_IDS["cvrp_sa"] if shared else method, panel, case.name, case.bks, 0,
            CVRP_SA_INSTANCE_INDEX[case.name], protocol,
        )
        helper.prepare_controller(controller, context)
        yield helper.run_cvrp_sa_instance(context)


def cvrp_pso(limit, model, method="ruler", port=18163):
    from experiments import cvrp_pso_helper as helper
    from experiments.cvrp_panel import cvrp_pso_main11_panel
    from experiments.protocols.cvrp_pso import MAIN11_R8_PROTOCOL
    from ruler_core.config_space import cvrp_pso_incumbent_ils_config_space
    from ruler_core.methods.cvrp_pso_ruler import CVRPPSORulerController
    from ruler_core.benchmarks import Benchmark

    protocol = protocol_for(MAIN11_R8_PROTOCOL, method)
    cases = cvrp_pso_main11_panel()
    panel = Benchmark.cvrp(cases[:limit], cvrp_pso_incumbent_ils_config_space())
    shared = None
    if method == "ruler":
        shared = CVRPPSORulerController(seed=helper.controller_seed(0, 0, "domain"), model=model)
    for index, case in enumerate(cases[:limit]):
        controller = shared or build(method, helper.controller_seed(0, index, "instance"), port)
        instance = panel.instances[case.name]
        helper.prepare_controller(controller, case.name, instance, index,
                                  config_profile="cvrp_pso_incumbent_ils")
        record = helper.run_cvrp_pso_instance(
            controller=controller, method_name=RULER_IDS["cvrp_pso"] if shared else method,
            benchmark=panel,
            instance_name=case.name, instance=instance, instance_index=index,
            seed=index, protocol=protocol, overlap_anchor=shared is not None,
        )
        helper._attach_posthoc_reference(record, float(case.bks))
        yield record


RUNNERS = {fn.__name__: fn for fn in (tsp_ga, tsp_sa, cvrp_pso, cvrp_sa)}


def requires_service(algorithm, method, limit):
    # GA's first three cases use the deterministic cold start.
    return method not in TRADITIONAL and not (
        method == "ruler" and algorithm == "tsp_ga" and limit in (1, 2, 3)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=(*RUNNERS, "all"))
    parser.add_argument("--method", choices=METHODS, default="ruler")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, choices=range(18160, 18164), default=18163)
    parser.add_argument("--limit", type=int, help="Run an ordered prefix of this many cases")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    uses_llm = args.method not in TRADITIONAL
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.output or ROOT / "runs" / f"{args.algorithm}_{args.method}_{stamp}").resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    serving = "qwen3-8b-local" if args.method == "point_llm" else "qwen3-4b-awq-local"
    if requires_service(args.algorithm, args.method, args.limit):
        try:
            with urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=10) as response:
                models = {entry["id"] for entry in json.load(response)["data"]}
        except OSError as exc:
            parser.error(f"Start serve.py on port {args.port} first: {exc}")
        if serving not in models:
            parser.error(f"Expected {serving}, found {models}")

    # Configure the numerical runtime before importing the solvers.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    for key in list(os.environ):
        if key.startswith('ruler_core_'):
            del os.environ[key]
    os.environ.update(RULER_SECONDARY_BASE_URL="", ruler_core_LLM_LOG_CONTENT="1")
    model = f"{serving}-{args.port}" if uses_llm else None
    if args.algorithm == "all":
        for algorithm in RUNNERS:
            run_panel(algorithm, args, model, out / algorithm)
    else:
        run_panel(args.algorithm, args, model, out)


def run_panel(algorithm, args, model, out):
    out.mkdir(parents=True)
    os.environ["ruler_core_LLM_CALL_LOG"] = str(out / "llm_calls.jsonl")
    temperature = None
    if args.method == "ruler":
        from ruler_core.ruler_runtime import ruler_runtime
        temperature = ruler_runtime(algorithm, model).temperature
    elif args.method == "point_llm":
        temperature = 0.0
    config = dict(algorithm=algorithm, method=args.method, limit=args.limit,
                  model=model, solver_seed=0, llm_seed=0 if model else None,
                  temperature=temperature)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(out, flush=True)
    gaps = []
    with (out / "cases.jsonl").open("x") as stream:
        for record in RUNNERS[algorithm](args.limit, model, args.method, args.port):
            stream.write(json.dumps(record, default=str) + "\n")
            stream.flush()
            gaps.append(100 * record["relative_gap"])
            print(f"{len(gaps)} {record['instance']}: {gaps[-1]:.4f}%, mean {fmean(gaps):.4f}%", flush=True)
    calls = out / "llm_calls.jsonl"
    if calls.exists():
        with calls.open() as stream:
            if any(json.loads(line).get("error") for line in stream):
                raise RuntimeError("Model request errors: inspect llm_calls.jsonl before using these results")
    elif requires_service(algorithm, args.method, args.limit):
        raise RuntimeError("No model requests logged")
    summary = dict(config, count=len(gaps), mean_gap_percent=fmean(gaps))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
