"""Start a local vLLM service for RULER or Point-LLM."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--method", choices=("ruler", "point_llm"), default="ruler")
    parser.add_argument("--port", type=int, choices=(18160, 18161, 18162, 18163), default=18163)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    profile = json.loads((ROOT / "ruler_core" / "service_profiles.json").read_text())
    service = profile["profiles"][args.method]
    substitutions = {"<python>": sys.executable, "<weights>": str(args.weights.resolve()),
                     "<port>": str(args.port), "<model>": service["model"]}
    command = [substitutions.get(item, item) for item in profile["command"]] + service["args"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env.update(profile["environment"], CUDA_VISIBLE_DEVICES=args.gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if args.dry_run:
        print(json.dumps({"command": command, "gpu": args.gpu}, indent=2))
        return 0
    if not (args.weights / "config.json").exists():
        parser.error("The weights directory must contain config.json")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
