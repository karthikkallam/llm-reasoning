"""Command line entry points for the benchmark, study, and local server."""

import argparse
import gc
import json
import os
from contextlib import closing
from pathlib import Path

from . import __version__
from .dataset import DEFAULT_DATA, SPLITS, Benchmark, digest_file, write_json


def _data(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)


def _model(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-path", type=Path, help="Verified local copy of the pinned model")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")


def _training(parser: argparse.ArgumentParser, stage: str) -> None:
    _data(parser)
    _model(parser)
    parser.add_argument("--config", type=Path, default=Path(f"configs/{stage}.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", type=Path, help="Resume the same run from a trainer checkpoint")


def build_parser() -> argparse.ArgumentParser:
    from .evaluation import CONDITIONS

    parser = argparse.ArgumentParser(prog="llm-reasoning", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Regenerate benchmark JSONL and checksums")
    generate.add_argument("--output", type=Path, default=DEFAULT_DATA)
    generate.add_argument("--seed", type=int, default=20261202)
    verify = commands.add_parser("verify", help="Check benchmark files against their manifest")
    _data(verify)
    commands.add_parser("smoke", help="Work through a tool example without model weights")
    sft = commands.add_parser("train-sft", help="Train a LoRA adapter with supervised examples")
    _training(sft, "sft")
    sft.add_argument("--qlora", action="store_true", help="Use NF4 on compatible CUDA hardware")
    grpo = commands.add_parser("train-grpo", help="Continue an SFT adapter with verifiable rewards")
    _training(grpo, "grpo")
    grpo.add_argument("--sft-adapter", type=Path, required=True)
    study = commands.add_parser("evaluate", help="Run and grade one or more matched conditions")
    _data(study)
    _model(study)
    study.add_argument("--condition", action="append", choices=tuple(CONDITIONS))
    study.add_argument("--split", choices=SPLITS, default="test")
    study.add_argument("--cases-per-family", type=int, help="Limit a pilot evenly across families")
    study.add_argument("--sft-adapter", type=Path)
    study.add_argument("--grpo-adapter", type=Path)
    study.add_argument("--output", type=Path, required=True)
    study.add_argument("--seed", type=int, default=42)
    report = commands.add_parser("summarize", help="Compute paired deltas and score breakdowns")
    report.add_argument("run_directory", type=Path)
    report.add_argument("--output", type=Path)
    export = commands.add_parser("export-model", help="Merge a trained adapter for serving")
    export.add_argument("--model-path", type=Path)
    export.add_argument("--adapter", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    api = commands.add_parser("serve", help="Run the FastAPI gateway for a vLLM model")
    _data(api)
    api.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1")
    api.add_argument("--model", default="llm-reasoning-model")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    commands.add_parser("mcp", help="Serve the analytical tools over MCP stdio")
    return parser


def _evaluate(args: argparse.Namespace) -> dict:
    import torch

    from .backends import TransformersBackend, select_device
    from .evaluation import CONDITIONS, evaluate, summarize

    if args.cases_per_family is not None and args.cases_per_family < 1:
        raise ValueError("--cases-per-family must be positive.")
    names = tuple(dict.fromkeys(args.condition or CONDITIONS))
    adapters = {"base": None, "sft": args.sft_adapter, "grpo": args.grpo_adapter}
    for name in names:
        model = CONDITIONS[name].model
        if model != "base" and adapters[model] is None:
            raise ValueError(f"{name} requires --{model}-adapter.")
    device = select_device(args.device)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    benchmark = Benchmark(args.data)
    for model, adapter in adapters.items():
        backend = None

        def make_backend(adapter_path=adapter):
            nonlocal backend
            if backend is None:
                backend = TransformersBackend(
                    device, model_path=args.model_path, adapter=adapter_path
                )
            return backend

        for name in names:
            if CONDITIONS[name].model != model:
                continue
            evaluate(
                benchmark,
                args.output,
                name,
                make_backend,
                split=args.split,
                per_family=args.cases_per_family,
                seed=args.seed,
                backend_info={
                    "name": "transformers",
                    "device": device,
                    "torch": torch.__version__,
                    "adapter_sha256": digest_file(adapter / "adapter_model.safetensors")
                    if adapter is not None
                    else None,
                },
            )
        del backend
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    summary = summarize(args.output)
    write_json(args.output / "summary.json", summary)
    return {name: result["overall"] for name, result in summary["conditions"].items()}


def _benchmark_at(path: Path):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["version"] in {2, 3}:
        from .study.benchmark import StudyBenchmark

        return StudyBenchmark(path)
    return Benchmark(path)


def _run(args: argparse.Namespace):
    match args.command:
        case "generate":
            from .generate import generate_dataset

            return generate_dataset(args.output, args.seed)
        case "verify":
            from .study.benchmark import StudyBenchmark, verify

            benchmark = _benchmark_at(args.data)
            if isinstance(benchmark, StudyBenchmark):
                return {"verified": True, **verify(benchmark)}
            for split in SPLITS:
                tasks, references = benchmark.tasks(split), benchmark.references(split)
                if {task.id for task in tasks} != references.keys():
                    raise ValueError(f"Task and reference IDs disagree in {split}.")
                if split != "test":
                    benchmark.demonstrations(split)
            return {"dataset_sha256": benchmark.fingerprint, "verified": True}
        case "smoke":
            from .smoke import offline_example

            return offline_example()
        case "train-sft" | "train-grpo":
            from .training import TrainingRun, train_grpo, train_sft

            run = TrainingRun(args.output, args.model_path, args.device, args.pilot, args.resume)
            benchmark = Benchmark(args.data)
            if args.command == "train-sft":
                summary = train_sft(benchmark, run, args.config, qlora=args.qlora)
            else:
                summary = train_grpo(benchmark, run, args.config, args.sft_adapter)
            return {key: value for key, value in summary.items() if key != "history"}
        case "evaluate":
            return _evaluate(args)
        case "summarize":
            from .evaluation import summarize

            report = summarize(args.run_directory)
            if args.output:
                write_json(args.output, report)
                return {"summary": str(args.output)}
            return report
        case "export-model":
            from .training import export_model

            export_model(args.adapter, args.output, args.model_path)
            return {"model_directory": str(args.output)}
        case "serve":
            import uvicorn

            from .backends import VLLMBackend
            from .serving import create_app

            with closing(
                VLLMBackend(args.vllm_url, args.model, api_key=os.environ.get("VLLM_API_KEY"))
            ) as backend:
                uvicorn.run(
                    create_app(_benchmark_at(args.data), backend),
                    host=args.host,
                    port=args.port,
                )
        case "mcp":
            from .mcp_server import serve_mcp

            serve_mcp()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        result = _run(args)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"llm-reasoning: {error}\n")
    if result is not None:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if args.command == "smoke" and not result["solved"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
