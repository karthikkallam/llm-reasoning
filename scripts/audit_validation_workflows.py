"""Replay workflow metrics on archived validation answers from the earlier study."""

import argparse
from pathlib import Path

from llm_reasoning.dataset import write_json
from llm_reasoning.study.analyze import load_run, metrics, regrade
from llm_reasoning.study.benchmark import HOLDOUT_ROOT, StudyBenchmark
from llm_reasoning.study.trace import answer_from_trace
from llm_reasoning.study.workflow import workflow_metrics
from llm_reasoning.tools import Invocation

SOURCES = {
    "v2-sft": "results/v2/validation/sft-main-42/tools",
    "v2-grpo": "results/v2/validation/grpo-kl-42/tools",
    "upstream-1.7b-demonstration": "results/v2/validation/qwen17b/tool_shot",
    "hardware-1.7b-pilot": "results/v3/validation/hardware-17b/tools",
}


def audit() -> dict:
    benchmark = StudyBenchmark(HOLDOUT_ROOT)
    rows = {row.id: row for row in benchmark.tasks("validation")}
    references = benchmark.references("validation")
    procedures = benchmark.procedures("validation")
    results = {}
    for name, source in SOURCES.items():
        settings, trials = load_run(Path(source))
        if settings["split"] != "validation" or regrade(settings, trials) != len(trials):
            raise ValueError(f"Expected a completed validation run at {source}.")
        for trial in trials:
            task_id = trial["id"]
            attempt = trial["attempt"]
            call_turns = {
                call["id"]: index
                for index, turn in enumerate(attempt["turns"])
                for call in turn["calls"]
            }
            trial["workflow"] = workflow_metrics(
                rows[task_id].family,
                rows[task_id],
                references[task_id],
                procedures[task_id],
                [Invocation.model_validate(item) for item in attempt["invocations"]],
                answer_from_trace(attempt),
                call_turns=call_turns,
            )
        regraded = regrade(
            settings | {"dataset_sha256": benchmark.fingerprint, "suite": "v3"}, trials
        )
        result = metrics(trials)
        results[name] = {
            "source": source,
            "regraded": regraded,
            "solved": result["solved"],
            "workflow_counts": result["workflow_counts"],
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_json(parser.parse_args().output, audit())
