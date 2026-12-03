"""Render a balanced held-out workload for the vLLM completion benchmark."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from llm_reasoning.agent import messages_for
from llm_reasoning.dataset import Benchmark
from llm_reasoning.evaluation import select_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = select_tasks(Benchmark().tasks("test"), 4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                messages_for(row.public(), False),
                tokenize=False,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            print(json.dumps({"prompt": prompt}), file=handle)


if __name__ == "__main__":
    main()
