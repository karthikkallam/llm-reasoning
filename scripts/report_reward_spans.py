import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from llm_reasoning.dataset import write_json


def summarize(directory: Path) -> dict:
    result = {}
    for archive in sorted(directory.glob("*.jsonl.gz")):
        group = defaultdict(list)
        with gzip.open(archive, "rt") as source:
            for line in source:
                row = json.loads(line)
                group[row["id"]].append(row)
        profiles = {}
        for count in (4, 8):
            portions = {
                task: sorted(rows, key=lambda row: row["draw"])[:count]
                for task, rows in group.items()
            }
            projection = {}
            for scoring in ("grade_only", "semantic"):
                spans = {}
                for task, rows in sorted(portions.items()):
                    values = [row[f"{scoring}_reward"] for row in rows]
                    spans[task] = round(max(values) - min(values), 10)
                projection[scoring] = {
                    "groups": len(spans),
                    "exact_ties": sum(span == 0 for span in spans.values()),
                    "spans_below_0_01": sum(span < 0.01 for span in spans.values()),
                    "spans_below_0_05": sum(span < 0.05 for span in spans.values()),
                    "span_by_task": spans,
                }
            profiles[str(count)] = projection
        result[archive.name.split(".")[0]] = profiles
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    write_json(args.directory / "reward-spans.json", summarize(args.directory))
