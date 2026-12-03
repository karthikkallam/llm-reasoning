"""Export and verify the model-facing V3 dataset for the Hub."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_reasoning.dataset import digest_file, write_json
from llm_reasoning.study.benchmark import HOLDOUT_ROOT, PER_FAMILY, ROOT, StudyBenchmark


def package(output: Path) -> dict:
    from datasets import load_dataset
    from huggingface_hub import DatasetCard

    if output.exists():
        raise ValueError(f"Dataset destination already exists: {output}")
    benchmark = StudyBenchmark(HOLDOUT_ROOT)
    source = StudyBenchmark(ROOT)
    manifests = {"benchmark": benchmark.fingerprint, "development": source.fingerprint}
    receipt = {"manifests": manifests, "splits": {}}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        shutil.copyfile(HOLDOUT_ROOT / "README.md", staged / "README.md")
        shutil.copyfile(ROOT.parent / "LICENSE", staged / "LICENSE")
        card = DatasetCard.load(staged / "README.md")
        files = {split: str(staged / f"{split}.jsonl") for split in PER_FAMILY}
        for split, dest in files.items():
            origin = benchmark if split == "test" else source
            filename = Path(dest).name
            shutil.copyfile(origin.root / filename, dest)
            actual = digest_file(Path(dest))
            if actual != origin.manifest.files[filename]:
                raise ValueError(f"Packaged checksum differs for {split}.")
            receipt["splits"][split] = {"path": filename, "sha256": actual}

        expected_splits = [{"split": key, "path": Path(value).name} for key, value in files.items()]
        if card.data.configs != [{"config_name": "default", "data_files": expected_splits}]:
            raise ValueError("Hub card does not describe the packaged prompt files.")

        dataset = load_dataset("json", data_files=files, cache_dir=str(Path(temp) / "cache"))
        for split, records in dataset.items():
            expected = [row.id for row in benchmark.tasks(split)]
            if list(records["id"]) != expected or "answers" in records.column_names:
                raise ValueError(f"Unexpected rows or answer column in {split}.")
            receipt["splits"][split]["rows"] = len(records)
        write_json(staged / "source.json", receipt)
        staged.rename(output)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    receipt = package(parser.parse_args().output)
    print(
        "Verified "
        + ", ".join(f"{split}: {entry['rows']}" for split, entry in receipt["splits"].items())
    )


if __name__ == "__main__":
    main()
