"""Load the frozen benchmark and verify the files that define a run."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import Field

from .schema import Contract, Reference, Split, TaskId, TaskRow
from .tools import Invocation

DEFAULT_DATA = Path("data/benchmark")
SPLITS: tuple[Split, ...] = ("train", "validation", "test")


class SplitManifest(Contract):
    tasks: int
    groups: dict[str, str]


class Manifest(Contract):
    version: int
    seed: int
    splits: dict[Split, SplitManifest]
    files: dict[str, str]


class Demonstration(Contract):
    id: TaskId
    invocations: tuple[Invocation, ...] = Field(min_length=1, max_length=3)


def digest_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Benchmark:
    def __init__(self, root: Path = DEFAULT_DATA) -> None:
        self.root = root
        manifest_path = root / "manifest.json"
        raw = manifest_path.read_bytes()
        self.manifest = Manifest.model_validate_json(raw)
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        if self.manifest.version != 1:
            raise ValueError(f"Unknown dataset version: {self.manifest.version}")

    def _read(self, relative: str) -> list[str]:
        raw = (self.root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.manifest.files.get(relative):
            raise ValueError(f"Checksum mismatch for {relative}")
        return raw.decode("utf-8").splitlines()

    def tasks(self, split: Split) -> list[TaskRow]:
        rows = [TaskRow.model_validate_json(line) for line in self._read(f"{split}.jsonl")]
        signature = self.manifest.splits[split]
        if len(rows) != signature.tasks or len({row.id for row in rows}) != len(rows):
            raise ValueError(f"Unexpected task count or duplicate IDs in {split}")
        if any(
            not row.id.startswith(f"{split}-{row.family}-")
            or row.group != signature.groups.get(row.family)
            for row in rows
        ):
            raise ValueError(f"Task IDs or groups disagree with the {split} manifest")
        return rows

    def references(self, split: Split) -> dict[str, Reference]:
        raw = self._read(f"references/{split}.jsonl")
        answers = {}
        for line in raw:
            answer = Reference.model_validate_json(line)
            if not answer.id.startswith(f"{split}-") or answer.id in answers:
                raise ValueError(f"Unexpected or duplicate reference ID: {answer.id}")
            answers[answer.id] = answer
        if len(answers) != self.manifest.splits[split].tasks:
            raise ValueError(f"Unexpected number of references in {split}")
        return answers

    def demonstrations(self, split: Split) -> dict[str, Demonstration]:
        if split == "test":
            raise ValueError("The test split has no training demonstrations.")
        records = [
            Demonstration.model_validate_json(line)
            for line in self._read(f"demonstrations/{split}.jsonl")
        ]
        if len({record.id for record in records}) != len(records) or any(
            not record.id.startswith(f"{split}-") for record in records
        ):
            raise ValueError(f"Unexpected or duplicate demonstration IDs in {split}")
        return {record.id: record for record in records}


def write_atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    write_atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
