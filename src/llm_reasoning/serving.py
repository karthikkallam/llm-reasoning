"""Read-only benchmark lookup, model inference, and grading over HTTP."""

from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import Field

from . import __version__
from .agent import Attempt, Backend, BackendError, run_agent
from .dataset import SPLITS, Benchmark
from .evaluation import few_shot_examples, shots_for
from .grading import Grade, grade_answer
from .schema import Answer, Contract, Task, TaskId


class SolveRequest(Contract):
    task_id: TaskId
    mode: Literal["zero", "few", "tools"] = "tools"
    seed: Annotated[int, Field(ge=0, le=2**31 - 1)] = 42


class ScoreRequest(Contract):
    task_id: TaskId
    answer: Answer


def create_app(
    benchmark: Benchmark,
    backend: Backend,
    close: Callable[[], None] | None = None,
) -> FastAPI:
    tasks = {row.id: row.public() for split in SPLITS for row in benchmark.tasks(split)}
    gold = {key: answer for split in SPLITS for key, answer in benchmark.references(split).items()}
    if tasks.keys() != gold.keys():
        raise ValueError("Task and reference IDs disagree.")
    shots = few_shot_examples(benchmark)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        if close is not None:
            close()

    app = FastAPI(title="LLM Reasoning", version=__version__, lifespan=lifespan)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "dataset_sha256": benchmark.fingerprint}

    @app.get("/v1/tasks/{task_id}", response_model=Task)
    def lookup(task_id: TaskId) -> Task:
        if task_id not in tasks:
            raise HTTPException(404, detail="Unknown task.")
        return tasks[task_id]

    @app.post("/v1/solve", response_model=Attempt)
    def solve(request: SolveRequest) -> Attempt:
        task = lookup(request.task_id)
        try:
            return run_agent(
                backend,
                task,
                tools_enabled=request.mode == "tools",
                shots=shots_for(task, shots) if request.mode == "few" else (),
                seed=request.seed,
            )
        except BackendError as error:
            raise HTTPException(502, detail=str(error)) from error

    @app.post("/v1/score", response_model=Grade)
    def score(request: ScoreRequest) -> Grade:
        task = lookup(request.task_id)
        return grade_answer(task, gold[task.id], request.answer)

    return app
