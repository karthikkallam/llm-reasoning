"""Public task and answer contracts. Reference answers travel separately."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, model_validator

Family = Literal[
    "volatility", "options", "sharpe", "lookahead", "exposure", "hypothesis", "audit", "revision"
]
Split = Literal["train", "validation", "test"]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Scalar = StrictBool | StrictInt | Number | StrictStr


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnswerField(Contract):
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
    kind: Literal["number", "integer", "boolean", "category"]
    abs_tol: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    rel_tol: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    choices: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_choices(self) -> "AnswerField":
        if bool(self.choices) != (self.kind == "category"):
            raise ValueError("Only category fields have choices, and they require at least one.")
        return self


TaskId = Annotated[str, Field(pattern=r"^(train|validation|test)-[a-z]+-[0-9]{3,}$")]


class Task(Contract):
    id: TaskId
    family: Family
    fields: Annotated[tuple[AnswerField, ...], Field(min_length=1)]
    prompt: Annotated[str, Field(min_length=1, max_length=12000)]

    @model_validator(mode="after")
    def unique_fields(self) -> "Task":
        if len({field.name for field in self.fields}) != len(self.fields):
            raise ValueError("Answer field names must be unique.")
        return self


class TaskRow(Task):
    group: str
    input_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]

    def public(self) -> Task:
        return Task(id=self.id, family=self.family, fields=self.fields, prompt=self.prompt)


class Answer(Contract):
    answers: Annotated[dict[str, Scalar], Field(max_length=16)]


class Reference(Answer):
    id: TaskId
