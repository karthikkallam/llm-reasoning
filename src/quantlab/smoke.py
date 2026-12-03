"""A hand-worked offline example of a tool turn and the final grade."""

import json

from .agent import Generation, run_agent
from .grading import grade_answer
from .schema import AnswerField, Reference, Task
from .tools import make_call


class Replay:
    def generate(self, messages, tools, max_tokens, seed) -> Generation:
        last = messages[-1]
        if last["role"] == "tool":
            result = json.loads(last["content"])["value"]
            return Generation(content=json.dumps({"answers": result}), tokens=15)
        call = make_call(
            "run_backtest",
            {"returns": [0.02, 0.04, -0.03], "signals": [1, -1, 0], "cost_bps": 0},
            "replay-0",
        )
        return Generation(calls=(call,), tokens=45)


def offline_example() -> dict:
    task = Task(
        id="test-lookahead-999",
        family="lookahead",
        fields=(AnswerField(name="net_return", kind="number", abs_tol=1e-10),),
        prompt=(
            "Returns are [0.02, 0.04, -0.03] and end-of-period signals are [1, -1, 0]. "
            "Start flat, trade the previous signal with zero costs, and report net_return."
        ),
    )
    reference = Reference(id=task.id, answers={"net_return": 0.0712})
    attempt = run_agent(Replay(), task, tools_enabled=True)
    grade = grade_answer(task, reference, attempt.answer)
    return {
        "example": "scripted replay",
        "calculation": "(1 + 0.04) × (1 + 0.03) − 1 = 0.0712",
        "tool": attempt.invocations[0].call.name,
        "answer": attempt.answer.model_dump(mode="json") if attempt.answer else None,
        "solved": grade.success,
    }
