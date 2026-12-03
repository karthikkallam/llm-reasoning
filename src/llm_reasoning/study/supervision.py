"""Verified tool-call notes and supervision of answers from a completed trace."""

import json
import math
from collections.abc import Sequence

from ..agent import Message
from ..grading import grade_answer, load_json
from ..schema import Answer, Reference, Task
from ..tools import Invocation


def call_note(events: Sequence[Invocation], index: int) -> str:
    event = events[index]
    args = load_json(event.call.arguments)
    previous = events[index - 1].observation if index else None
    match event.call.name:
        case "calculate_volatility":
            if previous is not None:
                prices = previous.value
                error = events[0].observation.error
                last = prices["closes"][-1]
                close_usd = last / 100 if prices["unit"] == "cents" else last
                return (
                    f"Use the returned closes in order and {args['periods_per_year']} periods per year. "
                    f"Keep {error} and the last close of {close_usd:.2f} USD for the answer. "
                    "Convert annual volatility from a decimal to percent."
                )
            return (
                f"Take the closes in order and use {args['periods_per_year']} periods per year. "
                "Carry the resulting annual decimal volatility into the next calculation."
            )
        case "size_position":
            return (
                f"Pass the volatility just calculated and {args['annual_budget_usd']:.6g} USD of "
                "annual budget. Report volatility in percent, notional in thousands of dollars, "
                "and the limit that binds."
            )
        case "price_option":
            return (
                f"Use the last close for spot and the estimated decimal volatility. Maturity is "
                f"{args['years']:.6g} years, with decimal rate {args['rate']:.6g} and yield "
                f"{args['dividend_yield']:.6g}. Convert fair value to cents before comparing the fee."
            )
        case "replay_returns":
            if previous is not None:
                return (
                    f"This replay waits {args['lag']} periods for the signal. Use its return for "
                    "clean_pct. The candidate return minus this return, times 10,000, gives the gap."
                )
            return (
                f"Use the signed market returns as decimals, lag {args['lag']}, and "
                f"{args['cost_bps']:g} bps per one-way change. Keep the replay's net results."
            )
        case "calculate_sharpe":
            return (
                f"Use the replay's period_returns, decimal cash return {args['cash_return']:.6g}, "
                f"and {args['periods_per_year']} periods per year. Keep the compounded replay "
                "return for net_pct and compare the Sharpe result with the stated hurdle."
            )
        case "analyze_exposure":
            return (
                "Keep the positions' signs and contract multipliers. Carry the beta notional "
                "and suggested hedge count into the constrained calculation."
            )
        case "stress_hedge":
            return (
                f"Use the previous beta notional and hedge count. Cap the order at "
                f"{args['max_contracts']} contracts and apply the decimal shock "
                f"{args['market_move']:.6g}. Report signed contracts, residual in thousands "
                "of dollars, and shock P&L in dollars."
            )
        case "test_hypothesis":
            candidate = "A" if previous is None else "B"
            return (
                f"Test candidate {candidate} with its two listed samples. Convert each "
                "sample's stated units to decimals and save its raw Welch p-value."
            )
        case "adjust_p_values":
            return (
                f"Apply {args['method']} at alpha {args['alpha']:g} to the two raw p-values, "
                "in A then B order. Report both raw p-values and the joint discovery decision."
            )
        case "clipped_dispersion":
            return (
                f"Convert the series from bps to decimals and clip both tails at "
                f"{args['clip_bps']:g} bps. Use the corrected dispersion for the threshold check "
                "and classify the defect from the supplied code."
            )
        case "read_closes":
            if previous is None:
                return "Make the original quote request first. Keep any error code for the report."
            return (
                f"Record {previous.error} and retry with the returned series {args['series']} "
                f"and unit {args['unit']}. Keep the last close from the corrected series."
            )
    raise ValueError(f"No supervised note for {event.call.name}.")


def annotate_calls(trace: list[Message], events: Sequence[Invocation]) -> None:
    turns = [message for message in trace if message.get("tool_calls")]
    for index, (message, event) in enumerate(zip(turns, events, strict=True)):
        if message["tool_calls"][0]["function"]["name"] != event.call.name:
            raise ValueError("Tool-call note does not match the verified trajectory.")
        message["content"] = call_note(events, index)


def rounded_target(task: Task, reference: Reference) -> Answer:
    values = dict(reference.answers)
    for field in task.fields:
        value = values[field.name]
        if field.kind != "number" or type(value) is not float:
            continue
        tolerance = max(field.abs_tol, field.rel_tol * abs(value))
        if tolerance > 0:
            # Leave margin for the half-unit rounding error at the chosen precision.
            places = max(3, math.ceil(-math.log10(tolerance)))
            values[field.name] = round(value, places)
    answer = Answer(answers=values)
    if not grade_answer(task, reference, answer).success:
        raise ValueError(f"Rounded supervision does not pass the grader for {task.id}.")
    return answer


def encode_supervision(examples: list[dict], tokenizer, max_length: int) -> tuple[list[dict], dict]:
    records = []
    totals = {"input_tokens": 0, "label_tokens": 0, "max_tokens": 0, "final_only_records": 0}
    for example in examples:
        messages = example["messages"]
        options = {
            "tools": json.loads(example["tools"]),
            "tokenize": True,
            **example["chat_template_kwargs"],
        }
        full = tokenizer.apply_chat_template(
            messages, return_dict=True, return_assistant_tokens_mask=True, **options
        )
        ids = full["input_ids"]
        mask = full["assistant_masks"]
        if len(ids) > max_length:
            raise ValueError(
                f"Verified trajectory {example['id']} has {len(ids)} tokens, limit {max_length}."
            )
        if example["final_only"]:
            prefix = tokenizer.apply_chat_template(
                messages[:-1], add_generation_prompt=True, return_dict=False, **options
            )
            if ids[: len(prefix)] != prefix:
                raise ValueError(f"Final-turn prompt differs from inference for {example['id']}.")
            mask[: len(prefix)] = [0] * len(prefix)
            totals["final_only_records"] += 1
        if not any(mask):
            raise ValueError(f"Verified trajectory {example['id']} has no supervised tokens.")
        labels = [token if keep else -100 for token, keep in zip(ids, mask, strict=True)]
        records.append({"input_ids": ids, "labels": labels})
        totals["input_tokens"] += len(ids)
        totals["label_tokens"] += sum(mask)
        totals["max_tokens"] = max(totals["max_tokens"], len(ids))
    return records, totals
