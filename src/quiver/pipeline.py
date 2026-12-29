"""Pipelines: several tool calls in one round trip, with outputs wired into later inputs.

This is Quiver's safe take on "code mode". Instead of running model-written code, the model
sends a list of steps; any argument value can reference an earlier step's output:

    {"steps": [
       {"tool": "calendar__list_events", "arguments": {"time_min": "2026-12-29"}},
       {"tool": "calendar__delete_event", "arguments": {"event_id": "$1.result.0.event_id"}}
     ]}

``$N.path.to.field`` means "step N's output, then this path" (steps count from 1; list
items by index). Only the last step's output is returned unless ``return_all`` is set, so
intermediate data never has to pass through the model. There is no code execution, so
there is nothing to sandbox: a pipeline can only call tools the gateway already exposes.
"""

from __future__ import annotations

import json
import re
from typing import Any

REF = re.compile(r"^\$(\d+)((?:\.[\w-]+)*)$")
MAX_STEPS = 12


class PipelineError(ValueError):
    pass


def _parse_output(result: dict[str, Any]) -> Any:
    if result.get("structuredContent") is not None:
        return result["structuredContent"]
    texts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
    texts = [t for t in texts if not t.startswith("[quiver:")]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except ValueError:
        return joined


def _walk(value: Any, path: list[str], ref: str) -> Any:
    cur = value
    for part in path:
        if isinstance(cur, list) and part.lstrip("-").isdigit():
            idx = int(part)
            if -len(cur) <= idx < len(cur):
                cur = cur[idx]
                continue
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
            continue
        raise PipelineError(f"{ref}: no '{part}' in that output")
    return cur


def resolve(args: Any, outputs: list[Any]) -> Any:
    if isinstance(args, str):
        m = REF.match(args.strip())
        if m:
            n = int(m.group(1))
            if not 1 <= n <= len(outputs):
                raise PipelineError(f"{args}: step {n} has not run yet")
            path = [p for p in m.group(2).split(".") if p]
            return _walk(outputs[n - 1], path, args)
        return args
    if isinstance(args, list):
        return [resolve(a, outputs) for a in args]
    if isinstance(args, dict):
        return {k: resolve(v, outputs) for k, v in args.items()}
    return args


async def run_pipeline(gateway, steps: list[dict[str, Any]], return_all: bool = False, session: str = "default"):
    if not steps:
        raise PipelineError("a pipeline needs at least one step")
    if len(steps) > MAX_STEPS:
        raise PipelineError(f"at most {MAX_STEPS} steps per pipeline")
    outputs: list[Any] = []
    report = []
    last = None
    for i, step in enumerate(steps, 1):
        tool = step.get("tool")
        if not tool:
            raise PipelineError(f"step {i} has no tool")
        try:
            args = resolve(step.get("arguments") or {}, outputs)
        except PipelineError as e:
            report.append({"step": i, "tool": tool, "error": str(e)})
            break
        outcome = await gateway.call(tool, args, session=session)
        last = outcome.result
        # Wire from the upstream's full result, not the copy reduced for the model: references
        # into intermediate data must reach items the model was never shown.
        raw = getattr(outcome, "raw", None)
        outputs.append(_parse_output(raw if raw is not None and not outcome.result.get("isError") else outcome.result))
        entry: dict[str, Any] = {"step": i, "tool": outcome.tool, "ok": not outcome.result.get("isError")}
        if return_all or outcome.result.get("isError"):
            entry["output"] = outcome.result.get("content")
        report.append(entry)
        if outcome.result.get("isError"):
            break
    return report, last
