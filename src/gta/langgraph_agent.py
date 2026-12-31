"""Optional LangGraph orchestration for the existing tool-calling agent."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from gta.agent import (
    MAX_REPEATED_VALIDATION_ERRORS,
    SYSTEM_PROMPT,
    AgentResult,
    ToolCallRecord,
    _call_key,
    _force_final_answer,
    _Trace,
    _truncate,
    _verify_and_revise,
)
from gta.llm import LLM, LLMError, LLMResponse, QuotaExhausted
from gta.tools import registry


@dataclass
class _Run:
    llm: LLM
    result: AgentResult
    trace: _Trace
    messages: list[dict[str, Any]]
    specs: list[dict[str, Any]]
    emit: Callable[[dict[str, Any]], None]
    max_steps: int
    cache: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = field(default_factory=dict)
    last_invalid: tuple[str, str] | None = None
    invalid_streak: int = 0
    response: LLMResponse | None = None


class _State(TypedDict):
    run: _Run
    next_node: Literal["model", "tools", "end"]


def _model_node(state: _State) -> dict[str, Any]:
    run = state["run"]
    result = run.result
    step = result.n_steps + 1
    started = time.perf_counter()
    try:
        response = run.llm.chat(run.messages, run.specs)
    except LLMError as exc:
        run.trace.log(
            type="llm_error",
            step=step,
            error=str(exc),
            retries=exc.retries,
            quota=isinstance(exc, QuotaExhausted),
        )
        if isinstance(exc, QuotaExhausted):
            raise
        result.n_steps = step
        result.stopped = "llm_error"
        result.llm_error = exc
        return {"next_node": "end"}
    result.n_steps = step
    result.prompt_tokens += response.usage.get("prompt_tokens", 0)
    result.completion_tokens += response.usage.get("completion_tokens", 0)
    run.trace.log(
        type="llm",
        step=step,
        content=response.content,
        tool_calls=[c.name for c in response.tool_calls],
        latency_s=time.perf_counter() - started,
        usage=response.usage,
        retries=response.retries,
    )
    if not response.tool_calls:
        result.answer = response.content or ""
        run.emit({"type": "answer", "content": result.answer})
        return {"next_node": "end"}
    run.response = response
    return {"next_node": "tools"}


def _tools_node(state: _State) -> dict[str, Any]:
    run = state["run"]
    result = run.result
    response = run.response
    if response is None:
        raise RuntimeError("Tool node reached without a model response")
    step = result.n_steps
    calls = [
        (
            c.id or f"call_{step}_{i}",
            c.name,
            c.arguments if isinstance(c.arguments, str) else json.dumps(c.arguments or {}),
        )
        for i, c in enumerate(response.tool_calls)
    ]
    run.messages.append(
        {
            "role": "assistant",
            "content": response.content or "",
            "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
                for cid, name, args in calls
            ],
        }
    )
    repeated = None
    for cid, name, args in calls:
        if repeated is not None:
            run.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": json.dumps({"error": "Tool execution stopped.", "kind": "skipped"}),
                }
            )
            continue
        started = time.perf_counter()
        key = _call_key(name, args)
        duplicate = key in run.cache
        if duplicate:
            cached, validated = run.cache[key]
            out = {**cached, "note": "duplicate call, cached result"}
            result.n_duplicate_calls += 1
        else:
            out, validated = registry.call_validated(name, args)
            if "error" not in out:
                run.cache[key] = (out, validated)
        rec = ToolCallRecord(name, args, out, time.perf_counter() - started, duplicate, validated)
        result.calls.append(rec)
        run.trace.log(
            type="tool",
            step=step,
            name=name,
            arguments=args,
            latency_s=rec.latency_s,
            error=out.get("error"),
            duplicate=duplicate,
            result=out,
        )
        run.emit({"type": "tool", "step": step, "name": name, "arguments": args, "result": out})
        run.messages.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": _truncate(json.dumps(out, default=str)),
            }
        )
        if rec.error_kind == "invalid_arguments":
            ident = (name, str(out.get("error")))
            run.invalid_streak = run.invalid_streak + 1 if ident == run.last_invalid else 1
            run.last_invalid = ident
            if run.invalid_streak >= MAX_REPEATED_VALIDATION_ERRORS:
                repeated = ident
        else:
            run.last_invalid, run.invalid_streak = None, 0
    if repeated is not None:
        _force_final_answer(run.llm, run.messages, result, run.trace, repeated, step)
        return {"next_node": "end"}
    if step >= run.max_steps:
        result.stopped = "max_steps"
        return {"next_node": "end"}
    return {"next_node": "model"}


def _route(state: _State) -> Literal["model", "tools", "end"]:
    return state["next_node"]


def _run_graph_loop(
    task: str,
    llm: LLM,
    max_steps: int = 8,
    trace_dir: Path | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    _messages: list[dict[str, Any]] | None = None,
) -> AgentResult:
    trace = _Trace(trace_dir)
    messages = (
        list(_messages)
        if _messages is not None
        else [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}]
    )
    trace.log(type="start", model=getattr(llm, "model", ""), messages=messages)
    result = AgentResult(task=task, answer="", trace_path=trace.path)
    started = time.perf_counter()
    run = _Run(
        llm, result, trace, messages, registry.openai_tool_specs(), on_event or (lambda _: None), max_steps
    )
    if max_steps > 0:
        graph = StateGraph(_State)
        graph.add_node("model", _model_node)
        graph.add_node("tools", _tools_node)
        graph.add_edge(START, "model")
        for node in ("model", "tools"):
            graph.add_conditional_edges(node, _route, {"model": "model", "tools": "tools", "end": END})
        graph.compile().invoke({"run": run, "next_node": "model"}, {"recursion_limit": 2 * max_steps + 1})
    else:
        result.stopped = "max_steps"
    result.termination_reason = result.stopped
    result.messages = messages
    result.latency_s = time.perf_counter() - started
    trace.log(
        type="end",
        stopped=result.stopped,
        n_steps=result.n_steps,
        n_duplicate_calls=result.n_duplicate_calls,
        answer=result.answer,
    )
    return result


def run_langgraph_agent(
    task: str,
    llm: LLM,
    max_steps: int = 8,
    trace_dir: Path | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    verifier: str | None = None,
) -> AgentResult:
    """Run the agent using LangGraph, optionally verifying and revising the answer."""
    mode = (verifier or os.environ.get("GTA_VERIFIER") or "off").strip().lower()
    if mode not in {"off", "rules"}:
        raise ValueError(f"unknown verifier mode: {mode!r} (use 'off' or 'rules')")
    result = _run_graph_loop(task, llm, max_steps, trace_dir, on_event)
    result.verifier = mode
    if mode == "rules":
        return _verify_and_revise(task, llm, result, max_steps, trace_dir, on_event, loop=_run_graph_loop)
    return result
