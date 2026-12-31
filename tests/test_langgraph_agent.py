"""Tests for the optional LangGraph backend."""

import json

import pytest

pytest.importorskip("langgraph.graph")

from gta.langgraph_agent import run_langgraph_agent
from gta.llm import LLMError, MockLLM, QuotaExhausted


def test_graph_executes_and_caches_tools_with_trace(tmp_path, monkeypatch):
    executed = []
    events = []

    def call(name, args):
        executed.append((name, args))
        return {"summary": {"count": 42}, "outputs": {}}, json.loads(args)

    monkeypatch.setattr("gta.tools.registry.call_validated", call)
    calls = [
        {"name": "inspect_file", "arguments": {"path": "a", "x": 1}},
        {"name": "inspect_file", "arguments": {"x": 1, "path": "a"}},
    ]
    result = run_langgraph_agent(
        "task",
        MockLLM.from_calls(calls, "found {r0.summary.count}"),
        trace_dir=tmp_path,
        on_event=events.append,
    )
    assert result.answer == "found 42"
    assert result.n_steps == 3 and result.n_duplicate_calls == 1 and len(executed) == 1
    assert [event["type"] for event in events] == ["tool", "tool", "answer"]
    trace = [json.loads(line) for line in result.trace_path.read_text().splitlines()]
    assert [event["type"] for event in trace] == ["start", "llm", "tool", "llm", "tool", "llm", "end"]


@pytest.mark.parametrize("steps", [0, 1, 3])
def test_graph_respects_step_limit(tmp_path, steps):
    call = {"tool_calls": [{"name": "inspect_file", "arguments": {"path": "missing"}}]}
    result = run_langgraph_agent("task", MockLLM([call] * 4), max_steps=steps, trace_dir=tmp_path)
    assert result.stopped == "max_steps" and result.n_steps == steps
    assert len(result.calls) == steps


def test_graph_stops_repeated_invalid_calls(tmp_path):
    bad = {"tool_calls": [{"name": "filter_vcf", "arguments": {"min_qual": 1}}]}
    llm = MockLLM([bad] * 4)
    result = run_langgraph_agent("task", llm, trace_dir=tmp_path)
    assert result.stopped == "repeated_validation_error"
    assert len(result.calls) == 3 and "vcf" in result.answer


def test_graph_skips_remaining_calls_after_validation_guard(tmp_path):
    bad = {"name": "filter_vcf", "arguments": {"min_qual": 1}}
    llm = MockLLM(
        [
            {"tool_calls": [bad, bad, bad, {"name": "inspect_file", "arguments": {"path": "missing"}}]},
            {"content": "missing vcf argument"},
        ]
    )
    result = run_langgraph_agent("task", llm, trace_dir=tmp_path)
    assert result.stopped == "repeated_validation_error" and len(result.calls) == 3
    tool_messages = [message for message in result.messages if message["role"] == "tool"]
    assert json.loads(tool_messages[-1]["content"])["kind"] == "skipped"


@pytest.mark.parametrize("error", [LLMError("unavailable"), QuotaExhausted("quota")])
def test_graph_handles_llm_errors(tmp_path, error):
    class FailedLLM:
        model = "mock"

        def chat(self, messages, tools):
            raise error

    if isinstance(error, QuotaExhausted):
        with pytest.raises(QuotaExhausted):
            run_langgraph_agent("task", FailedLLM(), trace_dir=tmp_path)
    else:
        result = run_langgraph_agent("task", FailedLLM(), trace_dir=tmp_path)
        assert result.stopped == "llm_error" and result.llm_error is error


def test_graph_verifier_revision_uses_graph(tmp_path, monkeypatch):
    def call(name, args):
        path = json.loads(args)["path"]
        if path.endswith("counts_v2.tsv"):
            return {"error": f"File not found: {path}", "kind": "tool_error"}, None
        return {"summary": {"n_rows": 12}}, {"path": path}

    monkeypatch.setattr("gta.tools.registry.call_validated", call)

    def fail_native(*args, **kwargs):
        raise AssertionError("revision must use LangGraph")

    monkeypatch.setattr("gta.agent._run_loop", fail_native)
    llm = MockLLM.from_calls(
        [
            {"name": "inspect_file", "arguments": {"path": "data/rnaseq/counts_v2.tsv"}},
            {"name": "inspect_file", "arguments": {"path": "data/rnaseq/counts.tsv"}},
        ],
        "The file has 12 rows.",
    )
    llm.steps.append({"content": "counts_v2.tsv was not found, so I inspected counts.tsv: 12 rows."})
    result = run_langgraph_agent(
        "Inspect data/rnaseq/counts_v2.tsv and tell me what it contains.",
        llm,
        trace_dir=tmp_path,
        verifier="rules",
    )
    assert result.verifier_issues == ["input_substitution"]
    assert result.verifier_issues_after == [] and result.n_revisions == 1
    assert result.extra_llm_calls == 1 and "counts_v2.tsv" in result.answer
