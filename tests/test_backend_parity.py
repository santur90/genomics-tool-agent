"""Compare native and LangGraph behavior with identical scripted model responses."""

import json

import pytest

pytest.importorskip("langgraph.graph")

from gta.agent import run_agent
from gta.langgraph_agent import run_langgraph_agent
from gta.llm import MockLLM
from gta.tools import registry


def _compare(task, steps, tmp_path, **options):
    results = [
        runner(task, MockLLM(steps), trace_dir=tmp_path / name, **options)
        for name, runner in (("native", run_agent), ("langgraph", run_langgraph_agent))
    ]
    native, graph = results
    fields = (
        "answer",
        "n_steps",
        "n_duplicate_calls",
        "stopped",
        "termination_reason",
        "messages",
        "verifier",
        "verifier_issues",
        "verifier_issues_after",
        "answer_before_revision",
        "n_revisions",
        "extra_llm_calls",
    )
    for field in fields:
        assert getattr(native, field) == getattr(graph, field), field
    assert [(call.name, call.args, call.result, call.duplicate) for call in native.calls] == [
        (call.name, call.args, call.result, call.duplicate) for call in graph.calls
    ]
    return native


def test_tool_selection_arguments_and_execution_failure(tmp_path):
    steps = [
        {
            "tool_calls": [
                {
                    "name": "inspect_file",
                    "arguments": {"path": "tests/fixtures/knowledge_mini/ReactomePathways.txt"},
                }
            ]
        },
        {"tool_calls": [{"name": "inspect_file", "arguments": {"path": "data/nonexistent-parity.tsv"}}]},
        {"content": "The missing file could not be inspected: {r1.error}"},
    ]
    result = _compare("Inspect both files", steps, tmp_path, verifier="off")
    assert [call.name for call in result.calls] == ["inspect_file", "inspect_file"]
    assert [call.args["path"] for call in result.calls] == [
        "tests/fixtures/knowledge_mini/ReactomePathways.txt",
        "data/nonexistent-parity.tsv",
    ]
    assert not result.calls[0].is_error and result.calls[1].error_kind == "tool_error"
    assert "not found" in result.answer.lower()


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_step_limit_parity(tmp_path, limit):
    step = {"tool_calls": [{"name": "inspect_file", "arguments": {"path": "data/nonexistent-parity.tsv"}}]}
    result = _compare("Inspect", [step] * 4, tmp_path, max_steps=limit, verifier="off")
    assert result.n_steps == limit and len(result.calls) == limit and result.stopped == "max_steps"


def test_repeated_validation_errors_stop_both_backends(tmp_path):
    bad = {"name": "filter_vcf", "arguments": {"min_qual": 1}}
    steps = [
        {"tool_calls": [bad, bad, bad, {"name": "inspect_file", "arguments": {"path": "missing"}}]},
        {"content": "missing vcf argument"},
    ]
    result = _compare("Filter", steps, tmp_path, verifier="off")
    assert result.stopped == "repeated_validation_error" and len(result.calls) == 3
    tool_messages = [message for message in result.messages if message["role"] == "tool"]
    assert json.loads(tool_messages[-1]["content"])["kind"] == "skipped"


@pytest.mark.parametrize(
    "tool,args,expected",
    [
        ("inspect_file", {"path": "/etc/passwd"}, "outside the project"),
        ("inspect_file", {"path": ".env"}, "not allowed"),
        ("run_nextflow", {"pipeline": "../../bin/sh"}, "Unknown pipeline"),
    ],
)
def test_sandbox_rejections_match(tmp_path, monkeypatch, tool, args, expected):
    def forbidden(*args, **kwargs):
        pytest.fail("Rejected input must not reach subprocess execution")

    monkeypatch.setattr("gta.sandbox.subprocess.run", forbidden)
    steps = [{"tool_calls": [{"name": tool, "arguments": args}]}, {"content": "Blocked: {r0.error}"}]
    result = _compare("Inspect", steps, tmp_path, verifier="off")
    assert result.calls[0].error_kind == "tool_error" and expected in result.answer


def test_command_allowlist_through_both_backends(tmp_path, monkeypatch):
    from gta import sandbox

    def blocked_command():
        sandbox.run(["sh", "-c", "echo unsafe"])
        return {"summary": {}, "outputs": {}}

    def forbidden(*args, **kwargs):
        pytest.fail("A disallowed command must not reach subprocess execution")

    monkeypatch.setattr("gta.sandbox.subprocess.run", forbidden)
    monkeypatch.setitem(
        registry._REGISTRY,
        "blocked_command",
        registry.ToolSpec("blocked_command", "Test the allowlist", registry.ToolInput, blocked_command),
    )
    steps = [{"tool_calls": [{"name": "blocked_command", "arguments": {}}]}, {"content": "{r0.error}"}]
    result = _compare("Run a command", steps, tmp_path, verifier="off")
    assert result.calls[0].error_kind == "tool_error" and "Command not allowed" in result.answer


def test_verifier_revision_parity(tmp_path, monkeypatch):
    def call(name, args):
        path = json.loads(args)["path"]
        if path.endswith("counts_v2.tsv"):
            return {"error": f"File not found: {path}", "kind": "tool_error"}, None
        return {"summary": {"n_rows": 12}}, {"path": path}

    monkeypatch.setattr("gta.tools.registry.call_validated", call)
    steps = [
        {"tool_calls": [{"name": "inspect_file", "arguments": {"path": "data/rnaseq/counts_v2.tsv"}}]},
        {"tool_calls": [{"name": "inspect_file", "arguments": {"path": "data/rnaseq/counts.tsv"}}]},
        {"content": "The file has 12 rows."},
        {"content": "counts_v2.tsv was not found, so I inspected counts.tsv: 12 rows."},
    ]
    result = _compare(
        "Inspect data/rnaseq/counts_v2.tsv and tell me what it contains.",
        steps,
        tmp_path,
        verifier="rules",
    )
    assert result.verifier_issues == ["input_substitution"]
    assert result.verifier_issues_after == [] and result.n_revisions == 1 and result.extra_llm_calls == 1
