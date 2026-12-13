"""Automated tests for the LangGraph model-tools loop (src/model_loop_graph.py)."""

from __future__ import annotations

from src.model_loop_graph import build_model_loop_graph, new_loop_input
from src.state_machine import ToolError


def _mock_tools():
    return {
        "parseResume": lambda file_path: {
            "candidate_id": "CAND-001",
            "skills": ["Python", "SQL", "FastAPI"],
            "years_exp": 3,
        },
        "searchJobs": lambda role, location, max_results=3: {
            "jobs": [{"job_id": "JOB-104", "title": role, "location": location}]
        },
        "calculateMatchScore": lambda candidate_skills, candidate_exp, job_id: {
            "job_id": job_id,
            "score": 95,
        },
        "submitApplication": lambda **kwargs: {"application_id": "APP-1", "status": "SUBMITTED"},
    }


def test_model_loop_runs_tools_and_finishes():
    graph = build_model_loop_graph(tools=_mock_tools(), api_key="")
    out = graph.invoke(
        new_loop_input("מצא לי משרת Backend מתאימה לפי קורות החיים שלי"),
        {"configurable": {"thread_id": "loop-success"}},
    )
    assert out["status"] == "DONE"
    assert out["model_mode"] == "mock"
    assert out["step"] == 3
    assert [r["tool"] for r in out["results"]] == ["parseResume", "searchJobs", "calculateMatchScore"]
    assert "JOB-104" in out["answer"] and "95" in out["answer"]


def test_model_loop_returns_tool_error_to_model():
    tools = _mock_tools()

    def broken_parse(file_path):
        raise ToolError(code="file_not_found", retryable=False)

    tools["parseResume"] = broken_parse
    graph = build_model_loop_graph(tools=tools, api_key="")
    out = graph.invoke(
        new_loop_input("מצא לי משרה"),
        {"configurable": {"thread_id": "loop-error"}},
    )
    assert out["status"] == "DONE"
    assert out["step"] == 1
    assert "file_not_found" in out["answer"]
    assert "TOOL_NODE:parseResume:ERROR(file_not_found)" in out["trace"]


def test_model_loop_stops_on_step_budget():
    graph = build_model_loop_graph(tools=_mock_tools(), api_key="")
    out = graph.invoke(
        new_loop_input("מצא לי משרה", max_steps=1),
        {"configurable": {"thread_id": "loop-budget"}},
    )
    assert out["status"] == "STOPPED_BUDGET"
    assert out["step"] == 1
    assert out["trace"][-1] == "STOPPED_BUDGET"
