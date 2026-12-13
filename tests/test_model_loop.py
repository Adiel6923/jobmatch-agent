"""Automated tests for the LangGraph model-tools loop (src/model_loop_graph.py)."""

from __future__ import annotations

from langgraph.types import Command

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
        "submitApplication": lambda **kwargs: {"application_id": "APP-1", "status": "SUBMITTED", **kwargs},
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


def test_model_loop_enforces_budget_on_batch_tool_calls():
    executed = []
    tools = _mock_tools()
    orig_parse = tools["parseResume"]
    orig_search = tools["searchJobs"]
    orig_score = tools["calculateMatchScore"]
    tools["parseResume"] = lambda **kw: (executed.append("parseResume"), orig_parse(**kw))[1]
    tools["searchJobs"] = lambda **kw: (executed.append("searchJobs"), orig_search(**kw))[1]
    tools["calculateMatchScore"] = lambda **kw: (executed.append("calculateMatchScore"), orig_score(**kw))[1]

    def batch_model(state):
        return {
            "tool_calls": [
                {"id": "c1", "name": "parseResume", "args": {"file_path": "data/synthetic_resumes/resume_backend_tlv.txt"}},
                {"id": "c2", "name": "searchJobs", "args": {"role": "Backend", "location": "Tel Aviv"}},
                {"id": "c3", "name": "calculateMatchScore", "args": {"candidate_skills": ["Python"], "candidate_exp": 3, "job_id": "JOB-104"}},
            ],
            "content": "",
        }

    graph = build_model_loop_graph(tools=tools, api_key="", model_fn=batch_model)
    out = graph.invoke(
        new_loop_input("הרץ הכול בבת אחת", max_steps=2),
        {"configurable": {"thread_id": "loop-batch-budget"}},
    )
    assert out["status"] == "STOPPED_BUDGET"
    assert out["step"] == 2
    assert executed == ["parseResume", "searchJobs"]
    assert "TOOL_NODE:BUDGET_EXHAUSTED" in out["trace"]


def test_model_loop_enforces_approval_interrupt_before_write():
    submitted = []
    tools = _mock_tools()
    tools["submitApplication"] = lambda **kw: (submitted.append(kw), {"application_id": "APP-99", "status": "SUBMITTED"})[1]

    def write_model(state):
        if any(r["tool"] == "submitApplication" for r in state["results"]):
            return {"tool_calls": [], "content": "המועמדות הוגשה."}
        return {
            "tool_calls": [
                {
                    "id": "w1",
                    "name": "submitApplication",
                    "args": {
                        "candidate_id": "CAND-001",
                        "job_id": "JOB-104",
                        "score": 95,
                        "cover_letter": "Hi",
                        "user_approved": False,
                    },
                }
            ],
            "content": "",
        }

    graph = build_model_loop_graph(tools=tools, api_key="", model_fn=write_model)

    # Rejection path: pauses before write, never executes submitApplication
    cfg_rej = {"configurable": {"thread_id": "loop-write-reject"}}
    graph.invoke(new_loop_input("הגש מועמדות"), cfg_rej)
    assert submitted == []
    out_rej = graph.invoke(Command(resume=False), cfg_rej)
    assert submitted == []
    assert out_rej["status"] == "DONE"
    assert "AWAIT_APPROVAL:REJECTED" in out_rej["trace"]

    # Approval path: executes only after explicit Command(resume=True) with user_approved=True
    cfg_ok = {"configurable": {"thread_id": "loop-write-approve"}}
    graph.invoke(new_loop_input("הגש מועמדות"), cfg_ok)
    assert submitted == []
    out_ok = graph.invoke(Command(resume=True), cfg_ok)
    assert len(submitted) == 1
    assert submitted[0]["user_approved"] is True
    assert "AWAIT_APPROVAL:APPROVED" in out_ok["trace"]
