"""Milestone 2 automated tests for the LangGraph JobMatch Agent.

Covers all 4 required paths (zero API key, deterministic):
1. Success path (existing data + approval gate)
2. Missing info path (interrupt + Command(resume=...))
3. Transient failure path (bounded retry -> success, and bounded retry -> FAILED)
4. Step budget exhaustion path (STOPPED_BUDGET)
Plus: Lesson 4 table parity, rejected approval, loop detection, thread_id isolation, recursion_limit.
"""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

import src.state_machine as l4
from src.graph import (
    AFTER_APPROVAL,
    AFTER_CLASSIFY,
    AFTER_EXECUTE,
    build_graph,
    config,
    get_mermaid_diagram,
    new_input,
    question_of,
)
from src.state_machine import MAX_ATTEMPTS, S, TRANSITIONS, ToolError, flaky


def _mock_tools():
    """[MOCK] Deterministic wrappers mimicking the 4 approved JobMatch Agent tools."""
    def parse_resume(file_path: str):
        if "missing" in file_path:
            raise ToolError(code="file_not_found", retryable=False)
        return {
            "candidate_id": "CAND-001",
            "skills": ["Python", "SQL", "FastAPI", "Docker"],
            "years_exp": 3,
            "roles_mentioned": ["Backend Developer"],
        }

    def search_jobs(role: str, location: str, max_results: int = 3):
        return {
            "jobs": [
                {"job_id": "JOB-104", "title": "Backend Developer", "location": location, "company_size": 180},
                {"job_id": "JOB-105", "title": "Backend Developer", "location": location, "company_size": 15},
            ][:max_results]
        }

    def calculate_match_score(candidate_skills: list, candidate_exp: int, job_id: str):
        return {
            "job_id": job_id,
            "job_title": "Backend Developer",
            "score": 92,
            "matched_skills": ["Python", "SQL", "FastAPI"],
            "missing_skills": [],
        }

    def submit_application(candidate_id: str, job_id: str, score: int, cover_letter: str, user_approved: bool):
        if not user_approved or score < 70:
            raise ToolError(code="unauthorized_submission", retryable=False)
        return {
            "application_id": f"APP-{candidate_id}-{job_id}",
            "job_id": job_id,
            "status": "SUBMITTED",
        }

    return {
        "parseResume": parse_resume,
        "searchJobs": search_jobs,
        "calculateMatchScore": calculate_match_score,
        "submitApplication": submit_application,
    }


# ------------------------------------------------------------ 0. Structural parity with Lesson 4
def test_graph_matches_lesson4_transitions_table():
    """Verifies that LangGraph conditional edge maps match the Lesson 4 TRANSITIONS table."""
    for src, path_map in (
        (S.CLASSIFY, AFTER_CLASSIFY),
        (S.EXECUTE, AFTER_EXECUTE),
        (S.AWAIT_APPROVAL, AFTER_APPROVAL),
    ):
        expected = {e.value: nxt.value.lower() for (s, e), nxt in TRANSITIONS.items() if s == src}
        assert path_map == expected, f"{src.value}: {path_map} != {expected}"

    for src, target in ((S.ASK_USER, "classify"), (S.PLAN, "execute")):
        targets = [nxt.value.lower() for (s, _), nxt in TRANSITIONS.items() if s == src]
        assert targets == [target]

    mermaid = get_mermaid_diagram()
    assert "classify" in mermaid and "execute" in mermaid and "await_approval" in mermaid


# ------------------------------------------------------------ 1. Path 1: Success (existing data)
def test_path_1_success_with_approval_gate():
    graph = build_graph(tools=_mock_tools(), checkpointer=InMemorySaver())
    cfg = config("t-success")

    # Runs parseResume -> searchJobs -> calculateMatchScore -> pauses at await_approval
    paused = graph.invoke(
        new_input("חפש לי משרת Backend ב-Tel Aviv לפי data/resume_valid.txt"),
        cfg,
    )
    assert question_of(paused) is not None
    assert "submitApplication" in question_of(paused)
    assert graph.get_state(cfg).next == ("await_approval",)
    # Verify write tool did NOT run before approval
    assert not any(r.get("tool") == "submitApplication" for r in graph.get_state(cfg).values["results"])

    # Resume with explicit human approval
    done = graph.invoke(Command(resume=True), cfg)
    assert done["status"] == "DONE"
    assert done["step"] == 4
    assert len(done["results"]) == 4  # Reducer appended all 4 tool results
    assert any(r.get("tool") == "submitApplication" and r.get("status") == "SUBMITTED" for r in done["results"])
    assert "AWAIT_APPROVAL:APPROVED" in done["trace"]
    assert done["trace"][-1] == "RESPOND:ANSWER_SENT"


def test_rejected_approval_does_not_submit():
    graph = build_graph(tools=_mock_tools(), checkpointer=InMemorySaver())
    cfg = config("t-reject")

    graph.invoke(new_input("חפש משרת Backend ב-Tel Aviv לפי data/resume_valid.txt"), cfg)
    done = graph.invoke(Command(resume=False), cfg)

    assert done["status"] == "DONE"
    assert not any(r.get("tool") == "submitApplication" for r in done["results"])
    assert "AWAIT_APPROVAL:REJECTED" in done["trace"]
    assert "לא הוגשה" in done["answer"]


# ------------------------------------------------------------ 2. Path 2: Missing info (interrupt + resume)
def test_path_2_missing_info_interrupt_and_resume():
    graph = build_graph(tools=_mock_tools(), checkpointer=InMemorySaver())
    cfg = config("t-missing-info")

    # Missing role and location -> must pause in ask_user via interrupt()
    paused = graph.invoke(new_input("חפש לי משרה לפי data/resume_valid.txt"), cfg)
    q = question_of(paused)
    assert q is not None and "חסרים פרטים" in q
    assert paused["step"] == 0
    assert graph.get_state(cfg).next == ("ask_user",)

    # Resume with missing slots -> proceeds to approval gate
    paused_approval = graph.invoke(Command(resume="Backend ב-Tel Aviv"), cfg)
    assert question_of(paused_approval) is not None
    assert graph.get_state(cfg).next == ("await_approval",)

    # Approve submission -> completes
    done = graph.invoke(Command(resume=True), cfg)
    assert done["status"] == "DONE"
    assert "ASK_USER:USER_REPLIED" in done["trace"]
    assert done["user_texts"] == ["חפש לי משרה לפי data/resume_valid.txt", "Backend ב-Tel Aviv"]


# ------------------------------------------------------------ 3. Path 3: Transient failure (retry -> success / FAILED)
def test_path_3_transient_error_retried_then_succeeds():
    tools = _mock_tools()
    tools["searchJobs"] = flaky(fail_times=2, tool=tools["searchJobs"], code="transient_network_timeout")
    graph = build_graph(tools=tools, checkpointer=InMemorySaver())
    cfg = config("t-transient-recover")

    paused = graph.invoke(new_input("Backend ב-Tel Aviv לפי data/resume_valid.txt", max_steps=10), cfg)
    assert graph.get_state(cfg).next == ("await_approval",)
    done = graph.invoke(Command(resume=True), cfg)

    assert done["status"] == "DONE"
    assert done["trace"].count("EXECUTE:STEP_RETRY") == 2
    assert done["step"] == 6  # 1 parse + 2 failed searches + 1 ok search + 1 score + 1 submit


def test_path_3b_transient_error_exhausts_retries_and_fails():
    tools = _mock_tools()
    tools["searchJobs"] = flaky(fail_times=99, tool=tools["searchJobs"], code="transient_503")
    graph = build_graph(tools=tools, checkpointer=InMemorySaver())

    out = graph.invoke(
        new_input("Backend ב-Tel Aviv לפי data/resume_valid.txt", max_steps=10),
        config("t-transient-fail"),
    )
    assert out["status"] == "FAILED"
    assert out["trace"].count("EXECUTE:STEP_RETRY") == MAX_ATTEMPTS - 1
    assert out["trace"][-2:] == ["EXECUTE:STEP_FAILED", "FAILED"]


# ------------------------------------------------------------ 4. Path 4: Step budget exhaustion
def test_path_4_budget_exhaustion():
    tools = _mock_tools()
    tools["searchJobs"] = flaky(fail_times=99, tool=tools["searchJobs"], code="transient_timeout")
    graph = build_graph(tools=tools, checkpointer=InMemorySaver())

    out = graph.invoke(
        new_input("Backend ב-Tel Aviv לפי data/resume_valid.txt", max_steps=2),
        config("t-budget"),
    )
    assert out["status"] == "STOPPED_BUDGET"
    assert out["step"] == 2
    assert out["trace"][-2:] == ["EXECUTE:BUDGET_EXHAUSTED", "STOPPED_BUDGET"]


# ------------------------------------------------------------ 5. Checkpointer thread isolation, loop & recursion_limit
def test_checkpointer_two_threads_do_not_mix_state():
    graph = build_graph(tools=_mock_tools(), checkpointer=InMemorySaver())
    cfg_a = config("thread-alpha")
    cfg_b = config("thread-beta")

    # Thread A pauses for missing info
    graph.invoke(new_input("חפש לי משרה לפי data/resume_valid.txt"), cfg_a)
    assert graph.get_state(cfg_a).next == ("ask_user",)

    # Thread B runs independently to completion (with rejection)
    graph.invoke(new_input("Backend ב-Haifa לפי data/resume_valid.txt"), cfg_b)
    out_b = graph.invoke(Command(resume=False), cfg_b)
    assert out_b["status"] == "DONE"
    assert out_b["slots"]["location"] == "Haifa"

    # Thread A resumes with its own reply without contamination from Thread B
    graph.invoke(Command(resume="Backend ב-Tel Aviv"), cfg_a)
    out_a = graph.invoke(Command(resume=True), cfg_a)
    assert out_a["status"] == "DONE"
    assert out_a["slots"]["location"] == "Tel Aviv"
    assert out_a["user_texts"] == ["חפש לי משרה לפי data/resume_valid.txt", "Backend ב-Tel Aviv"]
    assert out_b["user_texts"] == ["Backend ב-Haifa לפי data/resume_valid.txt"]


def test_repeated_call_detected_as_loop(monkeypatch):
    real_make_plan = l4.make_plan

    def faulty_plan(run, tools):
        event, upd = real_make_plan(run, tools)
        return event, {**upd, "plan": [upd["plan"][0], upd["plan"][0]]}

    monkeypatch.setattr(l4, "make_plan", faulty_plan)
    graph = build_graph(tools=_mock_tools(), checkpointer=InMemorySaver())
    out = graph.invoke(
        new_input("Backend ב-Tel Aviv לפי data/resume_valid.txt", max_steps=10),
        config("t-loop"),
    )
    assert out["status"] == "STOPPED_LOOP"
    assert out["trace"][-2:] == ["EXECUTE:LOOP_DETECTED", "STOPPED_LOOP"]


def test_recursion_limit_safety_net():
    graph = build_graph(tools=_mock_tools(), checkpointer=InMemorySaver())
    with pytest.raises(GraphRecursionError):
        graph.invoke(
            new_input("Backend ב-Tel Aviv לפי data/resume_valid.txt"),
            config("t-recursion", recursion_limit=3),
        )
