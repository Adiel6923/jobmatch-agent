"""Generates Milestone 2 execution trace files (stream updates) for all 4 paths + checkpointer demo.

Run from repo root:
    python -m src.generate_m2_traces
"""

from __future__ import annotations

import inspect
import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.graph import build_graph, collect_stream_updates, config, get_mermaid_diagram, new_input
from src.state_machine import build_tools, flaky
from src.tools import ToolRegistry

TRACES_DIR = Path("docs/traces")
RESUME_PATH = "data/synthetic_resumes/resume_backend_tlv.txt"


def _isolated_tools(tmp_dir: Path, name: str) -> Dict[str, Callable[..., Dict[str, Any]]]:
    """Creates a ToolRegistry with an isolated applications store per trace scenario."""
    app_file = tmp_dir / f"applications_{name}.json"
    params = inspect.signature(ToolRegistry.__init__).parameters
    kwargs: Dict[str, Any] = {}
    for key in ("applications_path", "applications_file", "apps_path", "output_path"):
        if key in params:
            kwargs[key] = str(app_file)
            break
    reg = ToolRegistry(**kwargs)
    for attr in ("applications_path", "applications_file", "apps_path"):
        if hasattr(reg, attr):
            setattr(reg, attr, app_file if isinstance(getattr(reg, attr), Path) else str(app_file))
    return build_tools(registry=reg)


def _write_json(filename: str, payload: Dict[str, Any]) -> None:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    path = TRACES_DIR / filename
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


def generate_all_traces() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Success path (existing data -> pause for approval -> resume True -> DONE)
        g1 = build_graph(tools=_isolated_tools(tmp_dir, "success"), checkpointer=InMemorySaver())
        c1 = config("trace-success")
        part1 = collect_stream_updates(g1, new_input(f"חפש לי משרת Backend ב-Tel Aviv לפי {RESUME_PATH}"), c1)
        part2 = collect_stream_updates(g1, Command(resume=True), c1)
        final1 = g1.get_state(c1).values
        _write_json("m2_trace_success.json", {
            "path": "1_success",
            "thread_id": "trace-success",
            "phase_1_until_approval_interrupt": part1,
            "phase_2_after_resume_true": part2,
            "final_status": final1.get("status"),
            "steps_used": final1.get("step"),
            "trace": final1.get("trace"),
            "answer": final1.get("answer"),
        })

        # 2. Missing info path (interrupt in ask_user -> resume with missing slots -> approval -> DONE)
        g2 = build_graph(tools=_isolated_tools(tmp_dir, "missing_info"), checkpointer=InMemorySaver())
        c2 = config("trace-missing-info")
        p2_a = collect_stream_updates(g2, new_input(f"חפש לי משרה לפי {RESUME_PATH}"), c2)
        p2_b = collect_stream_updates(g2, Command(resume="Backend ב-Tel Aviv"), c2)
        p2_c = collect_stream_updates(g2, Command(resume=True), c2)
        final2 = g2.get_state(c2).values
        _write_json("m2_trace_missing_info.json", {
            "path": "2_missing_info",
            "thread_id": "trace-missing-info",
            "phase_1_ask_user_interrupt": p2_a,
            "phase_2_after_user_reply_until_approval": p2_b,
            "phase_3_after_approval": p2_c,
            "final_status": final2.get("status"),
            "steps_used": final2.get("step"),
            "trace": final2.get("trace"),
            "answer": final2.get("answer"),
        })

        # 3. Transient failure path (2 transient retries -> recovers and completes)
        tools3 = _isolated_tools(tmp_dir, "transient_failure")
        tools3["searchJobs"] = flaky(fail_times=2, tool=tools3["searchJobs"], code="transient_timeout")
        g3 = build_graph(tools=tools3, checkpointer=InMemorySaver())
        c3 = config("trace-transient-failure")
        p3_a = collect_stream_updates(g3, new_input(f"Backend ב-Tel Aviv לפי {RESUME_PATH}", max_steps=10), c3)
        p3_b = collect_stream_updates(g3, Command(resume=True), c3)
        final3 = g3.get_state(c3).values
        _write_json("m2_trace_transient_failure.json", {
            "path": "3_transient_failure_recovery",
            "thread_id": "trace-transient-failure",
            "phase_1_with_retries_until_approval": p3_a,
            "phase_2_after_approval": p3_b,
            "final_status": final3.get("status"),
            "steps_used": final3.get("step"),
            "trace": final3.get("trace"),
            "answer": final3.get("answer"),
        })

        # 4. Budget exhaustion path (max_steps=2 -> STOPPED_BUDGET)
        tools4 = _isolated_tools(tmp_dir, "budget_exhausted")
        tools4["searchJobs"] = flaky(fail_times=99, tool=tools4["searchJobs"], code="transient_timeout")
        g4 = build_graph(tools=tools4, checkpointer=InMemorySaver())
        c4 = config("trace-budget-exhausted")
        p4 = collect_stream_updates(g4, new_input(f"Backend ב-Tel Aviv לפי {RESUME_PATH}", max_steps=2), c4)
        final4 = g4.get_state(c4).values
        _write_json("m2_trace_budget_exhausted.json", {
            "path": "4_budget_exhausted",
            "thread_id": "trace-budget-exhausted",
            "stream_updates": p4,
            "final_status": final4.get("status"),
            "steps_used": final4.get("step"),
            "max_steps": final4.get("max_steps"),
            "trace": final4.get("trace"),
            "answer": final4.get("answer"),
        })

        # 5. Checkpointer demo: 2 isolated threads + checkpoint history
        g5 = build_graph(tools=_isolated_tools(tmp_dir, "checkpointer"), checkpointer=InMemorySaver())
        ca, cb = config("demo-thread-A"), config("demo-thread-B")
        g5.invoke(new_input(f"חפש לי משרה לפי {RESUME_PATH}"), ca)
        g5.invoke(new_input(f"Backend ב-Tel Aviv לפי {RESUME_PATH}"), cb)
        out_b = g5.invoke(Command(resume=False), cb)
        g5.invoke(Command(resume="Backend ב-Tel Aviv"), ca)
        out_a = g5.invoke(Command(resume=True), ca)
        _write_json("m2_trace_checkpointer_threads.json", {
            "demo": "checkpointer_thread_isolation",
            "thread_A_checkpoints": len(list(g5.get_state_history(ca))),
            "thread_B_checkpoints": len(list(g5.get_state_history(cb))),
            "thread_A_final": {"status": out_a["status"], "user_texts": out_a["user_texts"], "answer": out_a["answer"]},
            "thread_B_final": {"status": out_b["status"], "user_texts": out_b["user_texts"], "answer": out_b["answer"]},
            "mermaid_diagram": get_mermaid_diagram(),
        })


if __name__ == "__main__":
    generate_all_traces()
