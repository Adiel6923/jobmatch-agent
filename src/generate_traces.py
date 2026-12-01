"""Regenerate the trace files in docs/traces/ from real runs of the agent.

Usage (from the repository root):
    python -m src.generate_traces            # mock model (default, no key, deterministic)
    python -m src.generate_traces --real     # Gemini, if GEMINI_API_KEY is set (else falls back to mock)

Writes:
    docs/traces/trace_success.json            two turns: recommendation -> user approval -> submission
    docs/traces/trace_transient_failure.json  searchJobs keeps failing; retry exhausted; controlled stop
    docs/traces/trace_transient_recovered.json searchJobs fails once; the retry succeeds; run continues
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Dict

from src.agent import JobMatchAgent
from src.llm_client import create_llm_client
from src.state import SessionStore
from src.tools import ToolRegistry

ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = ROOT / "docs" / "traces"
RESUME = ROOT / "data" / "synthetic_resumes" / "resume_backend_haifa.txt"


def _write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}  stop_reasons={[t['stop_reason'] for t in payload['turns']]}")


def generate(prefer_real: bool = False, out_dir: Path = TRACES_DIR) -> Dict[str, Dict[str, Any]]:
    llm = create_llm_client(prefer_real=prefer_real)
    # Applications are written to a temporary file so data/ is never modified by this script.
    tmp_apps = Path(tempfile.mkdtemp()) / "applications_history.json"
    results: Dict[str, Dict[str, Any]] = {}

    # 1. Successful run (two turns in the same session, with the approval gate in between)
    agent = JobMatchAgent(tool_registry=ToolRegistry(applications_file=tmp_apps),
                          session_store=SessionStore(), llm_client=llm)
    turn1 = agent.run(session_id="trace-success", user_request="חפש לי משרת Backend בחיפה",
                      resume_path=str(RESUME), requested_role="Backend Python",
                      requested_location="חיפה", user_approved=False)
    turn2 = agent.run(session_id="trace-success", user_request="מאשר הגשה למשרה המומלצת",
                      user_approved=True)
    results["trace_success.json"] = {
        "scenario": "successful run: recommendation, explicit user approval, submission",
        "llm_mode": llm.mode,
        "turns": [turn1["trace"], turn2["trace"]],
    }

    # 2. Transient failure that does not recover (initial attempt + 1 retry both fail)
    registry = ToolRegistry(applications_file=tmp_apps)
    registry.set_mock_transient_failures("searchJobs", 5)  # [MOCK] fault injection
    agent = JobMatchAgent(tool_registry=registry, session_store=SessionStore(), llm_client=llm)
    failed = agent.run(session_id="trace-transient-failure", user_request="חפש לי משרת Backend בחיפה",
                       resume_path=str(RESUME), requested_role="Backend Python", requested_location="חיפה")
    results["trace_transient_failure.json"] = {
        "scenario": "[MOCK] searchJobs times out on every attempt; retry exhausted; agent stops in a controlled way",
        "llm_mode": llm.mode,
        "turns": [failed["trace"]],
    }

    # 3. Transient failure that recovers on the retry
    registry = ToolRegistry(applications_file=tmp_apps)
    registry.set_mock_transient_failures("searchJobs", 1)  # [MOCK] fault injection
    agent = JobMatchAgent(tool_registry=registry, session_store=SessionStore(), llm_client=llm)
    recovered = agent.run(session_id="trace-transient-recovered", user_request="חפש לי משרת Backend בחיפה",
                          resume_path=str(RESUME), requested_role="Backend Python", requested_location="חיפה")
    results["trace_transient_recovered.json"] = {
        "scenario": "[MOCK] searchJobs fails once; the automatic retry succeeds and the run continues",
        "llm_mode": llm.mode,
        "turns": [recovered["trace"]],
    }

    for name, payload in results.items():
        _write(out_dir / name, payload)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", action="store_true", help="use Gemini if GEMINI_API_KEY is set")
    generate(prefer_real=parser.parse_args().real)
