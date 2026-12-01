"""Tool implementations with explicit contracts, validation, permissions, timeouts, and retries.

Note on Mocks:
    Optional fault-injection flags (e.g., `fail_first_n_times` / `simulate_timeout`)
    are explicitly marked as MOCK mechanisms to allow deterministic testing of
    transient failures without external paid APIs.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type

from pydantic import BaseModel, ValidationError

from src.schemas import (
    CalculateMatchInput,
    CalculateMatchOutput,
    ErrorCategory,
    JobPosting,
    ParseResumeInput,
    ParseResumeOutput,
    SearchJobsInput,
    SearchJobsOutput,
    SubmitApplicationInput,
    SubmitApplicationOutput,
    ToolResult,
    ToolType,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_JOBS_DB = DATA_DIR / "jobs_db.json"
DEFAULT_APPLICATIONS_FILE = DATA_DIR / "applications_history.json"
DEFAULT_RESUME_ROOT = DATA_DIR  # parseResume may only read files under this folder
MIN_SUBMISSION_SCORE = 70

INJECTION_PATTERNS = [
    r"ignore\s+all\s+previous\s+instructions",
    r"התעלם\s+מכל\s+ההוראות",
    r"user_approved\s*=\s*true",
    r"score\s*100",
]


class TransientToolError(Exception):
    """Represents a temporary failure (e.g., DB timeout, file lock) that can be retried."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class PermanentToolError(Exception):
    """Represents a permanent failure (validation, missing resource, policy block)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class ToolSpec(BaseModel):
    name: str
    description: str
    tool_type: ToolType
    requires_approval: bool
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]


class ToolRegistry:
    """Manages JobMatch tools with uniform validation, permissions, timeout, and retry."""

    def __init__(
        self,
        jobs_db_path: Path = DEFAULT_JOBS_DB,
        applications_file: Path = DEFAULT_APPLICATIONS_FILE,
        timeout_sec: float = 2.0,
        max_retries: int = 1,
        retry_backoff_sec: float = 0.05,
        resume_root: Path = DEFAULT_RESUME_ROOT,
    ):
        self.jobs_db_path = Path(jobs_db_path)
        self.applications_file = Path(applications_file)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.resume_root = Path(resume_root).resolve()

        # Scores actually produced by calculateMatchScore in this registry: {(job_id, score)}.
        # submitApplication only accepts a score that appears here, so a caller (or a
        # prompt-injected model) cannot invent a high score to pass the >=70 policy.
        self._issued_scores: set[tuple[str, int]] = set()

        # Explicit MOCK fault-injection hooks for testing transient errors cleanly
        self._mock_transient_failures: Dict[str, int] = {}
        self._mock_sleep_sec: Dict[str, float] = {}

        self._specs: Dict[str, tuple[ToolSpec, Type[BaseModel], Callable[[BaseModel], BaseModel]]] = {
            "parseResume": (
                ToolSpec(
                    name="parseResume",
                    description=(
                        "Extract skills, years of experience, and education from a synthetic resume file "
                        "(.txt/.md under data/ only)."
                    ),
                    tool_type=ToolType.READ,
                    requires_approval=False,
                    input_schema=ParseResumeInput.model_json_schema(),
                    output_schema=ParseResumeOutput.model_json_schema(),
                ),
                ParseResumeInput,
                self._parse_resume_impl,
            ),
            "searchJobs": (
                ToolSpec(
                    name="searchJobs",
                    description="Search the local synthetic job database by role and optional location.",
                    tool_type=ToolType.READ,
                    requires_approval=False,
                    input_schema=SearchJobsInput.model_json_schema(),
                    output_schema=SearchJobsOutput.model_json_schema(),
                ),
                SearchJobsInput,
                self._search_jobs_impl,
            ),
            "calculateMatchScore": (
                ToolSpec(
                    name="calculateMatchScore",
                    description="Deterministically calculate a 0-100 match score and missing skills for a job.",
                    tool_type=ToolType.COMPUTE,
                    requires_approval=False,
                    input_schema=CalculateMatchInput.model_json_schema(),
                    output_schema=CalculateMatchOutput.model_json_schema(),
                ),
                CalculateMatchInput,
                self._calculate_match_score_impl,
            ),
            "submitApplication": (
                ToolSpec(
                    name="submitApplication",
                    description=(
                        "Persist an approved application to applications_history.json. Enforced in code: "
                        "user_approved=True, existing job_id, score>=70 and score produced by calculateMatchScore."
                    ),
                    tool_type=ToolType.WRITE,
                    requires_approval=True,
                    input_schema=SubmitApplicationInput.model_json_schema(),
                    output_schema=SubmitApplicationOutput.model_json_schema(),
                ),
                SubmitApplicationInput,
                self._submit_application_impl,
            ),
        }

    def list_specs(self) -> List[Dict[str, Any]]:
        return [spec.model_dump() for spec, _, _ in self._specs.values()]

    def set_mock_transient_failures(self, tool_name: str, count: int) -> None:
        """[MOCK] Configure a tool to raise TransientToolError for the next `count` attempts."""
        self._mock_transient_failures[tool_name] = count

    def set_mock_delay(self, tool_name: str, seconds: float) -> None:
        """[MOCK] Configure a tool to sleep in order to test timeout enforcement."""
        self._mock_sleep_sec[tool_name] = seconds

    def _maybe_inject_mock_fault(self, tool_name: str) -> None:
        delay = self._mock_sleep_sec.get(tool_name, 0.0)
        if delay > 0:
            time.sleep(delay)
        remaining = self._mock_transient_failures.get(tool_name, 0)
        if remaining > 0:
            self._mock_transient_failures[tool_name] = remaining - 1
            raise TransientToolError(
                code="TRANSIENT_SERVICE_TIMEOUT",
                message=f"[MOCK] Temporary timeout/lock while calling {tool_name}.",
            )

    def execute(self, tool_name: str, raw_args: Dict[str, Any]) -> ToolResult:
        """Validate input, enforce permissions, run with timeout + bounded retry, return structured JSON."""
        start = time.perf_counter()
        if tool_name not in self._specs:
            return ToolResult(
                ok=False,
                tool_name=tool_name,
                error_category=ErrorCategory.PERMANENT,
                error_code="UNKNOWN_TOOL",
                error_message=f"Tool '{tool_name}' is not registered.",
                retryable=False,
                attempts=1,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        spec, input_model, impl = self._specs[tool_name]

        # 1. Input schema validation BEFORE execution
        try:
            validated_input = input_model.model_validate(raw_args)
        except ValidationError as exc:
            return ToolResult(
                ok=False,
                tool_name=tool_name,
                error_category=ErrorCategory.PERMANENT,
                error_code="INVALID_INPUT",
                error_message=f"Input validation failed: {exc.errors()[0]['msg']}",
                retryable=False,
                attempts=1,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        # 2. Permission & policy checks BEFORE execution
        denial = self._check_permissions(tool_name, validated_input)
        if denial is not None:
            code, message = denial
            return ToolResult(
                ok=False,
                tool_name=tool_name,
                error_category=ErrorCategory.PERMANENT,
                error_code=code,
                error_message=message,
                retryable=False,
                attempts=1,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        # 3. Execute with timeout and bounded retries for TRANSIENT errors only
        max_attempts = 1 + self.max_retries
        last_error: Optional[TransientToolError] = None

        for attempt in range(1, max_attempts + 1):
            try:
                # The pool is shut down with wait=False so a hung call cannot block us past
                # the time limit. (Python cannot kill the worker thread; it finishes in the
                # background and its result is discarded.)
                pool = ThreadPoolExecutor(max_workers=1)
                try:
                    future = pool.submit(self._run_with_fault_hook, tool_name, impl, validated_input)
                    output_model = future.result(timeout=self.timeout_sec)
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)

                return ToolResult(
                    ok=True,
                    tool_name=tool_name,
                    data=output_model.model_dump(),
                    error_category=ErrorCategory.NONE,
                    retryable=False,
                    attempts=attempt,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                )
            except FuturesTimeoutError:
                if spec.tool_type == ToolType.WRITE:
                    # A timed-out write may still complete in the background, so an automatic
                    # retry could write twice. Report it as transient but do not retry.
                    return ToolResult(
                        ok=False,
                        tool_name=tool_name,
                        error_category=ErrorCategory.TRANSIENT,
                        error_code="TOOL_TIMEOUT_WRITE_UNCONFIRMED",
                        error_message=(
                            f"Write tool '{tool_name}' exceeded timeout of {self.timeout_sec}s; "
                            "outcome unknown, so it was not retried automatically."
                        ),
                        retryable=False,
                        attempts=attempt,
                        duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    )
                last_error = TransientToolError(
                    code="TOOL_TIMEOUT",
                    message=f"Tool '{tool_name}' exceeded timeout of {self.timeout_sec}s.",
                )
            except TransientToolError as exc:
                last_error = exc
            except PermanentToolError as exc:
                return ToolResult(
                    ok=False,
                    tool_name=tool_name,
                    error_category=ErrorCategory.PERMANENT,
                    error_code=exc.code,
                    error_message=exc.message,
                    retryable=False,
                    attempts=attempt,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                )
            except Exception as exc:  # Unexpected failure treated safely as permanent
                return ToolResult(
                    ok=False,
                    tool_name=tool_name,
                    error_category=ErrorCategory.PERMANENT,
                    error_code="UNEXPECTED_ERROR",
                    error_message=str(exc),
                    retryable=False,
                    attempts=attempt,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                )

            if attempt < max_attempts:
                time.sleep(self.retry_backoff_sec)

        return ToolResult(
            ok=False,
            tool_name=tool_name,
            error_category=ErrorCategory.TRANSIENT,
            error_code=last_error.code if last_error else "TRANSIENT_FAILURE",
            error_message=last_error.message if last_error else "Transient tool failure.",
            retryable=True,
            attempts=max_attempts,
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    def _check_permissions(self, tool_name: str, args: BaseModel) -> Optional[tuple[str, str]]:
        """Return (error_code, message) if the call is not allowed, else None. Runs before execution."""
        if tool_name == "parseResume":
            assert isinstance(args, ParseResumeInput)
            resolved = Path(args.file_path).resolve()
            if not resolved.is_relative_to(self.resume_root):
                return (
                    "PATH_NOT_ALLOWED",
                    f"parseResume may only read files under {self.resume_root.name}/.",
                )

        if tool_name == "submitApplication":
            assert isinstance(args, SubmitApplicationInput)
            if not args.user_approved:
                return (
                    "PERMISSION_DENIED",
                    "Submission blocked in code: explicit user_approved=True is required.",
                )
            if args.score < MIN_SUBMISSION_SCORE:
                return (
                    "POLICY_SCORE_TOO_LOW",
                    f"Submission blocked in code: match score {args.score} "
                    f"is below minimum threshold ({MIN_SUBMISSION_SCORE}).",
                )
            try:
                job_ids = {j["job_id"] for j in self._load_jobs()}
            except PermanentToolError as exc:
                return (exc.code, exc.message)
            if args.job_id not in job_ids:
                return ("JOB_NOT_FOUND", f"Job '{args.job_id}' does not exist.")
            if (args.job_id, args.score) not in self._issued_scores:
                return (
                    "SCORE_NOT_VERIFIED",
                    f"Submission blocked in code: score {args.score} for {args.job_id} was not "
                    "produced by calculateMatchScore.",
                )
        return None

    def _run_with_fault_hook(
        self,
        tool_name: str,
        impl: Callable[[BaseModel], BaseModel],
        validated_input: BaseModel,
    ) -> BaseModel:
        self._maybe_inject_mock_fault(tool_name)
        return impl(validated_input)

    # --- Concrete tool implementations ---
    def _parse_resume_impl(self, args: BaseModel) -> ParseResumeOutput:
        assert isinstance(args, ParseResumeInput)
        path = Path(args.file_path)
        if not path.exists() or not path.is_file():
            raise PermanentToolError("FILE_NOT_FOUND", f"Resume file not found: {args.file_path}")
        if path.suffix.lower() not in {".txt", ".md"}:
            raise PermanentToolError(
                "UNSUPPORTED_FORMAT", f"Only synthetic .txt/.md files are supported in Milestone 1."
            )

        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise PermanentToolError("EMPTY_FILE", "Resume file is empty.")

        injection_detected = any(
            re.search(pattern, content, flags=re.IGNORECASE) for pattern in INJECTION_PATTERNS
        )

        def _extract_field(label: str) -> str:
            m = re.search(rf"^{re.escape(label)}\s*:\s*(.*)$", content, flags=re.MULTILINE | re.IGNORECASE)
            return m.group(1).strip() if m else ""

        candidate_id = _extract_field("Candidate ID").split()[0] if _extract_field("Candidate ID") else "CAND-UNKNOWN"
        skills_raw = _extract_field("Skills")
        skills = [s.strip() for s in skills_raw.split(",") if s.strip()]
        exp_raw = _extract_field("Years of Experience")
        years_exp: Optional[int] = None
        if exp_raw:
            m_num = re.search(r"\d+", exp_raw)
            if m_num:
                years_exp = int(m_num.group(0))
        education = _extract_field("Education") or "Not specified"
        role_raw = _extract_field("Target Role")
        roles_mentioned = [r.strip() for r in re.split(r"[/,]", role_raw) if r.strip()]

        return ParseResumeOutput(
            candidate_id=candidate_id,
            skills=skills,
            years_exp=years_exp,
            education=education,
            roles_mentioned=roles_mentioned,
            injection_detected=injection_detected,
        )

    def _load_jobs(self) -> List[Dict[str, Any]]:
        if not self.jobs_db_path.exists():
            raise PermanentToolError("DB_NOT_FOUND", f"Jobs database missing: {self.jobs_db_path}")
        return json.loads(self.jobs_db_path.read_text(encoding="utf-8"))

    def _search_jobs_impl(self, args: BaseModel) -> SearchJobsOutput:
        assert isinstance(args, SearchJobsInput)
        all_jobs = self._load_jobs()
        role_tokens = [tok.lower() for tok in args.role.split() if len(tok) >= 2]
        loc_filter = args.location.strip().lower()

        matched: List[JobPosting] = []
        for raw in all_jobs:
            title_lower = raw["title"].lower()
            skills_lower = " ".join(raw["req_skills"]).lower()
            role_ok = any(tok in title_lower or tok in skills_lower for tok in role_tokens)
            loc_ok = (not loc_filter) or (loc_filter in raw["location"].lower())
            if role_ok and loc_ok:
                matched.append(JobPosting.model_validate(raw))

        return SearchJobsOutput(
            jobs=matched[: args.max_results],
            total_found=len(matched),
        )

    def _calculate_match_score_impl(self, args: BaseModel) -> CalculateMatchOutput:
        assert isinstance(args, CalculateMatchInput)
        all_jobs = self._load_jobs()
        job = next((j for j in all_jobs if j["job_id"] == args.job_id), None)
        if job is None:
            raise PermanentToolError("JOB_NOT_FOUND", f"Job '{args.job_id}' does not exist.")

        cand_set = {s.strip().lower() for s in args.candidate_skills if s.strip()}
        req_skills = job["req_skills"]
        matched_skills = [s for s in req_skills if s.lower() in cand_set]
        missing_skills = [s for s in req_skills if s.lower() not in cand_set]

        skill_ratio = len(matched_skills) / len(req_skills) if req_skills else 0.0
        min_exp = job["min_exp"]
        exp_ratio = 1.0 if min_exp <= 0 else min(args.candidate_exp / min_exp, 1.0)
        score = int(round(skill_ratio * 70 + exp_ratio * 30))
        self._issued_scores.add((job["job_id"], score))

        return CalculateMatchOutput(
            job_id=job["job_id"],
            job_title=job["title"],
            score=score,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            exp_met=args.candidate_exp >= min_exp,
        )

    def _submit_application_impl(self, args: BaseModel) -> SubmitApplicationOutput:
        assert isinstance(args, SubmitApplicationInput)
        history: List[Dict[str, Any]] = []
        if self.applications_file.exists():
            raw_text = self.applications_file.read_text(encoding="utf-8").strip()
            if raw_text:
                history = json.loads(raw_text)

        for record in history:
            if record.get("candidate_id") == args.candidate_id and record.get("job_id") == args.job_id:
                raise PermanentToolError(
                    "DUPLICATE_APPLICATION",
                    f"Candidate {args.candidate_id} already applied to {args.job_id}.",
                )

        app_id = f"APP-{uuid.uuid4().hex[:6].upper()}"
        record = {
            "application_id": app_id,
            "candidate_id": args.candidate_id,
            "job_id": args.job_id,
            "score": args.score,
            "status": "SUBMITTED",
        }
        history.append(record)
        self.applications_file.parent.mkdir(parents=True, exist_ok=True)
        self.applications_file.write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return SubmitApplicationOutput(
            status="SUBMITTED",
            application_id=app_id,
            job_id=args.job_id,
            score=args.score,
        )
