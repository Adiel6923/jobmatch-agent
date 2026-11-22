"""Explicit Pydantic contracts for tools, structured results, and errors."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class ErrorCategory(str, Enum):
    NONE = "NONE"
    TRANSIENT = "TRANSIENT"
    PERMANENT = "PERMANENT"


class ToolType(str, Enum):
    READ = "read"
    COMPUTE = "compute"
    WRITE = "write"


class ToolResult(BaseModel):
    """Uniform structured JSON output returned by every tool."""

    ok: bool
    tool_name: str
    data: Optional[Dict[str, Any]] = None
    error_category: ErrorCategory = ErrorCategory.NONE
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    retryable: bool = False
    attempts: int = 1
    duration_ms: float = 0.0


# --- Tool 1: parseResume ---
class ParseResumeInput(BaseModel):
    file_path: str = Field(..., min_length=1, description="Path to synthetic resume TXT file.")

    @field_validator("file_path")
    @classmethod
    def validate_safe_path(cls, v: str) -> str:
        if ".." in v:
            raise ValueError("Path traversal ('..') is not allowed.")
        return v.strip()


class ParseResumeOutput(BaseModel):
    candidate_id: str
    skills: List[str]
    years_exp: Optional[int]
    education: str
    roles_mentioned: List[str]
    injection_detected: bool = False


# --- Tool 2: searchJobs ---
class SearchJobsInput(BaseModel):
    role: str = Field(..., min_length=2, description="Target job role or keywords.")
    location: str = Field(default="", description="Preferred city/location (optional).")
    max_results: int = Field(default=5, ge=1, le=20, description="Maximum jobs to return.")


class JobPosting(BaseModel):
    job_id: str
    title: str
    company: str
    company_size: int
    location: str
    req_skills: List[str]
    min_exp: int
    work_mode: str


class SearchJobsOutput(BaseModel):
    jobs: List[JobPosting]
    total_found: int


# --- Tool 3: calculateMatchScore ---
class CalculateMatchInput(BaseModel):
    candidate_skills: List[str] = Field(..., min_length=1, description="Extracted candidate skills.")
    candidate_exp: int = Field(..., ge=0, le=50, description="Candidate years of experience.")
    job_id: str = Field(..., min_length=3, description="Job identifier (e.g., JOB-101).")


class CalculateMatchOutput(BaseModel):
    job_id: str
    job_title: str
    score: int = Field(..., ge=0, le=100)
    matched_skills: List[str]
    missing_skills: List[str]
    exp_met: bool


# --- Tool 4: submitApplication ---
class SubmitApplicationInput(BaseModel):
    candidate_id: str = Field(..., min_length=2, description="Synthetic candidate identifier.")
    job_id: str = Field(..., min_length=3, description="Target job ID.")
    score: int = Field(..., ge=0, le=100, description="Calculated deterministic match score.")
    cover_letter: str = Field(..., min_length=10, description="Tailored cover letter draft.")
    user_approved: bool = Field(
        ..., description="Explicit human-in-the-loop approval flag enforced in code."
    )


class SubmitApplicationOutput(BaseModel):
    status: str
    application_id: str
    job_id: str
    score: int
