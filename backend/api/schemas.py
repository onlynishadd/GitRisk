from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, field_validator

from backend.pipeline.ingest import parse_repo_url

SHA40_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def _serialize_utc_z(dt: datetime) -> str:
    """Serialize any datetime as UTC ISO 8601 with a trailing 'Z'."""
    utc_dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return utc_dt.isoformat().replace("+00:00", "Z")


UTCDatetime = Annotated[
    datetime,
    PlainSerializer(_serialize_utc_z, return_type=str, when_used="json"),
]


class AnalyzeRequest(BaseModel):
    """Request payload for submitting a GitHub repository analysis job."""

    model_config = ConfigDict(extra="forbid")

    repo_url: str
    force: bool = False

    @field_validator("repo_url")
    @classmethod
    def must_be_github_repo(cls, v: str) -> str:
        parse_repo_url(v)
        return v.strip()


class JobCreated(BaseModel):
    """Response returned when a repository analysis job is queued."""

    job_id: str
    queue_position: int | None = None
    mode: str = "model"
    mode_reason: str | None = None


class JobStatus(BaseModel):
    """Current execution state and trained model metadata for an analysis job."""

    model_config = ConfigDict(from_attributes=True)

    job_id: str
    repo_id: int
    status: str
    stage: str
    error: str | None = None
    model_name: str | None = None
    features: list[str] | None = None
    trained_at: UTCDatetime | None = None
    created_at: UTCDatetime
    finished_at: UTCDatetime | None = None
    queue_position: int | None = None
    mode: str = "model"
    mode_reason: str | None = None


class FunctionRiskOut(BaseModel):
    """Risk metrics and threshold flags for one function inside a source file."""

    name: str
    start_line: int
    end_line: int
    ccn: int
    nloc: int
    parameter_count: int
    flags: list[str]


class ReasonOut(BaseModel):
    """One human-readable SHAP explanation reason for a file's risk rank."""

    feature: str
    value: float
    shap_value: float
    direction: str
    percentile: float
    text: str


class FileRiskOut(BaseModel):
    """Ranked file prediction with percentile band, optional size/prior rank, SHAP reasons, and top functions."""

    file_path: str
    rank: int
    risk_score: float
    risk_percentile: float
    risk_level: str
    nloc: int | None = None
    previous_percentile: float | None = None
    previous_rank: int | None = None
    reasons: list[ReasonOut]
    functions: list[FunctionRiskOut]


class RepoSummaryOut(BaseModel):
    """Tracked repository summary along with its latest completed analysis job id."""

    id: int
    url: str
    owner: str
    name: str
    latest_job_id: str | None = None
    created_at: UTCDatetime


class RiskResponse(BaseModel):
    """Top risky files response for a repository's latest finished job."""

    repo_id: int
    owner: str
    name: str
    url: str
    job_id: str
    model_name: str | None = None
    trained_at: UTCDatetime | None = None
    previous_run_at: UTCDatetime | None = None
    mode: str = "model"
    mode_reason: str | None = None
    files: list[FileRiskOut]


class PrecheckResponse(BaseModel):
    """Repository eligibility tier, diagnostic codes, messages, and raw stats."""

    tier: str
    codes: list[str]
    messages: list[str]
    stats: dict[str, Any]


class PRRiskRequest(BaseModel):
    """Request payload for scoring changed files in a pull request."""

    repo_url: str
    base_sha: str
    head_sha: str
    pr_number: int | None = Field(default=None, ge=1)

    @field_validator("repo_url")
    @classmethod
    def must_be_github_repo(cls, v: str) -> str:
        parse_repo_url(v)
        return v.strip()

    @field_validator("base_sha", "head_sha")
    @classmethod
    def must_be_40char_sha(cls, v: str) -> str:
        cleaned = v.strip()
        if not SHA40_PATTERN.match(cleaned):
            raise ValueError("Commit SHA must be a 40-character lowercase hexadecimal string.")
        return cleaned


class TouchedFunctionOut(BaseModel):
    """Function overlapping changed PR lines in the head revision."""

    name: str
    start_line: int
    end_line: int
    ccn: int
    flags: list[str]


class PRScoredFileOut(BaseModel):
    """Per-file PR risk assessment without raw model probability values."""

    path: str
    old_path: str | None = None
    added_lines: int
    deleted_lines: int
    lines_changed: int
    percentile: float
    risk_level: str
    is_new_file: bool
    reasons: list[str]
    touched_functions: list[TouchedFunctionOut]
    max_touched_ccn: int


class PRRiskResponse(BaseModel):
    """PR-level risk classification, testing recommendation, and file breakdown."""

    base_sha: str
    head_sha: str
    model_name: str
    risk_level: str
    needs_extra_testing: bool
    triggers: list[str]
    total_files_changed: int
    total_lines_changed: int
    tests_changed: bool
    scorer_status: str
    files: list[PRScoredFileOut]
    test_files_changed: list[str]
    scorer: str = "jit"
    pr_percentile: float | None = None
    unbeaten_baselines: list[str] = Field(default_factory=list)
