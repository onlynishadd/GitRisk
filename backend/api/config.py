from __future__ import annotations

import os
from typing import Final

DEFAULT_ALLOWED_HOSTS: Final[tuple[str, ...]] = ("github.com",)
DEFAULT_CORS_ORIGINS: Final[tuple[str, ...]] = ("http://localhost:5173",)

# Product training/window schedule constants (shared by services and eligibility precheck).
PRODUCT_LOOKBACK_DAYS: Final[int] = 180
PRODUCT_WINDOW_DAYS: Final[int] = 90
PRODUCT_STEP_DAYS: Final[int] = 90
PRODUCT_MIN_CUTOFFS: Final[int] = 8
PRODUCT_MIN_POSITIVE_ROWS: Final[int] = 30
PRODUCT_MIN_REPO_COMMITS: Final[int] = 100
PRODUCT_MAX_REPO_COMMITS: Final[int] = 20_000


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off", ""}:
        return False
    return default


def _parse_int(raw: str | None, default: int, *, minimum: int = 0) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def _parse_float(raw: str | None, default: float, *, minimum: float = 0.0) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def is_public_mode() -> bool:
    """Return True when GITRISK_PUBLIC_MODE enables internet-facing hardening."""
    return _parse_bool(os.environ.get("GITRISK_PUBLIC_MODE"), default=False)


def get_allowed_hosts() -> tuple[str, ...]:
    """Return exact allowed Git hostnames for repository URLs."""
    raw = os.environ.get("GITRISK_ALLOWED_HOSTS")
    if raw is None or not raw.strip():
        return DEFAULT_ALLOWED_HOSTS
    hosts = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    return hosts or DEFAULT_ALLOWED_HOSTS


def get_cors_origins() -> list[str]:
    """Return comma-separated CORS origins; reject wildcard together with credentials elsewhere."""
    raw = os.environ.get("GITRISK_CORS_ORIGINS")
    if raw is None or not raw.strip():
        return list(DEFAULT_CORS_ORIGINS)
    origins = [part.strip() for part in raw.split(",") if part.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def get_max_concurrent_jobs() -> int:
    """Maximum concurrent analysis jobs (default 1 in public mode, 2 otherwise)."""
    default = 1 if is_public_mode() else 2
    return _parse_int(os.environ.get("GITRISK_MAX_CONCURRENT_JOBS"), default, minimum=1)


def get_max_queue() -> int:
    """Maximum number of queued jobs permitted in public mode before 503."""
    return _parse_int(os.environ.get("GITRISK_MAX_QUEUE"), 5, minimum=0)


def get_max_repo_mb() -> int:
    """Maximum repository size in MB (default 100 in public mode, 800 otherwise)."""
    default = 100 if is_public_mode() else 800
    return _parse_int(os.environ.get("GITRISK_MAX_REPO_MB"), default, minimum=1)


def get_clone_timeout_s() -> int:
    """Git clone/fetch timeout in seconds (default 480 in public mode, 600 otherwise)."""
    default = 480 if is_public_mode() else 600
    return _parse_int(os.environ.get("GITRISK_CLONE_TIMEOUT_S"), default, minimum=1)


def get_job_timeout_s() -> int:
    """Overall job timeout in seconds (default 900 in public mode, 1500 otherwise)."""
    default = 900 if is_public_mode() else 1500
    return _parse_int(os.environ.get("GITRISK_JOB_TIMEOUT_S"), default, minimum=1)


def get_analyze_rate_limit_per_hour() -> int:
    """Sliding-window limit per hour for POST /analyze in public mode."""
    return _parse_int(os.environ.get("GITRISK_ANALYZE_RATE_LIMIT"), 5, minimum=1)


def get_other_rate_limit_per_minute() -> int:
    """Sliding-window limit per minute for non-analyze routes in public mode."""
    return _parse_int(os.environ.get("GITRISK_OTHER_RATE_LIMIT"), 60, minimum=1)


def get_client_ip_header() -> str | None:
    """Optional proxy header carrying client IP (last comma-separated entry)."""
    raw = os.environ.get("GITRISK_CLIENT_IP_HEADER")
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def get_result_ttl_hours() -> float:
    """Result cache TTL in hours for public mode (default 24)."""
    return _parse_float(os.environ.get("GITRISK_RESULT_TTL_HOURS"), 24.0, minimum=0.0)


def should_delete_clone_after_job() -> bool:
    """Whether to remove cloned repo folders after job completion/failure."""
    default = is_public_mode()
    return _parse_bool(os.environ.get("GITRISK_DELETE_CLONE_AFTER_JOB"), default=default)


def get_max_data_gb() -> float:
    """Maximum total size of data/ in GB before new jobs are refused with 503."""
    return _parse_float(os.environ.get("GITRISK_MAX_DATA_GB"), 2.0, minimum=0.01)


def get_github_token() -> str | None:
    """Optional GitHub personal access / app token sent as Bearer on API prechecks."""
    raw = os.environ.get("GITRISK_GITHUB_TOKEN")
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def resolve_port() -> int:
    """Return HTTP listen port from PORT env var (default 8000)."""
    return _parse_int(os.environ.get("PORT"), 8000, minimum=1)
