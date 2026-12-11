from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from backend.api.config import (
    PRODUCT_LOOKBACK_DAYS,
    PRODUCT_MIN_CUTOFFS,
    PRODUCT_STEP_DAYS,
    PRODUCT_WINDOW_DAYS,
)

DEFAULT_MIN_PYTHON_SHARE: float = 0.30
DEFAULT_MIN_COMMITS: int = 20
DEFAULT_MIN_HISTORY_DAYS: int = 30


def compute_min_model_days(
    lookback_days: int = PRODUCT_LOOKBACK_DAYS,
    window_days: int = PRODUCT_WINDOW_DAYS,
    step_days: int = PRODUCT_STEP_DAYS,
    min_cutoffs: int = PRODUCT_MIN_CUTOFFS,
) -> int:
    """Compute exact minimum history days required to fit min_cutoffs sliding windows."""
    if min_cutoffs <= 0:
        raise ValueError("min_cutoffs must be positive")
    return lookback_days + (min_cutoffs - 1) * step_days + window_days


MIN_MODEL_DAYS: int = compute_min_model_days()


def _parse_dt(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    else:
        dt = value
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_mb(size_mb: float) -> str:
    if size_mb >= 10 or abs(size_mb - round(size_mb)) < 0.05:
        return str(int(round(size_mb)))
    return f"{size_mb:.1f}"


def evaluate(
    meta: Mapping[str, Any] | None,
    languages: Mapping[str, int] | None,
    first_commit_at: datetime | str | None,
    last_commit_at: datetime | str | None,
    commit_count: int | None,
    caps: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a GitHub repository as 'model', 'heuristic', or 'unsupported' cleanly."""
    cfg = caps or {}
    max_repo_mb = float(cfg.get("max_repo_mb", 100.0))
    min_python_share = float(cfg.get("min_python_share", DEFAULT_MIN_PYTHON_SHARE))
    min_commits = int(cfg.get("min_commits", DEFAULT_MIN_COMMITS))
    min_history_days = int(cfg.get("min_history_days", DEFAULT_MIN_HISTORY_DAYS))
    min_model_days = int(cfg.get("min_model_days", MIN_MODEL_DAYS))

    if meta is None or bool(meta.get("not_found")):
        return {
            "tier": "unsupported",
            "codes": ["not_found"],
            "messages": ["Repository not found or not public."],
            "stats": {
                "max_repo_mb": int(round(max_repo_mb)),
                "min_model_days": min_model_days,
            },
        }

    lang_map = languages or {}
    total_bytes = sum(max(0, int(v)) for v in lang_map.values())
    python_bytes = max(0, int(lang_map.get("Python", 0)))
    python_share = (python_bytes / total_bytes) if total_bytes > 0 else 0.0
    python_pct = int(round(python_share * 100))

    raw_size_kb = meta.get("size")
    size_kb = int(raw_size_kb) if raw_size_kb is not None else 0
    size_mb = size_kb / 1024.0

    first_dt = _parse_dt(first_commit_at)
    last_dt = _parse_dt(last_commit_at)
    if first_dt is not None and last_dt is not None and last_dt >= first_dt:
        history_days = (last_dt - first_dt).total_seconds() / 86400.0
    else:
        history_days = 0.0
    history_days_int = int(history_days)
    history_months = max(1, int(round(history_days / 30.0))) if history_days > 0 else 0
    need_months = max(1, int(round(min_model_days / 30.0)))

    stats: dict[str, Any] = {
        "python_bytes": python_bytes,
        "total_bytes": total_bytes,
        "python_pct": python_pct,
        "size_kb": size_kb,
        "size_mb": round(size_mb, 2),
        "max_repo_mb": int(round(max_repo_mb)),
        "commit_count": int(commit_count) if commit_count is not None else 0,
        "history_days": history_days_int,
        "history_months": history_months,
        "min_model_days": min_model_days,
        "min_model_months": need_months,
    }

    codes: list[str] = []
    messages: list[str] = []

    if python_share < min_python_share:
        codes.append("not_python")
        messages.append(
            f"This repository is only {python_pct}% Python. GitRisk analyzes Python code."
        )

    if raw_size_kb is not None and size_mb > max_repo_mb:
        codes.append("too_large")
        cap_str = str(int(round(max_repo_mb)))
        messages.append(
            f"This repository is {_format_mb(size_mb)} MB. This server handles up to "
            f"{cap_str} MB. Run GitRisk locally for larger repositories."
        )

    eff_commits = int(commit_count) if commit_count is not None else 0
    if eff_commits < min_commits or history_days < float(min_history_days):
        codes.append("empty")
        messages.append(
            f"This repository has too little history to rank "
            f"({eff_commits} commits, {history_days_int} days)."
        )

    if codes:
        return {
            "tier": "unsupported",
            "codes": codes,
            "messages": messages,
            "stats": stats,
        }

    if history_days >= float(min_model_days):
        return {
            "tier": "model",
            "codes": ["eligible"],
            "messages": [],
            "stats": stats,
        }

    return {
        "tier": "heuristic",
        "codes": ["heuristic"],
        "messages": [
            f"This repository has {history_months} months of history. A trained model "
            f"needs about {need_months} months, so files are ranked with a simple size, "
            f"complexity and churn score instead."
        ],
        "stats": stats,
    }
