from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.pipeline.dataset import label_config_hash
from backend.pipeline.features import FEATURE_SCHEMA_VERSION


def current_utc_iso_z() -> str:
    """Return current UTC timestamp in ISO-8601 format with trailing 'Z'."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def direction_label(ci_low: Any, ci_high: Any) -> str:
    """Return 'model better', 'model worse', or 'not significant' from a 95% CI."""
    try:
        lo = float(ci_low)
        hi = float(ci_high)
    except (TypeError, ValueError):
        return "not significant"
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not significant"
    if lo > 0.0:
        return "model better"
    if hi < 0.0:
        return "model worse"
    return "not significant"


def clean_json_value(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats and numpy scalars with JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): clean_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json_value(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def build_standard_report_payload(
    *,
    report_name: str,
    git_commit: str,
    repos: Sequence[dict[str, Any]],
    metrics: dict[str, Any],
    comparisons: Sequence[dict[str, Any]],
    sanity: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical docs/results/<name>.json payload on the current schema."""
    payload: dict[str, Any] = {
        "report_name": report_name,
        "generated_at": current_utc_iso_z(),
        "git_commit": git_commit,
        "feature_schema_version": int(FEATURE_SCHEMA_VERSION),
        "label_config_hash": str(label_config_hash()),
        "repos": [clean_json_value(r) for r in repos],
        "metrics": clean_json_value(metrics),
        "comparisons": [clean_json_value(c) for c in comparisons],
        "sanity": clean_json_value(sanity if sanity is not None else {}),
    }
    if extra:
        for key, val in extra.items():
            if key not in payload:
                payload[key] = clean_json_value(val)
    return payload


def resolve_results_json_path(report_path: Path, stem_name: str) -> Path:
    """Derive docs/results/<stem>.json next to a markdown report path."""
    if report_path.parent.name == "docs":
        return report_path.parent / "results" / f"{stem_name}.json"
    return report_path.parent / "results" / f"{stem_name}.json"


def write_standard_report_json(json_path: Path, payload: dict[str, Any]) -> Path:
    """Write formatted JSON artifact atomically to json_path."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean_json_value(payload), indent=2), encoding="utf-8")
    tmp.replace(json_path)
    return json_path
