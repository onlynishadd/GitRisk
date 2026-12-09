from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.pipeline.dataset import label_config_hash
from backend.pipeline.features import FEATURE_SCHEMA_VERSION
from scripts.make_results import (
    build_docs_results_md,
    build_readme_results_block,
    extract_readme_results_block,
)

VALID_CLAIM_STATUSES = {"supported", "not significant", "not tested"}
BRACKET_SELECTOR_RE = re.compile(r"^([^\[]+)\[([^=\]]+)=([^\]]+)\]$")


def resolve_json_key(payload: Any, key_path: str) -> Any:
    """Resolve dotted/bracket key paths like comparisons[name=foo].mean_diff or raise KeyError."""
    cur: Any = payload
    for raw_part in key_path.split("."):
        part = raw_part.strip()
        if not part:
            raise KeyError(f"Empty key segment in {key_path!r}")
        match = BRACKET_SELECTOR_RE.match(part)
        if match:
            list_key, filter_field, filter_val = match.groups()
            if not isinstance(cur, dict) or list_key not in cur:
                raise KeyError(f"Missing key {list_key!r} in {key_path!r}")
            seq = cur[list_key]
            if not isinstance(seq, list):
                raise KeyError(f"Expected list at {list_key!r} in {key_path!r}")
            found = None
            for item in seq:
                if isinstance(item, dict) and str(item.get(filter_field)) == filter_val:
                    found = item
                    break
            if found is None:
                raise KeyError(
                    f"No entry with {filter_field}={filter_val!r} under {list_key!r} in {key_path!r}"
                )
            cur = found
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"Missing key {part!r} in {key_path!r}")
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
            except ValueError as exc:
                raise KeyError(f"Expected integer list index for {part!r} in {key_path!r}") from exc
            if idx < 0 or idx >= len(cur):
                raise KeyError(f"List index {idx} out of range in {key_path!r}")
            cur = cur[idx]
        else:
            raise KeyError(f"Cannot traverse into scalar at {part!r} in {key_path!r}")
    return cur


def parse_claims_rows(claims_text: str) -> list[dict[str, str]]:
    """Parse rows of the markdown table in docs/CLAIMS.md."""
    rows: list[dict[str, str]] = []
    in_table = False
    for raw_line in claims_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 5:
            continue
        if "claim" in [c.lower() for c in cells] and cells[0].lower() in {"id", "claim"}:
            in_table = True
            continue
        if all(set(c) <= {"-", ":"} for c in cells):
            continue
        if in_table:
            if len(cells) >= 6:
                rows.append(
                    {
                        "id": cells[0].strip("` "),
                        "claim": cells[1],
                        "evidence": cells[2].strip("` "),
                        "value": cells[3],
                        "interval": cells[4],
                        "status": cells[5].strip("` "),
                    }
                )
            else:
                rows.append(
                    {
                        "id": "",
                        "claim": cells[0],
                        "evidence": cells[1].strip("` "),
                        "value": cells[2],
                        "interval": cells[3],
                        "status": cells[4].strip("` "),
                    }
                )
    return rows


def verify_all(
    results_dir: Path = Path("docs/results"),
    readme_path: Path = Path("README.md"),
    results_md_path: Path = Path("docs/RESULTS.md"),
    claims_path: Path = Path("docs/CLAIMS.md"),
) -> tuple[bool, list[str]]:
    """Run all Phase 10D consistency checks and return (passed, error_messages)."""
    errors: list[str] = []
    json_files = sorted(results_dir.glob("*.json"))
    if not json_files:
        return False, [f"No JSON files found in {results_dir}"]

    expected_schema = int(FEATURE_SCHEMA_VERSION)
    expected_hash = str(label_config_hash())
    loaded_by_name: dict[str, dict[str, Any]] = {}

    for jp in json_files:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {jp}: {exc}")
            continue
        loaded_by_name[jp.name] = data
        if data.get("feature_schema_version") != expected_schema:
            errors.append(
                f"Stale schema in {jp.name}: got {data.get('feature_schema_version')!r}, expected {expected_schema!r}"
            )
        if data.get("label_config_hash") != expected_hash:
            errors.append(
                f"Stale label_config_hash in {jp.name}: got {data.get('label_config_hash')!r}, expected {expected_hash!r}"
            )

    # Check README results block matches a fresh regeneration.
    if not readme_path.is_file():
        errors.append(f"Missing README file: {readme_path}")
    else:
        try:
            current_block = extract_readme_results_block(readme_path.read_text(encoding="utf-8"))
            expected_block = build_readme_results_block(results_dir)
            if current_block != expected_block:
                errors.append(
                    f"README results block in {readme_path} differs from fresh regeneration (run scripts/make_results.py)."
                )
        except Exception as exc:
            errors.append(f"README results block check failed: {exc}")

    # Check docs/RESULTS.md matches fresh regeneration if present.
    if not results_md_path.is_file():
        errors.append(f"Missing generated results markdown: {results_md_path}")
    else:
        expected_results_md = build_docs_results_md(results_dir)
        current_results_md = results_md_path.read_text(encoding="utf-8")
        if current_results_md != expected_results_md:
            errors.append(
                f"{results_md_path} differs from fresh regeneration (run scripts/make_results.py)."
            )

    # Check docs/CLAIMS.md exists and every evidence file#key resolves.
    if not claims_path.is_file():
        errors.append(f"Missing claims register: {claims_path}")
    else:
        claim_rows = parse_claims_rows(claims_path.read_text(encoding="utf-8"))
        if not claim_rows:
            errors.append(f"No claim rows parsed from {claims_path}")
        for idx, row in enumerate(claim_rows, start=1):
            ev = row["evidence"]
            if "#" not in ev:
                errors.append(f"Claim #{idx} missing '#' file/key separator: {ev!r}")
                continue
            file_part, key_part = ev.split("#", 1)
            target_name = Path(file_part.strip()).name
            target_path = results_dir / target_name
            if not target_path.is_file():
                errors.append(f"Claim #{idx} points at missing JSON file: {file_part!r}")
                continue
            payload = loaded_by_name.get(target_name) or json.loads(target_path.read_text(encoding="utf-8"))
            try:
                resolve_json_key(payload, key_part.strip())
            except KeyError as exc:
                errors.append(f"Claim #{idx} ({row['claim']!r}) invalid JSON key {ev!r}: {exc}")
            if row["status"].lower() not in VALID_CLAIM_STATUSES:
                errors.append(
                    f"Claim #{idx} has invalid status {row['status']!r}; expected one of {sorted(VALID_CLAIM_STATUSES)}"
                )

    return len(errors) == 0, errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify results JSONs, README block, and CLAIMS.md.")
    parser.add_argument("--results-dir", type=Path, default=Path("docs/results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--results-md", type=Path, default=Path("docs/RESULTS.md"))
    parser.add_argument("--claims", type=Path, default=Path("docs/CLAIMS.md"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ok, errors = verify_all(
        results_dir=args.results_dir,
        readme_path=args.readme,
        results_md_path=args.results_md,
        claims_path=args.claims,
    )
    if ok:
        print("check_results: OK (all JSON schemas, README block, RESULTS.md, and CLAIMS.md valid).")
        return 0
    for err in errors:
        print(f"check_results: FAIL - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
