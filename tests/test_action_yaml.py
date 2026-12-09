from __future__ import annotations

from pathlib import Path
import re

ACTION_YML_PATH = Path("github-action/action.yml")
EXPR_RE = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
INPUT_REF_RE = re.compile(r"\binputs\.([A-Za-z0-9_-]+)\b")


def _extract_hash_files_calls(text: str) -> list[str]:
    """Extract every hashFiles(...) invocation including nested parentheses."""
    calls: list[str] = []
    needle = "hashFiles("
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            break
        depth = 0
        end = idx + len("hashFiles")
        while end < len(text):
            ch = text[end]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end += 1
                    break
            end += 1
        calls.append(text[idx:end])
        pos = end
    return calls


def _parse_declared_inputs(lines: list[str]) -> set[str]:
    """Parse top-level input names from github-action/action.yml using stdlib only."""
    declared: set[str] = set()
    in_inputs = False
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0:
            in_inputs = stripped == "inputs:"
            continue
        if in_inputs and indent == 2 and stripped.endswith(":"):
            declared.add(stripped[:-1].strip())
    return declared


def _parse_step_blocks(lines: list[str]) -> list[tuple[str, str]]:
    """Parse composite action steps as (step_name, block_text)."""
    steps: list[tuple[str, list[str]]] = []
    in_steps = False
    current_name = ""
    current_lines: list[str] = []

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0:
            in_steps = False
            continue
        if indent == 2 and stripped == "steps:":
            in_steps = True
            continue
        if not in_steps:
            continue
        if indent == 4 and stripped.startswith("- name:"):
            if current_lines:
                steps.append((current_name, "\n".join(current_lines)))
            current_name = stripped.split(":", 1)[1].strip().strip("\"'")
            current_lines = [raw]
        elif current_lines:
            current_lines.append(raw)

    if current_lines:
        steps.append((current_name, "\n".join(current_lines)))
    return steps


def test_action_yml_hashfiles_has_no_parent_traversal_or_action_path() -> None:
    """action.yml must never pass '..' or github.action_path into hashFiles()."""
    text = ACTION_YML_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()

    assert "using: \"composite\"" in text or "using: composite" in text
    steps = _parse_step_blocks(lines)
    assert len(steps) >= 4

    calls = _extract_hash_files_calls(text)
    for call in calls:
        assert ".." not in call, f"Forbidden '..' inside {call!r}"
        assert "github.action_path" not in call, f"Forbidden github.action_path inside {call!r}"

    # Verify every ${{ ... }} expression containing hashFiles also passes the check.
    for expr in EXPR_RE.findall(text):
        if "hashFiles(" in expr:
            assert ".." not in expr
            assert "github.action_path" not in expr

    # Verify pip cache step uses the runner.os + inputs.coderisk-ref key and declared inputs exist.
    pip_blocks = [block for name, block in steps if "Cache pip" in name]
    assert len(pip_blocks) == 1
    assert "coderisk-pip-${{ runner.os }}-${{ inputs.coderisk-ref }}" in pip_blocks[0]
    assert "coderisk-pip-${{ runner.os }}-" in pip_blocks[0]

    declared_inputs = _parse_declared_inputs(lines)
    referenced_inputs = {m.group(1) for expr in EXPR_RE.findall(text) for m in INPUT_REF_RE.finditer(expr)}
    missing = referenced_inputs - declared_inputs
    assert not missing, f"Undeclared inputs referenced in action.yml: {sorted(missing)}"
