#!/usr/bin/env python3
"""Validate JSONL datasets for the Colab QLoRA walkthrough.

Checks:
1. Valid JSON per line in data/train.jsonl and data/eval.jsonl.
2. Standard conversational `messages` structure: [system, user, assistant].
3. Strict target JSON schema inside the assistant message (no Markdown fences,
   exact keys, valid enum values, YYYY-MM-DD or "未定" due date, non-empty fields).
4. No duplicate user inputs within or across train/eval splits.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"
DEFAULT_EVAL_PATH = REPO_ROOT / "data" / "eval.jsonl"

EXPECTED_ROLES = ["system", "user", "assistant"]
EXPECTED_KEYS = [
    "schema_version",
    "category",
    "priority",
    "owner",
    "due",
    "summary",
    "action_items",
    "needs_followup",
]
VALID_SCHEMA_VERSION = "task-v1"
VALID_CATEGORIES = {"BUG", "FEAT", "OPS", "MEETING", "DOCS"}
VALID_PRIORITIES = {"P0", "P1", "P2", "P3"}
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_due_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return f"`due` must be a string, got {type(value).__name__}"
    if value == "未定":
        return None
    if not DATE_PATTERN.match(value):
        return f"`due` must be YYYY-MM-DD or '未定', got {value!r}"
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        return f"`due` is not a valid calendar date ({value!r}): {exc}"
    return None


def validate_assistant_payload(raw_content: str) -> list[str]:
    errors: list[str] = []
    stripped = raw_content.strip()
    if stripped.startswith("```") or stripped.endswith("```"):
        errors.append("assistant output must be raw JSON without Markdown code fences")

    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        return [f"assistant content is not valid JSON: {exc}"]

    if not isinstance(payload, dict):
        return [f"assistant JSON root must be an object, got {type(payload).__name__}"]

    actual_keys = list(payload.keys())
    if actual_keys != EXPECTED_KEYS:
        errors.append(
            f"keys mismatch: expected exact order {EXPECTED_KEYS}, got {actual_keys}"
        )
        return errors

    if payload["schema_version"] != VALID_SCHEMA_VERSION:
        errors.append(
            f"`schema_version` must be {VALID_SCHEMA_VERSION!r}, got {payload['schema_version']!r}"
        )

    if payload["category"] not in VALID_CATEGORIES:
        errors.append(
            f"`category` must be one of {sorted(VALID_CATEGORIES)}, got {payload['category']!r}"
        )

    if payload["priority"] not in VALID_PRIORITIES:
        errors.append(
            f"`priority` must be one of {sorted(VALID_PRIORITIES)}, got {payload['priority']!r}"
        )

    owner = payload["owner"]
    if not isinstance(owner, str) or not owner.strip():
        errors.append("`owner` must be a non-empty string")
    elif owner.endswith("さん"):
        errors.append(f"`owner` should omit honorific 'さん': {owner!r}")

    due_error = validate_due_date(payload["due"])
    if due_error:
        errors.append(due_error)

    summary = payload["summary"]
    if not isinstance(summary, str) or not summary.strip():
        errors.append("`summary` must be a non-empty string")
    elif len(summary) > 36:
        errors.append(f"`summary` should be concise (<= 36 chars), got {len(summary)} chars: {summary!r}")

    action_items = payload["action_items"]
    if not isinstance(action_items, list) or not (1 <= len(action_items) <= 5):
        errors.append("`action_items` must be a list with 1 to 5 strings")
    else:
        for idx, item in enumerate(action_items):
            if not isinstance(item, str) or not item.strip():
                errors.append(f"`action_items[{idx}]` must be a non-empty string")

    if not isinstance(payload["needs_followup"], bool):
        errors.append(
            f"`needs_followup` must be a boolean, got {type(payload['needs_followup']).__name__}"
        )

    return errors


def validate_split(path: Path) -> tuple[list[str], set[str], dict[str, Counter[str]]]:
    errors: list[str] = []
    user_inputs: set[str] = set()
    stats: dict[str, Counter[str]] = {
        "category": Counter(),
        "priority": Counter(),
        "needs_followup": Counter(),
    }

    if not path.exists():
        return [f"File not found: {path}"], user_inputs, stats

    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return [f"File is empty: {path}"], user_inputs, stats

    for line_no, line in enumerate(lines, start=1):
        prefix = f"{path.name}:{line_no}"
        if not line.strip():
            errors.append(f"{prefix}: blank line is not allowed in JSONL")
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{prefix}: invalid JSONL record: {exc}")
            continue

        if not isinstance(record, dict) or set(record.keys()) != {"messages"}:
            errors.append(f"{prefix}: record must contain only the 'messages' key")
            continue

        messages = record["messages"]
        if not isinstance(messages, list) or len(messages) != 3:
            errors.append(f"{prefix}: 'messages' must be a 3-element list [system, user, assistant]")
            continue

        roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
        if roles != EXPECTED_ROLES:
            errors.append(f"{prefix}: expected roles {EXPECTED_ROLES}, got {roles}")
            continue

        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                errors.append(f"{prefix}: role={msg['role']} has empty or non-string content")

        user_content = messages[1]["content"].strip()
        if user_content in user_inputs:
            errors.append(f"{prefix}: duplicate user prompt detected")
        user_inputs.add(user_content)

        payload_errors = validate_assistant_payload(messages[2]["content"])
        for err in payload_errors:
            errors.append(f"{prefix}: {err}")

        if not payload_errors:
            parsed = json.loads(messages[2]["content"])
            stats["category"][parsed["category"]] += 1
            stats["priority"][parsed["priority"]] += 1
            stats["needs_followup"][str(parsed["needs_followup"])] += 1

    return errors, user_inputs, stats


def main() -> int:
    paths = [Path(arg) for arg in sys.argv[1:]] if len(sys.argv) > 1 else [
        DEFAULT_TRAIN_PATH,
        DEFAULT_EVAL_PATH,
    ]

    all_errors: list[str] = []
    seen_across_splits: dict[str, str] = {}

    for path in paths:
        errors, user_inputs, stats = validate_split(path)
        all_errors.extend(errors)

        overlap = [u for u in user_inputs if u in seen_across_splits]
        for dup in overlap:
            all_errors.append(
                f"{path.name}: user prompt duplicates entry in {seen_across_splits[dup]}"
            )
        for u in user_inputs:
            seen_across_splits.setdefault(u, path.name)

        count = sum(stats["category"].values())
        print(f"[{path.name}] valid_records={count}, errors={len(errors)}")
        if count:
            print(f"  categories     : {dict(sorted(stats['category'].items()))}")
            print(f"  priorities     : {dict(sorted(stats['priority'].items()))}")
            print(f"  needs_followup : {dict(sorted(stats['needs_followup'].items()))}")

    if all_errors:
        print("\nValidation FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("\nAll dataset checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
