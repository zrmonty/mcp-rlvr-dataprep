"""Automated repository-wide sanitization & zero-leak regression test."""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SKIP_DIRS = frozenset({".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "data"})
_TEXT_SUFFIXES = frozenset({".py", ".md", ".toml", ".yml", ".yaml", ".json", ".txt", ""})
_SPECIAL_FILENAMES = frozenset({"Makefile", "LICENSE", ".gitignore", ".python-version"})


def _build_forbidden_rules() -> list[tuple[str, re.Pattern[str]]]:
    # Build tokens dynamically so this module never embeds raw blocked literals.
    firm = "".join(["m", "on", "eta", r"(?!ry)"])
    firm_gw = "".join(["m", "on", "eta", "-", "gate", "way"])
    err_prefix = "".join(["M", "G", "W", "_"])
    local_user = "".join(["z", "r", "mon", r"(?!ty\b)"])
    option_label = "".join(["opt", "ion", r"[\s_]", "b"])

    internal_files = "|".join(
        [
            "".join(["obser", "vability", r"\.py"]),
            "".join(["gate", "way", r"\.re", "go"]),
            "".join(["advi", "sor_pro", "mpts", r"\.js", "on"]),
            "".join(["val", "idators", r"\.py"]),
            "".join(["mas", "king", r"\.py"]),
            "".join(["fl", "oor", r"\.py"]),
            "".join(["com", "mon", r"\.js", "on"]),
            "".join(["u", "s", r"\.js", "on"]),
            "".join(["pro", "duction-pa", "rity"]),
            "".join(["ma", "tching", r"\s+", "prod", "uction"]),
            "".join(["En", "tra-", "style"]),
            "".join(["test", "_", "pilot"]),
            "".join(["compli", "ance_rev", "iewers"]),
            "".join(["fin", "ancial", r"\s+", "advi", "sory", r"\s+", "plan"]),
            "".join(["get_", "fap", "_planning_snapshot"]),
            option_label,
        ]
    )

    win_user_path = r"[A-Za-z]:\\Users\\"
    workspace_path = "".join([r"e:\\R", "IA"])

    return [
        ("proprietary_firm_name", re.compile(rf"(?:{firm}|{firm_gw})", re.IGNORECASE)),
        ("proprietary_error_prefix", re.compile(err_prefix)),
        ("internal_design_or_filename_ref", re.compile(rf"(?:{internal_files})", re.IGNORECASE)),
        (
            "local_machine_path_or_username",
            re.compile(rf"(?:{win_user_path}|{workspace_path}|{local_user})", re.IGNORECASE),
        ),
        (
            "uuid_or_guid_literal",
            re.compile(
                r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
                re.IGNORECASE,
            ),
        ),
        (
            "literal_secret_token",
            re.compile(
                r"(?:\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b"
                r"|\bsk-(?:proj|ant)-[A-Za-z0-9]{16,}\b"
                r"|\bAKIA[0-9A-Z]{16}\b"
                r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b)"
            ),
        ),
    ]


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(_REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(_REPO_ROOT).parts
        if any(part in _SKIP_DIRS for part in rel_parts):
            continue
        if path.suffix.lower() in _TEXT_SUFFIXES or path.name in _SPECIAL_FILENAMES:
            files.append(path)
    return files


def test_zero_leak_sanitization() -> None:
    """Assert zero proprietary firm names, internal refs, GUIDs, paths, or secrets exist."""
    rules = _build_forbidden_rules()
    scanned = _iter_repo_files()
    assert len(scanned) >= 45, f"Expected full repo file scan, found only {len(scanned)} files."

    violations: list[str] = []
    for file_path in scanned:
        rel = file_path.relative_to(_REPO_ROOT)
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(content.splitlines(), start=1):
            for rule_name, pattern in rules:
                if pattern.search(line) is not None:
                    violations.append(f"{rel}:{lineno} [{rule_name}]: {line.strip()[:120]}")

    assert not violations, "Sanitization leak check failed:\n" + "\n".join(violations)
