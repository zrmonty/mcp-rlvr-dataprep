"""Stage 1 Verifier: strict <think> + <final_report> JSON Pydantic & consistency gate."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from mcp_rlvr.core.schemas import AuditReport

_THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_REPORT_PATTERN = re.compile(r"<final_report>(.*?)</final_report>", re.DOTALL | re.IGNORECASE)


def run_schema_gate(final_response: str) -> tuple[bool, AuditReport | None, list[str]]:
    """Validate <think> + <final_report> AuditReport JSON and finding_codes consistency."""
    if not final_response or not final_response.strip():
        return False, None, ["Stage 1 fail: empty final_response."]

    think_match = _THINK_PATTERN.search(final_response)
    if think_match is None or not think_match.group(1).strip():
        return False, None, ["Stage 1 fail: missing or empty <think>...</think> block."]

    report_match = _REPORT_PATTERN.search(final_response)
    if report_match is None:
        return False, None, ["Stage 1 fail: missing <final_report>...</final_report> block."]

    if report_match.start() < think_match.end():
        return False, None, ["Stage 1 fail: <final_report> must follow </think>."]

    raw_json = report_match.group(1).strip()
    if raw_json.startswith("```"):
        lines = raw_json.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            raw_json = "\n".join(lines[1:-1]).strip()

    try:
        parsed_obj = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return False, None, [f"Stage 1 fail: invalid JSON inside <final_report>: {exc}"]

    try:
        report = AuditReport.model_validate(parsed_obj)
    except ValidationError as exc:
        return False, None, [f"Stage 1 fail: AuditReport schema validation error: {exc}"]

    # Structural consistency: every declared finding_code must have a grounded AuditFinding
    declared = set(report.finding_codes)
    embodied = {f.code for f in report.findings}
    if declared != embodied:
        return (
            False,
            None,
            [
                "Stage 1 fail: report.finding_codes must match {f.code for f in report.findings} "
                f"(declared={sorted(c.value for c in declared)}, "
                f"embodied={sorted(c.value for c in embodied)})."
            ],
        )

    return True, report, []
