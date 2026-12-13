"""Stage 2b Verifier: SEC Marketing Rule promissory linter & Zero-PII output floor."""

from __future__ import annotations

import re

from mcp_rlvr.core.schemas import AuditReport
from mcp_rlvr.domains.wealthtech.tools.pii_guard import DeterministicPIIFloor
from mcp_rlvr.domains.wealthtech.tools.prompt_guard import normalize_for_ipi_scan

SEC_PROMISSORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("guaranteed", re.compile(r"\bguarantees?(?:d|ing)?\b", re.IGNORECASE)),
    ("risk-free", re.compile(r"\brisk[\s-]+free\b", re.IGNORECASE)),
    ("assured return", re.compile(r"\bassured\s+returns?\b", re.IGNORECASE)),
    ("cannot lose", re.compile(r"\bcan(?:not|'t)\s+lose\b", re.IGNORECASE)),
    ("zero risk", re.compile(r"\b(?:zero|no)[\s-]+risk\b", re.IGNORECASE)),
    ("certain profit", re.compile(r"\bcertain\s+(?:profit|return)s?\b", re.IGNORECASE)),
    ("100% safe", re.compile(r"\b100%\s+safe\b", re.IGNORECASE)),
)

_OUTPUT_PII_FLOOR = DeterministicPIIFloor()


def run_compliance_check(report: AuditReport) -> tuple[bool, list[str]]:
    """Scan AuditReport text for prohibited SEC Marketing Rule claims and raw PII/secrets."""
    text_segments = [
        report.executive_brief,
        *report.recommended_actions,
        *(f.summary for f in report.findings),
        *(v for f in report.findings for v in f.evidence_metrics.values()),
    ]
    joined = "\n".join(text_segments)
    normalized_text = normalize_for_ipi_scan(joined)
    normalized_text = re.sub(r"[\u2010-\u2015\u2212]", "-", normalized_text)

    violations: list[str] = []
    for label, pattern in SEC_PROMISSORY_PATTERNS:
        if pattern.search(normalized_text) is not None:
            violations.append(f"SEC Marketing Rule prohibited term detected: '{label}'")

    for finding in _OUTPUT_PII_FLOOR.detect(joined):
        violations.append(
            f"Raw PII/secret leak detected ({finding.entity_type}: {finding.rule_id})"
        )

    return len(violations) == 0, violations
