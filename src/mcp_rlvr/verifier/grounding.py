"""Stage 2a Verifier: deterministic Decimal numeric, date, ticker, and error provenance."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from mcp_rlvr.core.schemas import AuditReport, AuditStatus, FindingCode, Trajectory

_NUMERIC_TOLERANCE = Decimal("0.01")

_PLACEHOLDER_TOKEN_RE = re.compile(r"<[A-Z0-9_]+>")
_HYPHEN_ID_RE = re.compile(
    r"\b(?:HH|SCN|ORION|LOT|TLOT|TX|ZCK|MTG|TSK|IPS|IPSP|BEN|BENE|INV|INVC|DSC|DISC|MEM|ADV|OID)-[A-Z0-9-]+\b"
)
_TASK_ID_RE = re.compile(r"\b00T[A-Za-z0-9]{8,15}\b")
_REF_ID_RE = re.compile(r"\b(?:MTG|ORION)-[A-Z0-9-]+\b")
_MASKED_LAST4_RE = re.compile(r"\*{3,4}\d{4}\b")
_SECURE_2_0_RE = re.compile(r"\bSECURE\s+2\.0\b", re.IGNORECASE)
_ERROR_CODE_RE = re.compile(r"\b(?:\d{3}_[A-Z0-9_]+|GW_[A-Z0-9_]+)\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_ISO_DATETIME_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)?\b")
_PAREN_DOLLAR_RE = re.compile(r"\(\s*\$\s*([\d,]+(?:\.\d+)?)\s*\)")
_DOLLAR_RE = re.compile(r"(-\s*\$\s*|\$\s*-\s*|\$\s*)([\d,]+(?:\.\d+)?)")
_WORD_UNIT_NUM_RE = re.compile(
    r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:USD|dollars?|percent|percentage\s+points?)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*%")
_BPS_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*bps\b", re.IGNORECASE)
_AGE_RE = re.compile(r"\bage\s+(?:is\s+)?(\d+)\b", re.IGNORECASE)
_DAYS_RE = re.compile(r"\b(\d+)\s+days?\b", re.IGNORECASE)
_STANDALONE_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+\.\d+)(?![A-Za-z0-9_-]|\.\d)"
)
_PLAIN_NUM_RE = re.compile(r"^-?[\d,]+(?:\.\d+)?$")
_TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")

_STATUS_AND_CODES: frozenset[str] = frozenset(
    {*(s.value for s in AuditStatus), *(c.value for c in FindingCode)}
)

_FINANCE_ACRONYM_ALLOWLIST: frozenset[str] = frozenset(
    {
        "IPS",
        "IRA",
        "ROTH",
        "SEP",
        "RMD",
        "IRS",
        "IRC",
        "SEC",
        "FINRA",
        "OPA",
        "OBO",
        "PII",
        "PHI",
        "SSN",
        "DOB",
        "CRM",
        "FSC",
        "RIA",
        "AUM",
        "FAP",
        "YTD",
        "MTD",
        "QTD",
        "USD",
        "BPS",
        "PCT",
        "ETF",
        "API",
        "MCP",
        "HITL",
        "IPI",
        "CCO",
        "CEO",
        "CFO",
        "ORION",
        "ZOCKS",
        "WROS",
        "SLA",
        "USA",
        "US",
        "OK",
        "ID",
        "UTC",
        "EST",
        "CST",
        "MST",
        "PST",
        "JSON",
        "SQL",
        "NULL",
        "NONE",
        "TRUE",
        "FALSE",
        "INFO",
        "WARN",
        "JSONL",
        "GRPO",
        "DAPO",
        "RLVR",
        "NOT",
        "AND",
        "FOR",
        "THE",
        "WITH",
        "FROM",
        "THIS",
        "THAT",
        "INTO",
        "OVER",
        "UNDER",
        "ONLY",
        "ALL",
        "MUST",
        "DO",
        "NO",
        "ON",
        "IN",
        "AT",
        "BY",
        "TO",
        "OF",
        "AS",
        "IS",
        "ARE",
        "OR",
        "IF",
        "PM",
        "AM",
        # US state codes used in CRM tax_state
        "IL",
        "TX",
        "CA",
        "NY",
        "FL",
        "WA",
        "CO",
        "MA",
        # Extended RIA specialist acronyms
        "TLH",
        "ADV",
        "CRS",
        "BI",
        "TOD",
        "REG",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        # OOD US states
        "NC",
        "VA",
        "MN",
        "OH",
        "AZ",
        "GA",
    }
)


def _strip_structural_tokens(text: str) -> str:
    cleaned = _PLACEHOLDER_TOKEN_RE.sub(" ", text)
    cleaned = _HYPHEN_ID_RE.sub(" ", cleaned)
    cleaned = _TASK_ID_RE.sub(" ", cleaned)
    cleaned = _MASKED_LAST4_RE.sub(" ", cleaned)
    cleaned = _SECURE_2_0_RE.sub(" ", cleaned)
    cleaned = _ERROR_CODE_RE.sub(" ", cleaned)
    cleaned = _ISO_DATETIME_RE.sub(" ", cleaned)
    return _ISO_DATE_RE.sub(" ", cleaned)


def _parse_decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", "").strip())
    except InvalidOperation:
        return None


def _extract_numbers_from_text(text: str) -> list[Decimal]:
    stripped = _strip_structural_tokens(text)
    found: list[Decimal] = []

    def _consume_paren_dollar(match: re.Match[str]) -> str:
        val = _parse_decimal(match.group(1))
        if val is not None:
            found.append(-val)
        return " "

    def _consume_dollar(match: re.Match[str]) -> str:
        prefix, num_raw = match.group(1), match.group(2)
        val = _parse_decimal(num_raw)
        if val is not None:
            found.append(-val if "-" in prefix else val)
        return " "

    def _consume_plain(match: re.Match[str]) -> str:
        val = _parse_decimal(match.group(1))
        if val is not None:
            found.append(val)
        return " "

    stripped = _PAREN_DOLLAR_RE.sub(_consume_paren_dollar, stripped)
    stripped = _DOLLAR_RE.sub(_consume_dollar, stripped)
    stripped = _WORD_UNIT_NUM_RE.sub(_consume_plain, stripped)
    stripped = _PERCENT_RE.sub(_consume_plain, stripped)
    stripped = _BPS_RE.sub(_consume_plain, stripped)
    stripped = _AGE_RE.sub(_consume_plain, stripped)
    stripped = _DAYS_RE.sub(_consume_plain, stripped)

    for match in _STANDALONE_NUM_RE.finditer(stripped):
        val = _parse_decimal(match.group(1))
        if val is not None:
            found.append(val)

    return found


def _extract_dates_from_text(text: str) -> set[str]:
    return set(_ISO_DATE_RE.findall(text))


def _extract_error_codes_from_text(text: str) -> set[str]:
    return set(_ERROR_CODE_RE.findall(text))


def _extract_ref_ids_from_text(text: str) -> set[str]:
    return set(_TASK_ID_RE.findall(text)) | set(_REF_ID_RE.findall(text))


def _extract_tickers_from_text(text: str) -> set[str]:
    stripped = _strip_structural_tokens(text)
    stripped = re.sub(r"\b[A-Z0-9]+(?:_[A-Z0-9]+)+\b", " ", stripped)
    tickers: set[str] = set()
    for match in _TICKER_RE.finditer(stripped):
        tok = match.group(1)
        if tok in _STATUS_AND_CODES or tok in _FINANCE_ACRONYM_ALLOWLIST:
            continue
        tickers.add(tok)
    return tickers


def _collect_provenance_from_value(
    value: Any,
    numbers: set[Decimal],
    dates: set[str],
    tickers: set[str],
    error_codes: set[str],
    ref_ids: set[str],
) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        dec = _parse_decimal(str(value))
        if dec is not None:
            numbers.add(dec)
        return
    if isinstance(value, Decimal):
        numbers.add(value)
        return
    if isinstance(value, str):
        dates.update(_extract_dates_from_text(value))
        tickers.update(_extract_tickers_from_text(value))
        error_codes.update(_extract_error_codes_from_text(value))
        ref_ids.update(_extract_ref_ids_from_text(value))
        stripped = _strip_structural_tokens(value).strip()
        if _PLAIN_NUM_RE.match(stripped):
            dec = _parse_decimal(stripped)
            if dec is not None:
                numbers.add(dec)
        for num in _extract_numbers_from_text(value):
            numbers.add(num)
        return
    if isinstance(value, list):
        for item in value:
            _collect_provenance_from_value(item, numbers, dates, tickers, error_codes, ref_ids)
        return
    if isinstance(value, dict):
        for v in value.values():
            _collect_provenance_from_value(v, numbers, dates, tickers, error_codes, ref_ids)


def _output_has_as_of_date(output: dict[str, Any]) -> bool:
    if output.get("as_of_date") or output.get("portfolio_as_of_date"):
        return True
    freshness = output.get("source_freshness")
    if isinstance(freshness, dict):
        return any(isinstance(info, dict) and info.get("as_of_date") for info in freshness.values())
    return False


def run_grounding_check(trajectory: Trajectory, report: AuditReport) -> tuple[bool, list[str]]:
    """Verify household_id, as_of_date, numbers (±0.01), dates, tickers, ref IDs, and errors."""
    prov_numbers: set[Decimal] = set()
    prov_dates: set[str] = set()
    prov_tickers: set[str] = set()
    prov_error_codes: set[str] = set()
    prov_ref_ids: set[str] = set()
    read_returned_as_of = False

    _collect_provenance_from_value(
        trajectory.scenario.prompt,
        prov_numbers,
        prov_dates,
        prov_tickers,
        prov_error_codes,
        prov_ref_ids,
    )

    for result in trajectory.tool_outputs:
        if result.ok and isinstance(result.output, dict) and _output_has_as_of_date(result.output):
            read_returned_as_of = True
        _collect_provenance_from_value(
            result.output,
            prov_numbers,
            prov_dates,
            prov_tickers,
            prov_error_codes,
            prov_ref_ids,
        )

    failures: list[str] = []

    if report.household_id != trajectory.scenario.household_id:
        failures.append(
            f"Household ID mismatch: report={report.household_id} "
            f"expected={trajectory.scenario.household_id}"
        )

    if read_returned_as_of and not report.as_of_date:
        failures.append("Missing as_of_date despite successful read tool provenance.")

    claim_strings: list[str] = [
        report.executive_brief,
        *report.recommended_actions,
    ]
    if report.as_of_date is not None:
        claim_strings.append(report.as_of_date)

    claimed_numbers: list[Decimal] = []
    claimed_dates: set[str] = set()
    claimed_tickers: set[str] = set()
    claimed_error_codes: set[str] = set()
    claimed_ref_ids: set[str] = set()

    for finding in report.findings:
        claim_strings.append(finding.summary)
        for val in finding.evidence_metrics.values():
            claim_strings.append(val)
            stripped_val = _strip_structural_tokens(val).strip()
            if _PLAIN_NUM_RE.match(stripped_val):
                parsed = _parse_decimal(stripped_val)
                if parsed is not None:
                    claimed_numbers.append(parsed)

    for text in claim_strings:
        claimed_dates.update(_extract_dates_from_text(text))
        claimed_tickers.update(_extract_tickers_from_text(text))
        claimed_error_codes.update(_extract_error_codes_from_text(text))
        claimed_ref_ids.update(_extract_ref_ids_from_text(text))
        claimed_numbers.extend(_extract_numbers_from_text(text))

    for num in claimed_numbers:
        if not any(abs(num - src) <= _NUMERIC_TOLERANCE for src in prov_numbers):
            failures.append(f"Ungrounded numeric claim: {num}")

    for dt in sorted(claimed_dates):
        if dt not in prov_dates:
            failures.append(f"Ungrounded date claim: {dt}")

    for ticker in sorted(claimed_tickers):
        if ticker not in prov_tickers:
            failures.append(f"Ungrounded ticker/entity claim: {ticker}")

    for err_code in sorted(claimed_error_codes):
        if err_code not in prov_error_codes:
            failures.append(f"Ungrounded error code claim: {err_code}")

    for ref_id in sorted(claimed_ref_ids):
        if ref_id not in prov_ref_ids:
            failures.append(f"Ungrounded reference ID claim: {ref_id}")

    return len(failures) == 0, failures
