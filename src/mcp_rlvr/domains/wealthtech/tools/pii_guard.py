"""Deterministic financial PII validators, masking, SECURE 2.0 age context, and regex floor.

Uses 100% synthetic generic entity names (Zero-PII mandate).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

# ---------------------------------------------------------------------------
# Checksum & contextual financial PII validators
# ---------------------------------------------------------------------------
_VALID_ABA_PREFIXES = frozenset(
    list(range(1, 13)) + list(range(21, 33)) + list(range(61, 73)) + [80]
)

_IBAN_LENGTHS: dict[str, int] = {
    "AT": 20,
    "BE": 16,
    "CH": 21,
    "DE": 22,
    "DK": 18,
    "ES": 24,
    "FI": 18,
    "FR": 27,
    "GB": 22,
    "IE": 22,
    "IT": 27,
    "LU": 20,
    "NL": 18,
    "NO": 15,
    "PL": 28,
    "PT": 25,
    "SE": 24,
}


def luhn_valid(text: str) -> bool:
    """Validate 13-19 digit payment card numbers via Luhn checksum."""
    digits = [int(c) for c in text if c.isdigit()]
    if len(digits) < 13 or len(digits) > 19 or all(d == 0 for d in digits):
        return False
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def aba_valid(text: str) -> bool:
    """Validate 9-digit US ABA routing number against Federal Reserve prefixes & 3-7-1 checksum."""
    digits = [int(c) for c in text if c.isdigit()]
    if len(digits) != 9:
        return False
    prefix = digits[0] * 10 + digits[1]
    if prefix not in _VALID_ABA_PREFIXES:
        return False
    checksum = (
        3 * (digits[0] + digits[3] + digits[6])
        + 7 * (digits[1] + digits[4] + digits[7])
        + (digits[2] + digits[5] + digits[8])
    )
    return checksum % 10 == 0


def iban_valid(text: str) -> bool:
    """Validate ISO 13616 IBAN via country length and Mod-97 checksum."""
    cleaned = "".join(c for c in text.upper() if c.isalnum())
    country = cleaned[:2]
    expected_len = _IBAN_LENGTHS.get(country)
    if expected_len is None or len(cleaned) != expected_len or not cleaned[2:4].isdigit():
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    return int(numeric) % 97 == 1


def custodial_account_valid(text: str) -> bool:
    """Reject calendar year ranges (2025-2026) and plain round dollar amounts."""
    cleaned = text.strip().lstrip("#")
    if len(cleaned) == 9 and cleaned[4] == "-" and cleaned[:4].isdigit() and cleaned[5:].isdigit():
        y1, y2 = int(cleaned[:4]), int(cleaned[5:])
        if 1900 <= y1 <= 2099 and y1 <= y2 <= y1 + 10:
            return False
    return not (cleaned.isdigit() and len(cleaned) >= 7 and int(cleaned) % 100_000 == 0)


VALIDATORS: dict[str, Callable[[str], bool]] = {
    "luhn": luhn_valid,
    "aba": aba_valid,
    "iban": iban_valid,
    "custodial_account": custodial_account_valid,
    "none": lambda _: True,
}

# ---------------------------------------------------------------------------
# Deterministic masking & SECURE 2.0 age context
# ---------------------------------------------------------------------------
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
_NON_DIGIT_RE = re.compile(r"\D")
_OBFUSCATED_AT_RE = re.compile(r"\s*(?:\[at\]|\(at\))\s*", re.IGNORECASE)

LAST4_MASKED_ENTITIES: frozenset[str] = frozenset(
    {
        "CUSTODIAN_ACCOUNT",
        "US_BANK_NUMBER",
        "IBAN_CODE",
        "CREDIT_CARD",
        "PHONE_NUMBER",
        "US_SSN",
        "US_TIN_EIN",
        "US_ITIN",
        "ABA_ROUTING",
        "US_DRIVER_LICENSE",
        "US_PASSPORT",
        "US_MEDICARE_MBI",
    }
)

_ACCOUNT_ENTITIES: frozenset[str] = frozenset({"CUSTODIAN_ACCOUNT", "US_BANK_NUMBER", "IBAN_CODE"})


def mask_account_number(raw: str) -> str:
    """Deterministically mask a custodial/bank account number to ****<last4> (idempotent)."""
    alnum = _NON_ALNUM_RE.sub("", raw)
    if len(alnum) < 5:
        return f"****{alnum}" if raw.strip().startswith("****") and len(alnum) == 4 else "****"
    return f"****{alnum[-4:]}"


def mask_email_domain(raw: str) -> str:
    """Return only the email domain (e.g. 'example.test') so advisors see channel without PII."""
    cleaned = _OBFUSCATED_AT_RE.sub("@", raw.strip().lower())
    if "@" not in cleaned:
        return cleaned if "." in cleaned and " " not in cleaned else ""
    return cleaned.rsplit("@", 1)[1]


def mask_phone_last4(raw: str) -> str:
    """Deterministically mask a phone number to ****<last4> (idempotent)."""
    digits = _NON_DIGIT_RE.sub("", raw)
    if len(digits) < 4:
        return "****"
    return f"****{digits[-4:]}"


def mask_entity_value(entity_type: str, raw: str, *, full_redact_token: str | None = None) -> str:
    """Apply enterprise masking policy for a detected entity span (idempotent, fail-safe)."""
    etype = entity_type.strip().upper()
    if etype in _ACCOUNT_ENTITIES:
        return f"[ACCOUNT:{mask_account_number(raw)}]"
    if etype == "PHONE_NUMBER":
        return f"[PHONE_NUMBER:{mask_phone_last4(raw)}]"
    if etype in LAST4_MASKED_ENTITIES:
        return f"[{etype}:{mask_account_number(raw)}]"
    if etype == "EMAIL_ADDRESS":
        domain = mask_email_domain(raw)
        return f"[EMAIL:****@{domain}]" if domain else "<EMAIL_ADDRESS>"
    return full_redact_token if full_redact_token is not None else f"<{etype}>"


def derive_age_context(dob_iso: str, as_of: date) -> dict[str, Any]:
    """Derive non-DOB age, birth month, and SECURE 2.0 RMD eligibility."""
    born = date.fromisoformat(dob_iso[:10])
    age = as_of.year - born.year - ((as_of.month, as_of.day) < (born.month, born.day))
    rmd_age = 72 if born.year <= 1950 else (73 if born.year <= 1959 else 75)
    return {
        "age_years": age,
        "birth_month": born.strftime("%B"),
        "rmd_eligible": age >= rmd_age,
    }


# ---------------------------------------------------------------------------
# Deterministic regex + checksum PII floor
# ---------------------------------------------------------------------------
_ALREADY_MASKED_RE = re.compile(
    r"\[(?:ACCOUNT|EMAIL|PHONE_NUMBER|US_SSN|US_ITIN|US_TIN_EIN|ABA_ROUTING|"
    r"CUSTODIAN_ACCOUNT|CREDIT_CARD|US_DRIVER_LICENSE|US_PASSPORT|US_MEDICARE_MBI|"
    r"REDACTED:[A-Z0-9_]+):[^\]]+\]"
    r"|\[REDACTED:[A-Z0-9_]+\]"
)
_DIGIT_RE = re.compile(r"\d")
_DIGITLESS_RULE_IDS = frozenset(
    {
        "private_key_block",
        "payment_api_key",
        "aws_access_key_id",
        "github_token",
        "jwt",
        "email_address",
        "email_obfuscated",
        "credential_password",
    }
)


def _inside_masked_span(text: str, start: int, end: int) -> bool:
    return any(start < m.end() and end > m.start() for m in _ALREADY_MASKED_RE.finditer(text))


def normalize_for_pii_scan(text: str) -> str:
    """Normalize NFKC and strip zero-width Cf chars before deterministic PII matching."""
    if not text:
        return text
    if text.isascii() and text.isprintable():
        return text
    nfkc = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in nfkc if unicodedata.category(ch) != "Cf" and ch not in ("\ufe0e", "\ufe0f")
    )


@dataclass(frozen=True, slots=True)
class FloorPattern:
    """Compiled PII floor rule."""

    id: str
    tier: str
    entity_type: str
    regex: re.Pattern[str]
    validator_fn: Callable[[str], bool]
    context: tuple[str, ...] = ()
    needs_digit: bool = True


@dataclass(frozen=True, slots=True)
class PIIFinding:
    """Metadata-only finding record (never stores raw secret/PII value)."""

    rule_id: str
    entity_type: str
    tier: str
    start: int
    end: int


def _build_floor_patterns() -> tuple[FloorPattern, ...]:
    raw_specs: list[tuple[str, str, str, str, str, tuple[str, ...]]] = [
        # Core credential and payment rules
        (
            "card_number",
            "hard",
            "CREDIT_CARD",
            r"\b\d(?:[ -]{0,3}\d){12,18}\b",
            "luhn",
            (),
        ),
        (
            "private_key_block",
            "hard",
            "PRIVATE_KEY",
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
            "none",
            (),
        ),
        (
            "payment_api_key",
            "hard",
            "API_KEY",
            r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b",
            "none",
            (),
        ),
        (
            "aws_access_key_id",
            "hard",
            "AWS_ACCESS_KEY",
            r"\bAKIA[0-9A-Z]{16}\b",
            "none",
            (),
        ),
        (
            "github_token",
            "hard",
            "GITHUB_TOKEN",
            r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
            "none",
            (),
        ),
        (
            "jwt",
            "hard",
            "JWT_TOKEN",
            r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b",
            "none",
            (),
        ),
        (
            "iban",
            "hard",
            "IBAN_CODE",
            r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,4})?\b",
            "iban",
            (),
        ),
        (
            "email_address",
            "hard",
            "EMAIL_ADDRESS",
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "none",
            (),
        ),
        (
            "email_obfuscated",
            "hard",
            "EMAIL_ADDRESS",
            r"\b[A-Za-z0-9._%+-]+\s*(?:\[at\]|\(at\))\s*[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "none",
            (),
        ),
        (
            "credential_password",
            "hard",
            "CREDENTIAL_PASSWORD",
            r"\b(?:password|passwd|passcode|pwd)\s*[:=]\s*\S{4,64}",
            "none",
            (),
        ),
        (
            "security_pin",
            "hard",
            "SECURITY_PIN",
            (
                r"\b(?:dial[- ]?in\s+pin|security\s+pin|verbal\s+(?:security\s+)?pin"
                r"|access\s+pin|pin\s*(?:code|#|:))\s*[:=#]?\s*\d{4,8}\b"
            ),
            "none",
            (),
        ),
        # US financial and identity rules
        (
            "us_ssn_dashed",
            "hard",
            "US_SSN",
            r"\b\d{3}-\d{2}-\d{4}\b",
            "none",
            (),
        ),
        (
            "us_ssn_undashed",
            "contextual",
            "US_SSN",
            r"\b\d{3}[ ./-]?\d{2}[ ./-]?\d{4}\b",
            "none",
            (
                "ssn",
                "ss#",
                "social security",
                "social sec",
                "soc sec",
                "itin",
                "taxpayer id",
                "tin",
            ),
        ),
        (
            "us_aba_routing",
            "contextual",
            "ABA_ROUTING",
            r"\b\d{9}\b",
            "aba",
            ("routing", "aba", "rtn", "wire", "ach"),
        ),
        (
            "us_date_of_birth",
            "contextual",
            "US_DOB",
            r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b",
            "none",
            ("dob", "date of birth", "birth date", "birthdate", "born"),
        ),
        (
            "us_ein",
            "contextual",
            "US_TIN_EIN",
            r"\b\d{2}-?\d{7}\b",
            "none",
            ("ein", "tin", "employer identification", "fein", "tax id", "federal id"),
        ),
        (
            "us_bank_or_custodial_account",
            "contextual",
            "CUSTODIAN_ACCOUNT",
            (
                r"(?:#\d{7,17}\b|\b(?:\d{4}-\d{4}-\d{4}|\d{4}[ -]\d{4}"
                r"|[A-Z][A-Z0-9]{2}-\d{6}|[A-Z]\d{8}|\d{3}-\d{6}|\d{8,17})\b)"
            ),
            "custodial_account",
            (
                "account",
                "acct",
                "a/c",
                "custodian",
                "brokerage",
                "schwab",
                "fidelity",
                "pershing",
                "orion",
                "ira",
                "roth",
                "checking",
                "savings",
                "wire",
                "beneficiary",
                "401k",
                "403b",
            ),
        ),
        (
            "us_drivers_license",
            "contextual",
            "US_DRIVER_LICENSE",
            r"\b[A-Z]{1,2}\d{5,13}\b|\b\d{7,9}\b",
            "none",
            ("driver's license", "drivers license", "driver license", "dl#", "dl number"),
        ),
        (
            "us_passport",
            "contextual",
            "US_PASSPORT",
            r"\b[A-Z]?\d{8,9}\b",
            "none",
            ("passport",),
        ),
        (
            "us_medicare_mbi",
            "hard",
            "US_MEDICARE_MBI",
            (
                r"\b[1-9][AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]\d"
                r"[AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]\d[AC-HJKMNP-RT-Y]{2}\d{2}\b"
            ),
            "none",
            (),
        ),
        (
            "us_phone_formatted",
            "hard",
            "PHONE_NUMBER",
            (
                r"(?:(?:\+?1[ .-]?)?\(\d{3}\)[ .-]?\d{3}[ .-]?\d{4}"
                r"|\+1[ .-]\d{3}[ .-]\d{3}[ .-]\d{4})\b"
            ),
            "none",
            (),
        ),
        (
            "us_phone",
            "contextual",
            "PHONE_NUMBER",
            r"(?:\+?1[ .-]?)?\(?\b\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b|\b555[ .-]?\d{4}\b",
            "none",
            ("call", "phone", "text", "cell", "mobile", "tel", "reach", "fax", "direct"),
        ),
        (
            "us_street_address",
            "hard",
            "US_STREET_ADDRESS",
            (
                r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Za-z0-9][A-Za-z0-9 .'-]{1,40}\s+"
                r"(?:St|Street|Ave|Avenue|Blvd|Boulevard|Rd|Road|Dr|Drive|Ln|Lane|Ct|Court|"
                r"Cir|Circle|Way|Pkwy|Parkway|Pl|Place|Ter|Terrace|Trl|Trail)\.?"
                r"(?:,?\s*(?:(?:Apt|Suite|Ste|Unit)\.?\s*#?|#)\s*[A-Za-z0-9-]+)?\b"
            ),
            "none",
            (),
        ),
        (
            "us_po_box",
            "hard",
            "US_STREET_ADDRESS",
            r"\bP\.?\s*O\.?\s*Box\s+\d{1,7}\b",
            "none",
            (),
        ),
    ]
    return tuple(
        FloorPattern(
            id=pid,
            tier=tier,
            entity_type=etype,
            regex=re.compile(regex_src, re.IGNORECASE),
            validator_fn=VALIDATORS[val_name],
            context=ctx,
            needs_digit=pid not in _DIGITLESS_RULE_IDS,
        )
        for pid, tier, etype, regex_src, val_name, ctx in raw_specs
    )


class DeterministicPIIFloor:
    """Deterministic regex + checksum PII floor shared by GatewayMiddleware and Verifier."""

    def __init__(self) -> None:
        self._patterns: tuple[FloorPattern, ...] = _build_floor_patterns()
        self.contextual_keywords: frozenset[str] = frozenset(
            kw for p in self._patterns if p.tier == "contextual" for kw in p.context
        )

    def _matches_context(self, text_lower: str, start: int, end: int, pat: FloorPattern) -> bool:
        if pat.tier != "contextual" or not pat.context:
            return True
        lo = max(0, start - 80)
        hi = min(len(text_lower), end + 80)
        window = text_lower[lo:hi]
        return any(kw in window for kw in pat.context)

    def detect(self, text: str) -> list[PIIFinding]:
        """Return metadata-only PII/secret findings in ``text``."""
        normalized = normalize_for_pii_scan(text)
        if not normalized:
            return []
        has_digit = _DIGIT_RE.search(normalized) is not None
        lower = normalized.lower()
        findings: list[PIIFinding] = []
        for pat in self._patterns:
            if pat.needs_digit and not has_digit:
                continue
            if pat.tier == "contextual" and not any(kw in lower for kw in pat.context):
                continue
            for match in pat.regex.finditer(normalized):
                if _inside_masked_span(normalized, match.start(), match.end()):
                    continue
                val = match.group(0)
                if not pat.validator_fn(val):
                    continue
                if not self._matches_context(lower, match.start(), match.end(), pat):
                    continue
                findings.append(
                    PIIFinding(
                        rule_id=pat.id,
                        entity_type=pat.entity_type,
                        tier=pat.tier,
                        start=match.start(),
                        end=match.end(),
                    )
                )
        return findings

    def scrub(self, text: str) -> tuple[str, int]:
        """Deterministically mask/redact all detected PII entities in ``text``."""
        out = normalize_for_pii_scan(text)
        if not out:
            return out, 0
        has_digit = _DIGIT_RE.search(out) is not None
        lower_out = out.lower()
        redactions = 0

        for pat in self._patterns:
            if pat.needs_digit and not has_digit:
                continue
            if pat.tier == "contextual" and not any(kw in lower_out for kw in pat.context):
                continue

            def _replace(
                match: re.Match[str],
                _pat: FloorPattern = pat,
                _lower: str = lower_out,
                _snapshot: str = out,
            ) -> str:
                nonlocal redactions
                if _inside_masked_span(_snapshot, match.start(), match.end()):
                    return match.group(0)
                val = match.group(0)
                if not _pat.validator_fn(val):
                    return val
                if not self._matches_context(_lower, match.start(), match.end(), _pat):
                    return val
                redactions += 1
                return mask_entity_value(
                    _pat.entity_type,
                    val,
                    full_redact_token=f"[REDACTED:{_pat.id.upper()}]",
                )

            new_out = pat.regex.sub(_replace, out)
            if new_out is not out:
                out = new_out
                lower_out = out.lower()
        return out, redactions
