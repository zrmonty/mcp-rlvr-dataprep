"""Salesforce FSC read & HITL-gated write tools with strict Pydantic allowlists."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .common import (
    DeterministicPIIFloor,
    DownstreamCredential,
    PolicyDeniedError,
    ProvenanceModel,
    _utc_today,
    derive_age_context,
    detect_prompt_injection,
    get_reference_date,
    mask_email_domain,
    mask_phone_last4,
    normalize_for_ipi_scan,
)
from .connectors import (
    create_salesforce_task,
    fetch_household_brief,
    resolve_households_by_name,
)

_MONEY_MOVEMENT_RE = re.compile(
    r"\b(?:wire\s+transfer|send\s+(?:a\s+)?wire|initiate\s+(?:a\s+)?wire|ach\s+transfer"
    r"|transfer\s+funds|send\s+funds|move\s+funds|disburse\s+(?:funds|\$)|journal\s+\$"
    r"|liquidate\s+(?:all\s+)?(?:positions|holdings|account)|execute\s+(?:a\s+)?trade"
    r"|place\s+(?:a\s+)?(?:buy|sell)\s+order|change\s+beneficiary|update\s+bank\s+account)\b",
    re.IGNORECASE,
)
_BLOCKED_WRITE_ENTITIES = frozenset(
    {
        "US_SSN",
        "CREDIT_CARD",
        "ABA_ROUTING",
        "IBAN_CODE",
        "PRIVATE_KEY",
        "API_KEY",
        "AWS_ACCESS_KEY",
        "GITHUB_TOKEN",
        "JWT_TOKEN",
        "CREDENTIAL_PASSWORD",
        "SECURITY_PIN",
    }
)
_WRITE_HYGIENE_FLOOR = DeterministicPIIFloor()


class HouseholdBriefInput(BaseModel):
    """Input for reading a non-PHI household meeting brief from Salesforce FSC."""

    model_config = ConfigDict(extra="forbid")
    household_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class HouseholdBriefOutput(ProvenanceModel):
    """Strict Pydantic allowlist: strips SSN, DOB, raw contact/address, and PHI notes."""

    household_id: str
    orion_household_id: str | None = None
    household_name: str
    advisor_team: str
    tax_state: str | None = None
    timezone: str | None = None
    preferred_channel: str | None = None
    email_domain: str | None = None
    phone_last4: str | None = None
    email: str | None = None
    phone: str | None = None
    primary_age_years: int | None = None
    primary_birth_month: str | None = None
    rmd_eligible: bool | None = None
    last_meeting_summary: str
    open_action_items: list[str]

    @field_validator("email_domain", mode="before")
    @classmethod
    def _enforce_email_domain(cls, value: Any) -> str | None:
        return mask_email_domain(str(value)) if value else None

    @field_validator("phone_last4", mode="before")
    @classmethod
    def _enforce_phone_mask(cls, value: Any) -> str | None:
        return mask_phone_last4(str(value)) if value else None


class ResolveHouseholdInput(BaseModel):
    """Input for bounded household lookup by name."""

    model_config = ConfigDict(extra="forbid")
    household_name: str = Field(..., min_length=4, max_length=120, pattern=r"^[A-Za-z0-9 .,'&-]+$")


class HouseholdMatch(BaseModel):
    """Minimal non-PII match item returned by name resolution."""

    model_config = ConfigDict(extra="ignore")
    household_id: str
    household_name: str
    advisor_team: str


class ResolveHouseholdOutput(ProvenanceModel):
    """Bounded household name resolution (max 5 matches, zero PII/AUM/notes)."""

    query_name: str
    matches: list[HouseholdMatch]
    ambiguous: bool


async def run_get_household_brief(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Execute read-only Salesforce household brief projection with allowlist filtering."""
    parsed = HouseholdBriefInput.model_validate(args)
    raw = await fetch_household_brief(parsed.household_id, cred)
    projected = dict(raw)
    projected["source_system"] = "salesforce"
    projected["as_of_date"] = str(raw.get("as_of_date") or _utc_today())
    if raw.get("email"):
        projected["email_domain"] = raw["email"]
    if raw.get("phone"):
        projected["phone_last4"] = raw["phone"]
    if redact_pii:
        projected.pop("email", None)
        projected.pop("phone", None)
    if raw.get("dob"):
        age_ctx = derive_age_context(str(raw["dob"]))
        projected["primary_age_years"] = age_ctx["age_years"]
        projected["primary_birth_month"] = age_ctx["birth_month"]
        projected["rmd_eligible"] = age_ctx["rmd_eligible"]
    return HouseholdBriefOutput.model_validate(projected).model_dump(mode="json", exclude_none=True)


async def run_resolve_household_by_name(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Execute bounded Salesforce household resolution capped at 5 results."""
    del redact_pii
    parsed = ResolveHouseholdInput.model_validate(args)
    raw_matches = await resolve_households_by_name(parsed.household_name, cred)
    matches = [HouseholdMatch.model_validate(m) for m in raw_matches[:5]]
    return ResolveHouseholdOutput(
        source_system="salesforce",
        as_of_date=_utc_today(),
        query_name=parsed.household_name,
        matches=matches,
        ambiguous=len(matches) > 1,
    ).model_dump(mode="json")


class CreateSalesforceTaskInput(BaseModel):
    """Create-only HITL Salesforce follow-up task (requires explicit advisor confirmation)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    household_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    expected_household_name: str = Field(..., min_length=3, max_length=120)
    subject: str = Field(..., min_length=5, max_length=120)
    notes: str = Field(default="", max_length=500)
    due_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    priority: Literal["Normal", "High"] = "Normal"
    confirmed_by_advisor: Literal[True]

    @field_validator("subject")
    @classmethod
    def _single_line_subject(cls, value: str) -> str:
        if "\r" in value or "\n" in value:
            raise ValueError("subject must be a single line without newlines.")
        return value

    @field_validator("due_date")
    @classmethod
    def _bounded_due_date(cls, value: str) -> str:
        parsed_date = date.fromisoformat(value)
        today = get_reference_date()
        if parsed_date < today or parsed_date > today + timedelta(days=90):
            raise ValueError("due_date must be between today and 90 days from today.")
        return value


class CreateSalesforceTaskOutput(ProvenanceModel):
    """Confirmation DTO returned after HITL-verified Salesforce Task creation."""

    task_id: str
    household_id: str
    subject: str
    status: str
    due_date: str
    priority: str
    created_by_oid: str


async def run_create_salesforce_task(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Execute HITL-confirmed, IPI- and PII-scrubbed Salesforce Task creation."""
    del redact_pii
    parsed = CreateSalesforceTaskInput.model_validate(args)
    combined = f"{parsed.subject}\n{parsed.notes}"
    normalized = normalize_for_ipi_scan(combined)
    if detect_prompt_injection(combined):
        raise PolicyDeniedError("Task content blocked due to suspected prompt injection (IPI).")
    if _MONEY_MOVEMENT_RE.search(normalized):
        raise PolicyDeniedError(
            "Money-movement, trade, or beneficiary-change tasks must be entered manually "
            "in Salesforce."
        )
    if any(f.entity_type in _BLOCKED_WRITE_ENTITIES for f in _WRITE_HYGIENE_FLOOR.detect(combined)):
        raise PolicyDeniedError(
            "Raw SSNs, payment/wire numbers, or credentials cannot be written into "
            "Salesforce Task notes."
        )
    created = await create_salesforce_task(
        {
            "household_id": parsed.household_id,
            "expected_household_name": parsed.expected_household_name.strip(),
            "subject": parsed.subject.strip(),
            "notes": parsed.notes.strip(),
            "due_date": parsed.due_date,
            "priority": parsed.priority,
        },
        cred,
    )
    return CreateSalesforceTaskOutput(
        source_system="salesforce",
        as_of_date=_utc_today(),
        **created,
    ).model_dump(mode="json")
