"""Shared provenance models, deterministic reference clock, and re-exported PII/IPI guards."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .pii_guard import (
    DeterministicPIIFloor,
    PIIFinding,
    mask_account_number,
    mask_email_domain,
    mask_entity_value,
    mask_phone_last4,
)
from .pii_guard import derive_age_context as _derive_age_context_at
from .prompt_guard import (
    UNTRUSTED_EXTERNAL_SYSTEMS,
    detect_prompt_injection,
    normalize_for_ipi_scan,
    sanitize_untrusted_payload,
    wrap_untrusted_envelope,
)

SourceSystem = Literal["salesforce", "orion", "msgraph", "zocks"]
OrionSection = Literal["summary", "performance", "allocation_drift", "cash_flows"]
OrionPeriod = Literal["MTD", "QTD", "YTD", "1Y"]
_STALE_DAYS: dict[SourceSystem, int] = {
    "orion": 3,
    "salesforce": 7,
    "msgraph": 1,
    "zocks": 90,
}

_DEFAULT_REF_DATE = date(2026, 6, 15)
_REF_DATE_VAR: ContextVar[date] = ContextVar("mcp_rlvr_reference_date", default=_DEFAULT_REF_DATE)


def get_reference_date() -> date:
    """Return the active deterministic episode reference date."""
    return _REF_DATE_VAR.get()


@contextmanager
def reference_clock(ref_date: date) -> Iterator[None]:
    """Bind the deterministic reference date for the duration of a tool call."""
    token = _REF_DATE_VAR.set(ref_date)
    try:
        yield
    finally:
        _REF_DATE_VAR.reset(token)


def _utc_today() -> str:
    return get_reference_date().isoformat()


def _utc_now_iso() -> str:
    ref = get_reference_date()
    return datetime(ref.year, ref.month, ref.day, 12, 0, 0, tzinfo=UTC).isoformat()


def derive_age_context(dob_iso: str, ref_date: date | None = None) -> dict[str, Any]:
    """Derive age, birth month, and SECURE 2.0 RMD eligibility using deterministic clock."""
    return _derive_age_context_at(dob_iso, ref_date or get_reference_date())


class HouseholdMismatchError(ValueError):
    """Raised when expected_household_name does not match household_id (HTTP 409)."""


class ConnectorRLSError(PermissionError):
    """Raised when a syntactically valid household_id is outside caller entitlement (HTTP 403)."""


class PolicyDeniedError(PermissionError):
    """Raised when OPA entitlement, IPI, money-movement, or write-hygiene policy denies a call."""


@dataclass(slots=True)
class DownstreamCredential:
    """Per-system delegated credential context passed to reference tool handlers."""

    acting_user_oid: str
    target_system: SourceSystem
    backend: Any
    opa_deny: bool = False
    unavailable_sources: dict[str, str] | None = None
    authorized_household_ids: frozenset[str] | None = None


class ProvenanceModel(BaseModel):
    """Consistent source, freshness & redaction provenance attached to every gateway DTO."""

    model_config = ConfigDict(extra="ignore")
    source_system: SourceSystem
    as_of_date: str
    retrieved_at_utc: str = Field(default_factory=_utc_now_iso)
    data_age_days: int | None = None
    is_stale: bool = False
    redactions_applied: bool = False

    @model_validator(mode="after")
    def _compute_staleness(self) -> ProvenanceModel:
        try:
            age = max(0, (get_reference_date() - date.fromisoformat(self.as_of_date[:10])).days)
        except ValueError:
            return self
        self.data_age_days = age
        self.is_stale = age > _STALE_DAYS[self.source_system]
        return self


__all__ = [
    "UNTRUSTED_EXTERNAL_SYSTEMS",
    "_STALE_DAYS",
    "ConnectorRLSError",
    "DeterministicPIIFloor",
    "DownstreamCredential",
    "HouseholdMismatchError",
    "OrionPeriod",
    "OrionSection",
    "PIIFinding",
    "PolicyDeniedError",
    "ProvenanceModel",
    "SourceSystem",
    "_utc_now_iso",
    "_utc_today",
    "derive_age_context",
    "detect_prompt_injection",
    "get_reference_date",
    "mask_account_number",
    "mask_email_domain",
    "mask_entity_value",
    "mask_phone_last4",
    "normalize_for_ipi_scan",
    "reference_clock",
    "sanitize_untrusted_payload",
    "wrap_untrusted_envelope",
]
