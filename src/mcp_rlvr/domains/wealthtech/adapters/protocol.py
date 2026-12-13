"""Typed DataBackend Protocol shared by SQLite sandbox and production stubs."""

from __future__ import annotations

from datetime import date
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class PIIContext(BaseModel):
    """Raw PII entities registered for deterministic Presidio redaction simulation."""

    model_config = ConfigDict(extra="forbid")

    household_name: str = ""
    member_names: list[str] = Field(default_factory=list)
    ssns: list[str] = Field(default_factory=list)
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    account_numbers: list[str] = Field(default_factory=list)


@runtime_checkable
class DataBackend(Protocol):
    """Typed data interface abstracting SQLite sandbox and production connectors."""

    def get_household(self, household_id: str) -> dict[str, Any] | None:
        """Fetch CRM household record by identifier."""
        ...

    def get_members(self, household_id: str) -> list[dict[str, Any]]:
        """Fetch ordered CRM household member records."""
        ...

    def get_open_tasks(self, household_id: str) -> list[dict[str, Any]]:
        """Fetch ordered open CRM tasks for a household."""
        ...

    def get_ips_policy(self, household_id: str) -> dict[str, Any] | None:
        """Fetch active Investment Policy Statement (IPS) for a household."""
        ...

    def get_accounts(self, household_id: str) -> list[dict[str, Any]]:
        """Fetch ordered Orion portfolio accounting accounts."""
        ...

    def get_tax_lots(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch ordered Orion tax lots optionally filtered by account_id and/or ticker."""
        ...

    def get_transactions_60d(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch ordered 60-day Orion transactions optionally filtered by account/ticker."""
        ...

    def get_meeting_notes(self, household_id: str, limit: int = 3) -> list[dict[str, Any]]:
        """Fetch most recent Zocks meeting intelligence summaries."""
        ...

    def get_pii_entities(self, household_id: str) -> PIIContext:
        """Return raw household PII tokens for GatewayMiddleware redaction."""
        ...

    # Production TOOL_CATALOG backend methods
    def resolve_households_by_name(self, household_name: str) -> list[dict[str, Any]]:
        """Return bounded ordered Salesforce household matches (up to 5) by name."""
        ...

    def get_household_brief_raw(self, household_id: str) -> dict[str, Any] | None:
        """Fetch Salesforce FSC raw household brief fields before allowlist projection."""
        ...

    def get_portfolio_summary_raw(self, household_id: str) -> dict[str, Any] | None:
        """Fetch Orion authoritative portfolio summary using exact Decimal aggregation."""
        ...

    def get_upcoming_meetings(
        self,
        advisor_oid: str,
        days_ahead: int,
        reference_date: date,
    ) -> list[dict[str, Any]]:
        """Fetch upcoming Microsoft Graph calendar meetings within ``days_ahead``."""
        ...

    def get_zocks_meeting_prep_raw(self, household_id: str) -> dict[str, Any] | None:
        """Fetch latest Zocks meeting prep summary before allowlist projection."""
        ...

    def create_salesforce_task(
        self,
        payload: dict[str, Any],
        advisor_oid: str,
        reference_date: date,
    ) -> dict[str, Any]:
        """Persist a HITL-confirmed Salesforce follow-up Task for one household."""
        ...

    # Extended RIA domain pack backend methods (opt-in ria_extended)
    def get_beneficiary_records(self, household_id: str) -> list[dict[str, Any]]:
        """Fetch ordered beneficiary and estate designation records for a household."""
        ...

    def get_fee_billing(self, household_id: str) -> dict[str, Any] | None:
        """Fetch latest quarterly Orion advisory fee billing reconciliation record."""
        ...

    def get_compliance_disclosures(self, household_id: str) -> dict[str, Any] | None:
        """Fetch latest Form ADV Part 2A, Form CRS, and Reg BI disclosure record."""
        ...
