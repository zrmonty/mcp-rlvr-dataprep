"""Production Salesforce Financial Services Cloud (FSC) REST/SOQL adapter stub."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mcp_rlvr.domains.wealthtech.adapters.protocol import PIIContext


class SalesforceFSCConfig(BaseModel):
    """OAuth2 OBO / SOQL configuration for Salesforce Financial Services Cloud."""

    model_config = ConfigDict(extra="forbid")

    instance_url_env_var: str = Field(default="MCP_SF_INSTANCE_URL")
    api_version: str = "v61.0"
    obo_token_env_var: str = Field(default="MCP_SF_OBO_ACCESS_TOKEN")
    timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)


class SalesforceFSCAdapter:
    """Production Salesforce FSC adapter stub implementing CRM & HITL Task endpoints."""

    def __init__(self, config: SalesforceFSCConfig) -> None:
        self.config = config

    def _require_client(self) -> Any:
        raise NotImplementedError(
            f"SalesforceFSCAdapter is a production stub; configure OBO credentials via "
            f"{self.config.instance_url_env_var} and {self.config.obo_token_env_var}."
        )

    def get_household(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_client()
        return None

    def get_members(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_client()
        return []

    def get_open_tasks(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_client()
        return []

    def get_ips_policy(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_client()
        return None

    def get_accounts(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_client()
        return []

    def get_tax_lots(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        del household_id, account_id, ticker
        self._require_client()
        return []

    def get_transactions_60d(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        del household_id, account_id, ticker
        self._require_client()
        return []

    def get_meeting_notes(self, household_id: str, limit: int = 3) -> list[dict[str, Any]]:
        del household_id, limit
        self._require_client()
        return []

    def get_pii_entities(self, household_id: str) -> PIIContext:
        del household_id
        self._require_client()
        return PIIContext()

    def resolve_households_by_name(self, household_name: str) -> list[dict[str, Any]]:
        del household_name
        self._require_client()
        return []

    def get_household_brief_raw(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_client()
        return None

    def get_portfolio_summary_raw(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_client()
        return None

    def get_upcoming_meetings(
        self,
        advisor_oid: str,
        days_ahead: int,
        reference_date: date,
    ) -> list[dict[str, Any]]:
        del advisor_oid, days_ahead, reference_date
        self._require_client()
        return []

    def get_zocks_meeting_prep_raw(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_client()
        return None

    def create_salesforce_task(
        self,
        payload: dict[str, Any],
        advisor_oid: str,
        reference_date: date,
    ) -> dict[str, Any]:
        del payload, advisor_oid, reference_date
        self._require_client()
        return {}

    def get_beneficiary_records(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_client()
        return []

    def get_fee_billing(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_client()
        return None

    def get_compliance_disclosures(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_client()
        return None
