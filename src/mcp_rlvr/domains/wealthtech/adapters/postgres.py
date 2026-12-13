"""Production read-replica PostgreSQL DataBackend stub."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mcp_rlvr.domains.wealthtech.adapters.protocol import PIIContext


class PostgresReadReplicaConfig(BaseModel):
    """Configuration for a firm-owned read-only PostgreSQL replica."""

    model_config = ConfigDict(extra="forbid")

    dsn_env_var: str = Field(default="MCP_WEALTHTECH_PG_READONLY_DSN")
    statement_timeout_ms: int = Field(default=3000, ge=250, le=30000)
    pool_min_size: int = Field(default=2, ge=1, le=32)
    pool_max_size: int = Field(default=16, ge=1, le=64)
    application_name: str = "mcp-rlvr-dataprep-ro"


class PostgresReadReplicaAdapter:
    """Production DataBackend stub backed by a read-only PostgreSQL warehouse replica."""

    SQL_GET_HOUSEHOLD = """
        SELECT household_id, orion_household_id, household_name, advisor_id,
               advisor_team, tax_state, timezone, preferred_channel, phone,
               risk_tolerance, risk_tolerance_updated_at, free_text_constraints,
               aum_reported_crm, as_of_date, last_meeting_summary
        FROM crm_households
        WHERE household_id = %(household_id)s
    """

    SQL_GET_PORTFOLIO_SUMMARY = """
        SELECT household_id, as_of_date, authoritative_aum_usd, ytd_return_pct,
               account_number, custodian, account_registration,
               performance_vs_benchmark_bps, max_allocation_drift_pct, net_cash_flows_usd
        FROM orion_portfolio_summary_mv
        WHERE household_id = %(household_id)s
        ORDER BY as_of_date DESC
        LIMIT 1
    """

    def __init__(self, config: PostgresReadReplicaConfig) -> None:
        self.config = config

    def _require_connection(self) -> Any:
        raise NotImplementedError(
            f"PostgresReadReplicaAdapter is a production stub; configure psycopg pool "
            f"via env var {self.config.dsn_env_var} in production deployment."
        )

    def get_household(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_connection()
        return None

    def get_members(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_connection()
        return []

    def get_open_tasks(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_connection()
        return []

    def get_ips_policy(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_connection()
        return None

    def get_accounts(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_connection()
        return []

    def get_tax_lots(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        del household_id, account_id, ticker
        self._require_connection()
        return []

    def get_transactions_60d(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        del household_id, account_id, ticker
        self._require_connection()
        return []

    def get_meeting_notes(self, household_id: str, limit: int = 3) -> list[dict[str, Any]]:
        del household_id, limit
        self._require_connection()
        return []

    def get_pii_entities(self, household_id: str) -> PIIContext:
        del household_id
        self._require_connection()
        return PIIContext()

    def resolve_households_by_name(self, household_name: str) -> list[dict[str, Any]]:
        del household_name
        self._require_connection()
        return []

    def get_household_brief_raw(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_connection()
        return None

    def get_portfolio_summary_raw(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_connection()
        return None

    def get_upcoming_meetings(
        self,
        advisor_oid: str,
        days_ahead: int,
        reference_date: date,
    ) -> list[dict[str, Any]]:
        del advisor_oid, days_ahead, reference_date
        self._require_connection()
        return []

    def get_zocks_meeting_prep_raw(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_connection()
        return None

    def create_salesforce_task(
        self,
        payload: dict[str, Any],
        advisor_oid: str,
        reference_date: date,
    ) -> dict[str, Any]:
        del payload, advisor_oid, reference_date
        raise PermissionError("PostgresReadReplicaAdapter is strictly read-only.")

    def get_beneficiary_records(self, household_id: str) -> list[dict[str, Any]]:
        del household_id
        self._require_connection()
        return []

    def get_fee_billing(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_connection()
        return None

    def get_compliance_disclosures(self, household_id: str) -> dict[str, Any] | None:
        del household_id
        self._require_connection()
        return None
