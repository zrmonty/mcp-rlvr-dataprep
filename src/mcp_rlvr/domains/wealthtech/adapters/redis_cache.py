"""Redis rolling 5-business-day lookahead cache adapter wrapping any DataBackend."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mcp_rlvr.domains.wealthtech.adapters.protocol import DataBackend, PIIContext
from mcp_rlvr.domains.wealthtech.db_schema import business_days_between
from mcp_rlvr.domains.wealthtech.tools.common import get_reference_date


class RedisLookaheadCacheConfig(BaseModel):
    """Configuration for rolling 5-business-day lookahead caching."""

    model_config = ConfigDict(extra="forbid")

    redis_url_env_var: str = Field(default="MCP_WEALTHTECH_REDIS_URL")
    key_prefix: str = Field(default="mcp:wealthtech:v1")
    lookahead_business_days: int = Field(default=5, ge=1, le=20)
    ttl_seconds: int = Field(default=3600, ge=60, le=86400)


def _advance_business_days(anchor: date, n: int) -> date:
    cursor = anchor
    remaining = n
    while remaining > 0:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            remaining -= 1
    return cursor


class RedisLookaheadCacheAdapter:
    """DataBackend decorator implementing rolling 5-business-day lookahead caching."""

    def __init__(
        self,
        upstream: DataBackend,
        config: RedisLookaheadCacheConfig | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self._upstream = upstream
        self.config = config or RedisLookaheadCacheConfig()
        self._redis = redis_client
        self._memory_store: dict[str, tuple[date, str]] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def _cache_key(self, namespace: str, identifier: str) -> str:
        return f"{self.config.key_prefix}:{namespace}:{identifier}"

    def _get_cached(self, key: str, as_of: date) -> Any | None:
        if self._redis is not None:
            raw = self._redis.get(key)
            if raw is not None:
                self.cache_hits += 1
                return json.loads(raw)
        elif key in self._memory_store:
            cached_date, payload = self._memory_store[key]
            if business_days_between(cached_date, as_of) <= self.config.lookahead_business_days:
                self.cache_hits += 1
                return json.loads(payload)
            del self._memory_store[key]
        self.cache_misses += 1
        return None

    def _set_cached(self, key: str, value: Any, as_of: date) -> None:
        serialized = json.dumps(value, default=str)
        if self._redis is not None:
            self._redis.setex(key, self.config.ttl_seconds, serialized)
        else:
            self._memory_store[key] = (as_of, serialized)

    def invalidate_household(self, household_id: str) -> None:
        """Evict cached entries for ``household_id`` after a mutating write."""
        for ns in ("brief", "portfolio", "zocks"):
            key = self._cache_key(ns, household_id)
            if self._redis is not None:
                self._redis.delete(key)
            else:
                self._memory_store.pop(key, None)

    def warm_lookahead(
        self,
        advisor_oid: str,
        reference_date: date,
    ) -> list[str]:
        """Pre-warm households with upcoming meetings in the rolling 5-business-day window."""
        horizon = _advance_business_days(reference_date, self.config.lookahead_business_days)
        days_span = max(1, (horizon - reference_date).days)
        meetings = self.get_upcoming_meetings(advisor_oid, days_span, reference_date)
        warmed: list[str] = []
        for mtg in meetings:
            hh_id = mtg.get("household_id")
            if isinstance(hh_id, str) and hh_id:
                self.get_household_brief_raw(hh_id)
                self.get_portfolio_summary_raw(hh_id)
                self.get_zocks_meeting_prep_raw(hh_id)
                warmed.append(hh_id)
        return warmed

    # Delegated and cached DataBackend methods
    def get_household(self, household_id: str) -> dict[str, Any] | None:
        return self._upstream.get_household(household_id)

    def get_members(self, household_id: str) -> list[dict[str, Any]]:
        return self._upstream.get_members(household_id)

    def get_open_tasks(self, household_id: str) -> list[dict[str, Any]]:
        return self._upstream.get_open_tasks(household_id)

    def get_ips_policy(self, household_id: str) -> dict[str, Any] | None:
        return self._upstream.get_ips_policy(household_id)

    def get_accounts(self, household_id: str) -> list[dict[str, Any]]:
        return self._upstream.get_accounts(household_id)

    def get_tax_lots(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._upstream.get_tax_lots(household_id, account_id=account_id, ticker=ticker)

    def get_transactions_60d(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._upstream.get_transactions_60d(
            household_id, account_id=account_id, ticker=ticker
        )

    def get_meeting_notes(self, household_id: str, limit: int = 3) -> list[dict[str, Any]]:
        return self._upstream.get_meeting_notes(household_id, limit=limit)

    def get_pii_entities(self, household_id: str) -> PIIContext:
        return self._upstream.get_pii_entities(household_id)

    def resolve_households_by_name(self, household_name: str) -> list[dict[str, Any]]:
        return self._upstream.resolve_households_by_name(household_name)

    def get_household_brief_raw(self, household_id: str) -> dict[str, Any] | None:
        key = self._cache_key("brief", household_id)
        cached = self._get_cached(key, get_reference_date())
        if cached is not None:
            return dict(cached)
        fresh = self._upstream.get_household_brief_raw(household_id)
        if fresh is not None:
            as_of = date.fromisoformat(str(fresh.get("as_of_date", "2026-01-01"))[:10])
            self._set_cached(key, fresh, as_of)
        return fresh

    def get_portfolio_summary_raw(self, household_id: str) -> dict[str, Any] | None:
        key = self._cache_key("portfolio", household_id)
        cached = self._get_cached(key, get_reference_date())
        if cached is not None:
            return dict(cached)
        fresh = self._upstream.get_portfolio_summary_raw(household_id)
        if fresh is not None:
            as_of = date.fromisoformat(str(fresh.get("as_of_date", "2026-01-01"))[:10])
            self._set_cached(key, fresh, as_of)
        return fresh

    def get_upcoming_meetings(
        self,
        advisor_oid: str,
        days_ahead: int,
        reference_date: date,
    ) -> list[dict[str, Any]]:
        key = self._cache_key("msgraph", f"{advisor_oid}:{days_ahead}:{reference_date.isoformat()}")
        cached = self._get_cached(key, reference_date)
        if cached is not None:
            return list(cached)
        fresh = self._upstream.get_upcoming_meetings(advisor_oid, days_ahead, reference_date)
        self._set_cached(key, fresh, reference_date)
        return fresh

    def get_zocks_meeting_prep_raw(self, household_id: str) -> dict[str, Any] | None:
        key = self._cache_key("zocks", household_id)
        cached = self._get_cached(key, get_reference_date())
        if cached is not None:
            return dict(cached)
        fresh = self._upstream.get_zocks_meeting_prep_raw(household_id)
        if fresh is not None:
            as_of = date.fromisoformat(str(fresh.get("as_of_date", "2026-01-01"))[:10])
            self._set_cached(key, fresh, as_of)
        return fresh

    def create_salesforce_task(
        self,
        payload: dict[str, Any],
        advisor_oid: str,
        reference_date: date,
    ) -> dict[str, Any]:
        result = self._upstream.create_salesforce_task(payload, advisor_oid, reference_date)
        self.invalidate_household(str(payload["household_id"]))
        return result

    def get_beneficiary_records(self, household_id: str) -> list[dict[str, Any]]:
        """Delegate beneficiary & estate record lookup to upstream backend."""
        return self._upstream.get_beneficiary_records(household_id)

    def get_fee_billing(self, household_id: str) -> dict[str, Any] | None:
        """Delegate quarterly advisory fee billing lookup to upstream backend."""
        return self._upstream.get_fee_billing(household_id)

    def get_compliance_disclosures(self, household_id: str) -> dict[str, Any] | None:
        """Delegate Form ADV / CRS / Reg BI disclosure lookup to upstream backend."""
        return self._upstream.get_compliance_disclosures(household_id)
