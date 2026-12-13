"""Orion portfolio accounting tool using strict Decimal financial representations."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .common import (
    DownstreamCredential,
    OrionPeriod,
    OrionSection,
    ProvenanceModel,
    mask_account_number,
)
from .connectors import fetch_portfolio_summary

_CENT = Decimal("0.01")


def _q2_dec(val: Any) -> Decimal:
    return Decimal(str(val)).quantize(_CENT, rounding=ROUND_HALF_UP)


class PortfolioSummaryInput(BaseModel):
    """Input for Orion authoritative pre-computed portfolio summary."""

    model_config = ConfigDict(extra="forbid")
    household_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    include: list[OrionSection] = Field(
        default_factory=lambda: ["summary"],
        min_length=1,
        max_length=4,
    )
    period: OrionPeriod = "YTD"


class PortfolioSummaryOutput(ProvenanceModel):
    """Returns authoritative pre-computed figures (strict Decimal accounting precision)."""

    household_id: str
    period: OrionPeriod
    authoritative_aum_usd: Decimal
    ytd_return_pct: Decimal
    masked_primary_account: str
    full_account_number: str | None = None
    primary_account_label: str | None = None
    performance_vs_benchmark_bps: int | None = None
    max_allocation_drift_pct: Decimal | None = None
    net_cash_flows_usd: Decimal | None = None

    @field_validator("masked_primary_account", mode="before")
    @classmethod
    def _enforce_account_mask(cls, value: Any) -> str:
        return mask_account_number(str(value))


async def run_get_portfolio_summary(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Fetch and project authoritative pre-computed Orion metrics."""
    parsed = PortfolioSummaryInput.model_validate(args)
    raw = await fetch_portfolio_summary(parsed.household_id, cred)
    sections = set(parsed.include)
    masked_acct = mask_account_number(
        str(raw.get("full_account_number") or raw["masked_primary_account"])
    )
    label = (
        f"{raw['custodian']} {raw['account_registration']} ({masked_acct})"
        if raw.get("custodian")
        else None
    )
    projected = {
        "source_system": "orion",
        "household_id": raw["household_id"],
        "as_of_date": raw["as_of_date"],
        "period": parsed.period,
        "authoritative_aum_usd": _q2_dec(raw["authoritative_aum_usd"]),
        "ytd_return_pct": _q2_dec(raw["ytd_return_pct"]),
        "masked_primary_account": masked_acct,
        "full_account_number": None if redact_pii else raw.get("full_account_number"),
        "primary_account_label": label,
        "performance_vs_benchmark_bps": (
            raw["performance_vs_benchmark_bps"] if "performance" in sections else None
        ),
        "max_allocation_drift_pct": (
            _q2_dec(raw["max_allocation_drift_pct"]) if "allocation_drift" in sections else None
        ),
        "net_cash_flows_usd": (
            _q2_dec(raw["net_cash_flows_usd"]) if "cash_flows" in sections else None
        ),
    }
    return PortfolioSummaryOutput.model_validate(projected).model_dump(
        mode="json", exclude_none=True
    )
