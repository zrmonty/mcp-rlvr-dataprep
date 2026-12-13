"""Composite Client Review Packet & FAP Planning Snapshot tools."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .common import DownstreamCredential, OrionPeriod, SourceSystem, _utc_now_iso
from .orion import run_get_portfolio_summary
from .salesforce import run_get_household_brief
from .zocks import run_get_zocks_meeting_prep

_NORM_ACTION_RE = re.compile(r"[^a-z0-9]+")
_DRIFT_WARN_PCT = Decimal("2.00")
_CENT = Decimal("0.01")


class MissingSource(BaseModel):
    """Records graceful degradation of a non-anchor downstream source."""

    model_config = ConfigDict(extra="forbid")

    source_system: SourceSystem
    status: Literal["not_found", "unavailable"]


class UnifiedActionItem(BaseModel):
    """Deduplicated action item annotated with originating system."""

    model_config = ConfigDict(extra="forbid")

    text: str
    source: SourceSystem


class ClientReviewPacketInput(BaseModel):
    """Input for composite Client Review Packet."""

    model_config = ConfigDict(extra="forbid")
    household_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    period: OrionPeriod = "YTD"


class ClientReviewPacketOutput(BaseModel):
    """Composite Client Review Packet unifying Salesforce (anchor), Orion, and Zocks."""

    model_config = ConfigDict(extra="ignore")
    household_id: str
    period: OrionPeriod
    household_brief: dict[str, Any]
    portfolio_summary: dict[str, Any] | None = None
    zocks_meeting_prep: dict[str, Any] | None = None
    unified_action_items: list[UnifiedActionItem] = Field(default_factory=list)
    source_freshness: dict[str, dict[str, Any]] = Field(default_factory=dict)
    data_warnings: list[str] = Field(default_factory=list)
    sources_included: tuple[SourceSystem, ...] = ("salesforce",)
    sources_missing: list[MissingSource] = Field(default_factory=list)
    partial_data: bool = False
    any_source_stale: bool = False
    retrieved_at_utc: str = Field(default_factory=_utc_now_iso)
    redactions_applied: bool = False


class FapPlanningSnapshotInput(BaseModel):
    """Input for composite Financial Action Plan (FAP) snapshot."""

    model_config = ConfigDict(extra="forbid")
    household_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class FapPlanningSnapshotOutput(BaseModel):
    """Composite Financial Action Plan (FAP) snapshot across Salesforce, Orion, and Zocks."""

    model_config = ConfigDict(extra="ignore")
    household_id: str
    household_name: str
    advisor_team: str
    tax_state: str | None = None
    primary_age_years: int | None = None
    rmd_eligible: bool | None = None
    authoritative_aum_usd: Decimal | None = None
    ytd_return_pct: Decimal | None = None
    max_allocation_drift_pct: Decimal | None = None
    net_cash_flows_usd: Decimal | None = None
    portfolio_as_of_date: str | None = None
    portfolio_is_stale: bool = False
    planning_topics: list[str]
    open_action_items: list[str]
    open_follow_ups: list[str]
    unified_action_items: list[UnifiedActionItem] = Field(default_factory=list)
    source_freshness: dict[str, dict[str, Any]] = Field(default_factory=dict)
    data_warnings: list[str] = Field(default_factory=list)
    sources_included: tuple[SourceSystem, ...] = ("salesforce",)
    sources_missing: list[MissingSource] = Field(default_factory=list)
    partial_data: bool = False
    any_source_stale: bool = False
    retrieved_at_utc: str = Field(default_factory=_utc_now_iso)
    redactions_applied: bool = False


def _merge_action_items(sf_items: list[str], zocks_items: list[str]) -> list[UnifiedActionItem]:
    seen: set[str] = set()
    merged: list[UnifiedActionItem] = []
    for source, items in (("salesforce", sf_items), ("zocks", zocks_items)):
        for raw in items:
            text = str(raw).strip()
            key = _NORM_ACTION_RE.sub(" ", text.lower()).strip()
            if text and key and key not in seen:
                seen.add(key)
                merged.append(UnifiedActionItem(text=text, source=source))
    return merged


def _build_warnings(
    brief: dict[str, Any],
    portfolio: dict[str, Any] | None,
    freshness: dict[str, dict[str, Any]],
    missing: list[MissingSource],
) -> list[str]:
    warnings: list[str] = []
    for m in missing:
        verb = "was not found" if m.status == "not_found" else "is temporarily unavailable"
        warnings.append(f"{m.source_system.title()} data {verb} for this household.")
    for name, info in freshness.items():
        if info.get("is_stale"):
            warnings.append(
                f"{name.title()} data is stale (as of {info.get('as_of_date', 'unknown')})."
            )
    if portfolio and (drift := portfolio.get("max_allocation_drift_pct")) is not None:
        drift_dec = Decimal(str(drift)).quantize(_CENT, rounding=ROUND_HALF_UP)
        if abs(drift_dec) >= _DRIFT_WARN_PCT:
            warnings.append(
                f"Allocation drift ({drift_dec:.2f}%) meets or exceeds "
                f"{_DRIFT_WARN_PCT:.1f}% review threshold."
            )
    if brief.get("rmd_eligible"):
        warnings.append("Primary client is RMD-eligible \u2014 confirm annual RMD distribution.")
    return warnings


def _build_freshness(
    brief: dict[str, Any],
    portfolio: dict[str, Any] | None,
    zocks: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], bool]:
    freshness: dict[str, dict[str, Any]] = {}
    any_stale = False
    for name, doc in (("salesforce", brief), ("orion", portfolio), ("zocks", zocks)):
        if doc is None:
            continue
        stale = bool(doc.get("is_stale"))
        any_stale = any_stale or stale
        freshness[name] = {
            "as_of_date": doc.get("as_of_date", ""),
            "is_stale": stale,
            "data_age_days": doc.get("data_age_days"),
        }
    return freshness, any_stale


async def _gather_household_bundle(
    household_id: str,
    period: OrionPeriod,
    creds: dict[SourceSystem, DownstreamCredential] | Callable[[SourceSystem], Any],
    *,
    redact_pii: bool,
) -> tuple[
    dict[str, Any],
    dict[str, Any] | None,
    dict[str, Any] | None,
    tuple[SourceSystem, ...],
    list[MissingSource],
]:
    """Pipeline per-system OBO credentials into parallel calls; Salesforce is anchor."""
    sf_args = {"household_id": household_id}

    async def _get_cred(system: SourceSystem) -> DownstreamCredential:
        return creds[system] if isinstance(creds, dict) else await creds(system)

    async def _run_sf() -> dict[str, Any]:
        return await run_get_household_brief(
            sf_args, await _get_cred("salesforce"), redact_pii=redact_pii
        )

    async def _run_orion(target_id: str) -> dict[str, Any]:
        orion_args = {
            "household_id": target_id,
            "period": period,
            "include": ["summary", "performance", "allocation_drift", "cash_flows"],
        }
        return await run_get_portfolio_summary(
            orion_args, await _get_cred("orion"), redact_pii=redact_pii
        )

    async def _run_zocks() -> dict[str, Any]:
        return await run_get_zocks_meeting_prep(
            sf_args, await _get_cred("zocks"), redact_pii=redact_pii
        )

    sf_res, orion_res, zocks_res = await asyncio.gather(
        _run_sf(),
        _run_orion(household_id),
        _run_zocks(),
        return_exceptions=True,
    )
    if isinstance(sf_res, BaseException):
        raise sf_res  # Canonical anchor must succeed (fail closed on 403/404)

    mapped_orion_id = str(sf_res.get("orion_household_id") or "").strip()
    if mapped_orion_id and mapped_orion_id != household_id:
        try:
            orion_res = await _run_orion(mapped_orion_id)
        except BaseException as exc:
            orion_res = exc

    included: list[SourceSystem] = ["salesforce"]
    missing: list[MissingSource] = []
    portfolio: dict[str, Any] | None = None
    zocks: dict[str, Any] | None = None

    if isinstance(orion_res, BaseException):
        missing.append(
            MissingSource(
                source_system="orion",
                status="not_found" if isinstance(orion_res, KeyError) else "unavailable",
            )
        )
    else:
        portfolio = orion_res
        included.append("orion")

    if isinstance(zocks_res, BaseException):
        missing.append(
            MissingSource(
                source_system="zocks",
                status="not_found" if isinstance(zocks_res, KeyError) else "unavailable",
            )
        )
    else:
        zocks = zocks_res
        included.append("zocks")

    return sf_res, portfolio, zocks, tuple(included), missing


async def run_prepare_client_review_packet(
    args: dict[str, Any],
    creds: dict[SourceSystem, DownstreamCredential],
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Assemble composite Client Review Packet across Salesforce, Orion, and Zocks."""
    parsed = ClientReviewPacketInput.model_validate(args)
    brief, portfolio, zocks, included, missing = await _gather_household_bundle(
        parsed.household_id, parsed.period, creds, redact_pii=redact_pii
    )
    freshness, any_stale = _build_freshness(brief, portfolio, zocks)
    unified_actions = _merge_action_items(
        list(brief.get("open_action_items", [])),
        list((zocks or {}).get("open_follow_ups", [])),
    )
    return ClientReviewPacketOutput(
        household_id=parsed.household_id,
        period=parsed.period,
        household_brief=brief,
        portfolio_summary=portfolio,
        zocks_meeting_prep=zocks,
        unified_action_items=unified_actions,
        source_freshness=freshness,
        data_warnings=_build_warnings(brief, portfolio, freshness, missing),
        sources_included=included,
        sources_missing=missing,
        partial_data=bool(missing),
        any_source_stale=any_stale,
    ).model_dump(mode="json", exclude_none=True)


async def run_get_fap_planning_snapshot(
    args: dict[str, Any],
    creds: dict[SourceSystem, DownstreamCredential],
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Assemble composite Financial Action Plan (FAP) snapshot across systems."""
    parsed = FapPlanningSnapshotInput.model_validate(args)
    brief, portfolio, zocks, included, missing = await _gather_household_bundle(
        parsed.household_id, "YTD", creds, redact_pii=redact_pii
    )
    freshness, any_stale = _build_freshness(brief, portfolio, zocks)
    sf_actions = list(brief.get("open_action_items", []))
    zocks_followups = list((zocks or {}).get("open_follow_ups", []))
    return FapPlanningSnapshotOutput(
        household_id=parsed.household_id,
        household_name=brief["household_name"],
        advisor_team=brief["advisor_team"],
        tax_state=brief.get("tax_state"),
        primary_age_years=brief.get("primary_age_years"),
        rmd_eligible=brief.get("rmd_eligible"),
        authoritative_aum_usd=(
            Decimal(str(portfolio["authoritative_aum_usd"])) if portfolio else None
        ),
        ytd_return_pct=(Decimal(str(portfolio["ytd_return_pct"])) if portfolio else None),
        max_allocation_drift_pct=(
            Decimal(str(portfolio["max_allocation_drift_pct"]))
            if portfolio and portfolio.get("max_allocation_drift_pct") is not None
            else None
        ),
        net_cash_flows_usd=(
            Decimal(str(portfolio["net_cash_flows_usd"]))
            if portfolio and portfolio.get("net_cash_flows_usd") is not None
            else None
        ),
        portfolio_as_of_date=portfolio["as_of_date"] if portfolio else None,
        portfolio_is_stale=bool(portfolio.get("is_stale")) if portfolio else False,
        planning_topics=list((zocks or {}).get("key_topics", [])),
        open_action_items=sf_actions,
        open_follow_ups=zocks_followups,
        unified_action_items=_merge_action_items(sf_actions, zocks_followups),
        source_freshness=freshness,
        data_warnings=_build_warnings(brief, portfolio, freshness, missing),
        sources_included=included,
        sources_missing=missing,
        partial_data=bool(missing),
        any_source_stale=any_stale,
    ).model_dump(mode="json", exclude_none=True)
