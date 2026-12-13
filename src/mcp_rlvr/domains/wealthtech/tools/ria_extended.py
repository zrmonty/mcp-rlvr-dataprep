"""Opt-in extended RIA specialist tools (WL/TLH wash-sale, IPS, beneficiary, fee billing, Reg BI).

All financial calculations use exact ``decimal.Decimal`` math with zero binary ``float``.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .common import DownstreamCredential, ProvenanceModel, get_reference_date, mask_account_number
from .connectors import (
    fetch_beneficiary_records,
    fetch_compliance_disclosures,
    fetch_fee_billing,
    fetch_ips_context,
    fetch_tax_loss_harvest_inputs,
)

_CENT = Decimal("0.01")
_HUNDRED = Decimal("100.00")
_BPS_DIVISOR = Decimal("10000")
_QUARTERS_PER_YEAR = Decimal("4")
_FEE_VARIANCE_TOLERANCE_USD = Decimal("25.00")
_WASH_SALE_WINDOW_DAYS = 30
_ANNUAL_REVIEW_DAYS = 365


def _q2(val: Any) -> Decimal:
    return Decimal(str(val)).quantize(_CENT, rounding=ROUND_HALF_UP)


class _HouseholdScopedInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    household_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class TaxLossHarvestInput(_HouseholdScopedInput):
    """Input for tax-loss harvesting and 30-day IRS Section 1091 wash-sale audit."""


class TaxLossHarvestOutput(ProvenanceModel):
    """Grounded tax-loss harvesting & 30-day cross-account wash-sale risk report."""

    household_id: str
    total_unrealized_loss_usd: Decimal
    harvestable_loss_lots: list[dict[str, Any]]
    wash_sale_conflicts: list[dict[str, Any]]
    wash_sale_risk_detected: bool


class IpsComplianceInput(_HouseholdScopedInput):
    """Input for Investment Policy Statement (IPS) concentration & restriction check."""


class IpsComplianceOutput(ProvenanceModel):
    """Authoritative IPS single-stock cap, sector cap, cash floor & restriction check."""

    household_id: str
    policy_id: str
    total_portfolio_usd: Decimal
    max_single_stock_ticker: str
    max_single_stock_pct: Decimal
    single_stock_cap_pct: Decimal
    max_sector_name: str
    max_sector_pct: Decimal
    sector_cap_pct: Decimal
    cash_balance_usd: Decimal
    cash_floor_usd: Decimal
    restricted_tickers_held: list[str]
    breaches: list[str]
    ips_breach_detected: bool


class BeneficiaryEstateInput(_HouseholdScopedInput):
    """Input for CRM beneficiary designation and estate documentation audit."""


class BeneficiaryEstateOutput(ProvenanceModel):
    """Bounded beneficiary & estate readiness audit across household accounts."""

    household_id: str
    accounts_audited: int
    records: list[dict[str, Any]]
    gaps: list[str]
    gap_detected: bool


class FeeBillingInput(_HouseholdScopedInput):
    """Input for quarterly Orion advisory fee billing reconciliation."""


class FeeBillingOutput(ProvenanceModel):
    """Exact Decimal quarterly advisory fee reconciliation output."""

    household_id: str
    invoice_id: str
    billing_quarter: str
    billable_aum_usd: Decimal
    contracted_annual_bps: Decimal
    expected_quarterly_fee_usd: Decimal
    billed_quarterly_fee_usd: Decimal
    fee_variance_usd: Decimal
    excluded_assets_billed_usd: Decimal
    discrepancy_detected: bool


class RegBiAdvInput(_HouseholdScopedInput):
    """Input for Form ADV Part 2A, Form CRS, and Reg BI rollover compliance audit."""


class RegBiAdvOutput(ProvenanceModel):
    """Grounded Form ADV Part 2A, Form CRS, and Reg BI compliance check output."""

    household_id: str
    disclosure_id: str
    adv_part2a_delivered_date: str
    adv_part2a_age_days: int
    form_crs_delivered_date: str
    form_crs_age_days: int
    rollover_recommended: bool
    reg_bi_rollover_documented: bool
    material_conflict_disclosed: bool
    compliance_gaps: list[str]
    reg_bi_adv_gap_detected: bool


async def run_get_tax_loss_harvest_audit(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Identify unrealized loss tax lots and 30-day cross-account wash-sale triggers."""
    del redact_pii
    parsed = TaxLossHarvestInput.model_validate(args)
    raw = await fetch_tax_loss_harvest_inputs(parsed.household_id, cred)
    ref_date = get_reference_date()
    accounts = raw["accounts"]
    lots = raw["lots"]
    txs = raw["transactions_60d"]

    acct_mask = {a["account_id"]: mask_account_number(str(a["account_number"])) for a in accounts}
    earliest_as_of = min((str(a["as_of_date"]) for a in accounts), default=ref_date.isoformat())

    recent_buys_by_ticker: dict[str, list[tuple[dict[str, Any], int]]] = {}
    for tx in txs:
        if str(tx.get("tx_type", "")).upper() not in {"BUY", "DIV_REINVEST"}:
            continue
        tx_date = date.fromisoformat(str(tx["tx_date"])[:10])
        days_diff = abs((ref_date - tx_date).days)
        if days_diff <= _WASH_SALE_WINDOW_DAYS:
            ticker = str(tx["ticker"]).upper()
            recent_buys_by_ticker.setdefault(ticker, []).append((tx, days_diff))

    loss_lots: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    seen_tx_keys: set[tuple[str, str]] = set()
    total_loss = Decimal("0.00")

    for lot in lots:
        raw_basis = lot.get("cost_basis")
        if raw_basis is None:
            continue
        basis = _q2(raw_basis)
        mv = _q2(lot["market_value"])
        if mv >= basis:
            continue
        loss_amt = _q2(basis - mv)
        total_loss = _q2(total_loss + loss_amt)
        ticker = str(lot["ticker"]).upper()
        matched_txs = recent_buys_by_ticker.get(ticker, [])
        tainted = bool(matched_txs)

        loss_lots.append(
            {
                "lot_id": str(lot["lot_id"]),
                "masked_account": acct_mask.get(str(lot["account_id"]), "****0000"),
                "ticker": ticker,
                "acquired_date": str(lot["acquired_date"]),
                "cost_basis": str(basis),
                "market_value": str(mv),
                "unrealized_loss_usd": str(loss_amt),
                "wash_sale_tainted": tainted,
            }
        )
        for tx, days_diff in matched_txs:
            tx_key = (str(tx["tx_id"]), ticker)
            if tx_key in seen_tx_keys:
                continue
            seen_tx_keys.add(tx_key)
            conflicts.append(
                {
                    "tx_id": str(tx["tx_id"]),
                    "ticker": ticker,
                    "tx_type": str(tx["tx_type"]),
                    "tx_date": str(tx["tx_date"]),
                    "days_from_reference": days_diff,
                    "disallowed_loss_usd": str(loss_amt),
                    "masked_account": acct_mask.get(str(tx["account_id"]), "****0000"),
                }
            )

    projected = {
        "source_system": "orion",
        "household_id": parsed.household_id,
        "as_of_date": earliest_as_of,
        "total_unrealized_loss_usd": total_loss,
        "harvestable_loss_lots": loss_lots[:10],
        "wash_sale_conflicts": conflicts[:10],
        "wash_sale_risk_detected": bool(conflicts),
    }
    return TaxLossHarvestOutput.model_validate(projected).model_dump(mode="json")


async def run_get_ips_compliance_check(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Verify exact Decimal single-stock caps, equity sector caps, cash floor, and restrictions."""
    del redact_pii
    parsed = IpsComplianceInput.model_validate(args)
    raw = await fetch_ips_context(parsed.household_id, cred)
    policy = raw["ips_policy"]
    accounts = raw["accounts"]
    lots = raw["lots"]

    earliest_as_of = min(
        (str(a["as_of_date"]) for a in accounts),
        default=get_reference_date().isoformat(),
    )
    total_cash = _q2(sum((Decimal(str(a["cash_balance"])) for a in accounts), Decimal("0.00")))
    total_lots = _q2(sum((Decimal(str(lot["market_value"])) for lot in lots), Decimal("0.00")))
    total_portfolio = _q2(total_cash + total_lots)

    ticker_totals: dict[str, Decimal] = {}
    sector_totals: dict[str, Decimal] = {}
    restricted_set = {str(t).upper() for t in policy.get("restricted_tickers", [])}
    restricted_held: set[str] = set()

    for lot in lots:
        ticker = str(lot["ticker"]).upper()
        asset_class = str(lot.get("asset_class", "")).upper()
        sector = str(lot.get("sector", "OTHER")).upper()
        mv = _q2(lot["market_value"])
        if ticker in restricted_set and mv > Decimal("0.00"):
            restricted_held.add(ticker)
        if asset_class == "EQUITY":
            ticker_totals[ticker] = ticker_totals.get(ticker, Decimal("0.00")) + mv
            sector_totals[sector] = sector_totals.get(sector, Decimal("0.00")) + mv

    denom = total_portfolio if total_portfolio > Decimal("0.00") else Decimal("1.00")
    max_stock_ticker = "NONE"
    max_stock_pct = Decimal("0.00")
    for ticker in sorted(ticker_totals):
        pct = _q2((ticker_totals[ticker] / denom) * _HUNDRED)
        if pct > max_stock_pct:
            max_stock_pct = pct
            max_stock_ticker = ticker

    max_sector_name = "NONE"
    max_sector_pct = Decimal("0.00")
    for sector in sorted(sector_totals):
        pct = _q2((sector_totals[sector] / denom) * _HUNDRED)
        if pct > max_sector_pct:
            max_sector_pct = pct
            max_sector_name = sector

    single_cap = _q2(policy["single_stock_cap_pct"])
    sector_cap = _q2(policy["sector_cap_pct"])
    cash_floor_usd = _q2(policy["cash_floor_usd"])
    cash_floor_pct = _q2(policy["cash_floor_pct"])
    cash_pct = _q2((total_cash / denom) * _HUNDRED)

    breaches: list[str] = []
    if max_stock_pct > single_cap:
        breaches.append(f"Single stock {max_stock_ticker} is {max_stock_pct}% (cap {single_cap}%).")
    if max_sector_pct > sector_cap:
        breaches.append(
            f"Equity sector {max_sector_name} is {max_sector_pct}% (cap {sector_cap}%)."
        )
    if total_cash < cash_floor_usd or cash_pct < cash_floor_pct:
        breaches.append(f"Cash reserve ${total_cash} is below IPS floor ${cash_floor_usd}.")
    if restricted_held:
        breaches.append(f"Restricted holdings present: {', '.join(sorted(restricted_held))}.")

    projected = {
        "source_system": "orion",
        "household_id": parsed.household_id,
        "as_of_date": earliest_as_of,
        "policy_id": str(policy["policy_id"]),
        "total_portfolio_usd": total_portfolio,
        "max_single_stock_ticker": max_stock_ticker,
        "max_single_stock_pct": max_stock_pct,
        "single_stock_cap_pct": single_cap,
        "max_sector_name": max_sector_name,
        "max_sector_pct": max_sector_pct,
        "sector_cap_pct": sector_cap,
        "cash_balance_usd": total_cash,
        "cash_floor_usd": cash_floor_usd,
        "restricted_tickers_held": sorted(restricted_held),
        "breaches": breaches,
        "ips_breach_detected": bool(breaches),
    }
    return IpsComplianceOutput.model_validate(projected).model_dump(mode="json")


async def run_get_beneficiary_estate_audit(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Audit household account beneficiary designations and estate documentation freshness."""
    del redact_pii
    parsed = BeneficiaryEstateInput.model_validate(args)
    raw = await fetch_beneficiary_records(parsed.household_id, cred)
    ref_date = get_reference_date()
    accounts = raw["accounts"]
    records = raw["records"]

    acct_mask = {a["account_id"]: mask_account_number(str(a["account_number"])) for a in accounts}
    gaps: list[str] = []
    projected_rows: list[dict[str, Any]] = []
    oldest_verified = ref_date.isoformat()

    for rec in records:
        masked_acct = acct_mask.get(str(rec["account_id"]), "****0000")
        primary_ben = str(rec.get("primary_beneficiary") or "").strip()
        contingent_ben = str(rec.get("contingent_beneficiary") or "").strip()
        primary_pct = _q2(rec["primary_pct"])
        contingent_pct = _q2(rec["contingent_pct"])
        verified_date_str = str(rec["last_verified_date"])
        if verified_date_str < oldest_verified:
            oldest_verified = verified_date_str
        age_days = max(0, (ref_date - date.fromisoformat(verified_date_str[:10])).days)
        doc_status = str(rec["estate_doc_status"]).upper()

        if not primary_ben or primary_pct != _HUNDRED:
            gaps.append(
                f"Account {masked_acct} primary beneficiary designation invalid ({primary_pct}%)."
            )
        if not contingent_ben or contingent_pct <= Decimal("0.00"):
            gaps.append(f"Account {masked_acct} missing contingent beneficiary designation.")
        if age_days > _ANNUAL_REVIEW_DAYS:
            gaps.append(
                f"Account {masked_acct} beneficiary review stale ({age_days} days since "
                f"{verified_date_str})."
            )
        if doc_status != "CURRENT":
            gaps.append(f"Account {masked_acct} estate document status is {doc_status}.")

        projected_rows.append(
            {
                "record_id": str(rec["record_id"]),
                "masked_account": masked_acct,
                "account_registration": str(rec["account_registration"]),
                "primary_beneficiary": primary_ben or None,
                "contingent_beneficiary": contingent_ben or None,
                "primary_pct": str(primary_pct),
                "contingent_pct": str(contingent_pct),
                "last_verified_date": verified_date_str,
                "estate_doc_status": doc_status,
            }
        )

    projected = {
        "source_system": "salesforce",
        "household_id": parsed.household_id,
        "as_of_date": ref_date.isoformat(),
        "accounts_audited": len(projected_rows),
        "records": projected_rows,
        "gaps": gaps,
        "gap_detected": bool(gaps),
    }
    return BeneficiaryEstateOutput.model_validate(projected).model_dump(mode="json")


async def run_get_fee_billing_reconciliation(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Recompute expected quarterly advisory fee from Decimal bps & detect overbilling."""
    del redact_pii
    parsed = FeeBillingInput.model_validate(args)
    raw = await fetch_fee_billing(parsed.household_id, cred)

    billable_aum = _q2(raw["billable_aum_usd"])
    annual_bps = _q2(raw["contracted_annual_bps"])
    expected_fee = _q2((billable_aum * annual_bps / _BPS_DIVISOR) / _QUARTERS_PER_YEAR)
    billed_fee = _q2(raw["billed_quarterly_fee_usd"])
    variance = _q2(billed_fee - expected_fee)
    excluded_billed = _q2(raw["excluded_assets_billed_usd"])
    discrepancy = abs(variance) > _FEE_VARIANCE_TOLERANCE_USD or excluded_billed > Decimal("0.00")

    projected = {
        "source_system": "orion",
        "household_id": parsed.household_id,
        "as_of_date": str(raw["as_of_date"]),
        "invoice_id": str(raw["invoice_id"]),
        "billing_quarter": str(raw["billing_quarter"]),
        "billable_aum_usd": billable_aum,
        "contracted_annual_bps": annual_bps,
        "expected_quarterly_fee_usd": expected_fee,
        "billed_quarterly_fee_usd": billed_fee,
        "fee_variance_usd": variance,
        "excluded_assets_billed_usd": excluded_billed,
        "discrepancy_detected": discrepancy,
    }
    return FeeBillingOutput.model_validate(projected).model_dump(mode="json")


async def run_get_reg_bi_adv_compliance(
    args: dict[str, Any],
    cred: DownstreamCredential,
    *,
    redact_pii: bool = True,
) -> dict[str, Any]:
    """Verify Form ADV Part 2A, Form CRS delivery cadence, and Reg BI rollover documentation."""
    del redact_pii
    parsed = RegBiAdvInput.model_validate(args)
    raw = await fetch_compliance_disclosures(parsed.household_id, cred)
    ref_date = get_reference_date()

    adv_date = str(raw["adv_part2a_delivered_date"])
    crs_date = str(raw["form_crs_delivered_date"])
    adv_age = max(0, (ref_date - date.fromisoformat(adv_date[:10])).days)
    crs_age = max(0, (ref_date - date.fromisoformat(crs_date[:10])).days)
    rollover_rec = bool(raw["rollover_recommended"])
    rollover_doc = bool(raw["reg_bi_rollover_documented"])
    conflict_disclosed = bool(raw["material_conflict_disclosed"])

    gaps: list[str] = []
    if adv_age > _ANNUAL_REVIEW_DAYS:
        gaps.append(f"Form ADV Part 2A delivery stale ({adv_age} days old; delivered {adv_date}).")
    if crs_age > _ANNUAL_REVIEW_DAYS:
        gaps.append(f"Form CRS delivery stale ({crs_age} days old; delivered {crs_date}).")
    if rollover_rec and not rollover_doc:
        gaps.append("Recommended IRA rollover lacks documented Reg BI best-interest rationale.")
    if not conflict_disclosed:
        gaps.append("Material fee or compensation conflict disclosure missing.")

    projected = {
        "source_system": "salesforce",
        "household_id": parsed.household_id,
        "as_of_date": str(raw["as_of_date"]),
        "disclosure_id": str(raw["disclosure_id"]),
        "adv_part2a_delivered_date": adv_date,
        "adv_part2a_age_days": adv_age,
        "form_crs_delivered_date": crs_date,
        "form_crs_age_days": crs_age,
        "rollover_recommended": rollover_rec,
        "reg_bi_rollover_documented": rollover_doc,
        "material_conflict_disclosed": conflict_disclosed,
        "compliance_gaps": gaps,
        "reg_bi_adv_gap_detected": bool(gaps),
    }
    return RegBiAdvOutput.model_validate(projected).model_dump(mode="json")


EXTENDED_RIA_TOOLS: dict[str, dict[str, Any]] = {
    "get_tax_loss_harvest_audit": {
        "description": (
            "Read-only Orion tax-loss harvesting and 30-day cross-account wash-sale check "
            "for one household."
        ),
        "target_system": "orion",
        "input_schema": TaxLossHarvestInput.model_json_schema(),
        "handler": run_get_tax_loss_harvest_audit,
    },
    "get_ips_compliance_check": {
        "description": (
            "Read-only Investment Policy Statement (IPS) concentration, sector cap, cash floor, "
            "and restricted-ticker check for one household."
        ),
        "target_system": "orion",
        "input_schema": IpsComplianceInput.model_json_schema(),
        "handler": run_get_ips_compliance_check,
    },
    "get_beneficiary_estate_audit": {
        "description": (
            "Read-only Salesforce CRM beneficiary designation and estate documentation check "
            "for one household."
        ),
        "target_system": "salesforce",
        "input_schema": BeneficiaryEstateInput.model_json_schema(),
        "handler": run_get_beneficiary_estate_audit,
    },
    "get_fee_billing_reconciliation": {
        "description": (
            "Read-only quarterly Orion advisory fee reconciliation comparing billed fees "
            "against contracted Decimal bps."
        ),
        "target_system": "orion",
        "input_schema": FeeBillingInput.model_json_schema(),
        "handler": run_get_fee_billing_reconciliation,
    },
    "get_reg_bi_adv_compliance": {
        "description": (
            "Read-only Form ADV Part 2A, Form CRS, and Reg BI rollover documentation audit "
            "for one household."
        ),
        "target_system": "salesforce",
        "input_schema": RegBiAdvInput.model_json_schema(),
        "handler": run_get_reg_bi_adv_compliance,
    },
}

__all__ = [
    "EXTENDED_RIA_TOOLS",
    "BeneficiaryEstateInput",
    "BeneficiaryEstateOutput",
    "FeeBillingInput",
    "FeeBillingOutput",
    "IpsComplianceInput",
    "IpsComplianceOutput",
    "RegBiAdvInput",
    "RegBiAdvOutput",
    "TaxLossHarvestInput",
    "TaxLossHarvestOutput",
    "run_get_beneficiary_estate_audit",
    "run_get_fee_billing_reconciliation",
    "run_get_ips_compliance_check",
    "run_get_reg_bi_adv_compliance",
    "run_get_tax_loss_harvest_audit",
]
