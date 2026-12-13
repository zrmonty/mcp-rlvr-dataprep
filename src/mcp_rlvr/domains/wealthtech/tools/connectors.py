"""Async connector facade bridging production tool handlers to any DataBackend."""

from __future__ import annotations

from typing import Any

from .common import (
    ConnectorRLSError,
    DownstreamCredential,
    HouseholdMismatchError,
    PolicyDeniedError,
    get_reference_date,
)


def _check_cred_access(cred: DownstreamCredential, *, household_id: str | None = None) -> None:
    if cred.opa_deny:
        raise PolicyDeniedError("GW_OPA_POLICY_DENIED: OBO_ENTITLEMENT_MISMATCH")
    if (
        household_id is not None
        and cred.authorized_household_ids is not None
        and household_id not in cred.authorized_household_ids
    ):
        raise ConnectorRLSError("Requested record is outside caller OBO household entitlement.")
    if cred.unavailable_sources and cred.target_system in cred.unavailable_sources:
        status = cred.unavailable_sources[cred.target_system]
        if status == "not_found":
            raise KeyError(f"{cred.target_system} source returned not_found")
        raise RuntimeError(f"{cred.target_system} source unavailable")


async def resolve_households_by_name(
    household_name: str, cred: DownstreamCredential
) -> list[dict[str, Any]]:
    """Query bounded household matches from backend."""
    _check_cred_access(cred)
    return list(cred.backend.resolve_households_by_name(household_name))


async def fetch_household_brief(household_id: str, cred: DownstreamCredential) -> dict[str, Any]:
    """Fetch raw Salesforce FSC household brief record."""
    _check_cred_access(cred, household_id=household_id)
    raw = cred.backend.get_household_brief_raw(household_id)
    if raw is None:
        raise KeyError(f"Unknown household_id: {household_id}")
    return dict(raw)


async def fetch_portfolio_summary(household_id: str, cred: DownstreamCredential) -> dict[str, Any]:
    """Fetch authoritative pre-computed Orion portfolio summary."""
    _check_cred_access(cred, household_id=household_id)
    raw = cred.backend.get_portfolio_summary_raw(household_id)
    if raw is None:
        raise KeyError(f"No Orion portfolio summary for household_id: {household_id}")
    return dict(raw)


async def fetch_upcoming_meetings(
    days_ahead: int, cred: DownstreamCredential
) -> list[dict[str, Any]]:
    """Fetch upcoming Microsoft Graph meetings for the acting advisor OID."""
    _check_cred_access(cred)
    return list(
        cred.backend.get_upcoming_meetings(cred.acting_user_oid, days_ahead, get_reference_date())
    )


async def fetch_zocks_meeting_prep(household_id: str, cred: DownstreamCredential) -> dict[str, Any]:
    """Fetch latest Zocks meeting intelligence record."""
    _check_cred_access(cred, household_id=household_id)
    raw = cred.backend.get_zocks_meeting_prep_raw(household_id)
    if raw is None:
        raise KeyError(f"No Zocks meeting prep found for household_id: {household_id}")
    return dict(raw)


async def create_salesforce_task(
    payload: dict[str, Any], cred: DownstreamCredential
) -> dict[str, Any]:
    """Persist a HITL-confirmed follow-up task into Salesforce CRM."""
    _check_cred_access(cred, household_id=str(payload["household_id"]))
    try:
        return dict(
            cred.backend.create_salesforce_task(payload, cred.acting_user_oid, get_reference_date())
        )
    except ValueError as exc:
        if "HOUSEHOLD_MISMATCH" in str(exc):
            raise HouseholdMismatchError(str(exc)) from exc
        raise
    except PermissionError as exc:
        raise PolicyDeniedError(str(exc)) from exc


async def fetch_tax_loss_harvest_inputs(
    household_id: str, cred: DownstreamCredential
) -> dict[str, Any]:
    """Fetch Orion accounts, tax lots, and 60-day transactions for TLH / wash-sale audit."""
    _check_cred_access(cred, household_id=household_id)
    accounts = cred.backend.get_accounts(household_id)
    if not accounts:
        raise KeyError(f"No Orion accounts found for household_id: {household_id}")
    return {
        "accounts": accounts,
        "lots": cred.backend.get_tax_lots(household_id),
        "transactions_60d": cred.backend.get_transactions_60d(household_id),
    }


async def fetch_ips_context(household_id: str, cred: DownstreamCredential) -> dict[str, Any]:
    """Fetch IPS policy rules alongside Orion accounts and tax lots."""
    _check_cred_access(cred, household_id=household_id)
    policy = cred.backend.get_ips_policy(household_id)
    accounts = cred.backend.get_accounts(household_id)
    if policy is None or not accounts:
        raise KeyError(f"No IPS or Orion accounts found for household_id: {household_id}")
    return {
        "ips_policy": policy,
        "accounts": accounts,
        "lots": cred.backend.get_tax_lots(household_id),
    }


async def fetch_beneficiary_records(
    household_id: str, cred: DownstreamCredential
) -> dict[str, Any]:
    """Fetch CRM beneficiary designations and Orion accounts for one household."""
    _check_cred_access(cred, household_id=household_id)
    records = cred.backend.get_beneficiary_records(household_id)
    if not records:
        raise KeyError(f"No beneficiary records found for household_id: {household_id}")
    return {
        "accounts": cred.backend.get_accounts(household_id),
        "records": records,
    }


async def fetch_fee_billing(household_id: str, cred: DownstreamCredential) -> dict[str, Any]:
    """Fetch latest quarterly Orion advisory fee billing invoice."""
    _check_cred_access(cred, household_id=household_id)
    billing = cred.backend.get_fee_billing(household_id)
    if billing is None:
        raise KeyError(f"No fee billing invoice found for household_id: {household_id}")
    return dict(billing)


async def fetch_compliance_disclosures(
    household_id: str, cred: DownstreamCredential
) -> dict[str, Any]:
    """Fetch Form ADV Part 2A, Form CRS, and Reg BI disclosure status."""
    _check_cred_access(cred, household_id=household_id)
    disc = cred.backend.get_compliance_disclosures(household_id)
    if disc is None:
        raise KeyError(f"No compliance disclosures found for household_id: {household_id}")
    return dict(disc)
