"""Production 8-tool TOOL_CATALOG and Pydantic schemas for WealthTech MCP Data-Prep."""

from __future__ import annotations

from typing import Any, Literal

from .common import OrionPeriod, OrionSection, ProvenanceModel, SourceSystem
from .composite import (
    ClientReviewPacketInput,
    ClientReviewPacketOutput,
    FapPlanningSnapshotInput,
    FapPlanningSnapshotOutput,
    run_get_fap_planning_snapshot,
    run_prepare_client_review_packet,
)
from .msgraph import (
    MeetingItem,
    UpcomingMeetingsInput,
    UpcomingMeetingsOutput,
    run_get_upcoming_client_meetings,
)
from .orion import PortfolioSummaryInput, PortfolioSummaryOutput, run_get_portfolio_summary
from .ria_extended import (
    EXTENDED_RIA_TOOLS,
    BeneficiaryEstateInput,
    BeneficiaryEstateOutput,
    FeeBillingInput,
    FeeBillingOutput,
    IpsComplianceInput,
    IpsComplianceOutput,
    RegBiAdvInput,
    RegBiAdvOutput,
    TaxLossHarvestInput,
    TaxLossHarvestOutput,
    run_get_beneficiary_estate_audit,
    run_get_fee_billing_reconciliation,
    run_get_ips_compliance_check,
    run_get_reg_bi_adv_compliance,
    run_get_tax_loss_harvest_audit,
)
from .salesforce import (
    CreateSalesforceTaskInput,
    CreateSalesforceTaskOutput,
    HouseholdBriefInput,
    HouseholdBriefOutput,
    HouseholdMatch,
    ResolveHouseholdInput,
    ResolveHouseholdOutput,
    run_create_salesforce_task,
    run_get_household_brief,
    run_resolve_household_by_name,
)
from .zocks import ZocksMeetingPrepInput, ZocksMeetingPrepOutput, run_get_zocks_meeting_prep

TOOL_CATALOG: dict[str, dict[str, Any]] = {
    "resolve_household_by_name": {
        "description": (
            "Read-only bounded household name lookup in Salesforce FSC "
            "(max 5 ID/name matches, zero PII)."
        ),
        "target_system": "salesforce",
        "input_schema": ResolveHouseholdInput.model_json_schema(),
        "handler": run_resolve_household_by_name,
    },
    "get_household_brief": {
        "description": "Read-only household meeting brief from Salesforce FSC (non-PHI).",
        "target_system": "salesforce",
        "input_schema": HouseholdBriefInput.model_json_schema(),
        "handler": run_get_household_brief,
    },
    "get_portfolio_summary": {
        "description": "Read-only authoritative pre-computed portfolio summary from Orion.",
        "target_system": "orion",
        "input_schema": PortfolioSummaryInput.model_json_schema(),
        "handler": run_get_portfolio_summary,
    },
    "get_upcoming_client_meetings": {
        "description": (
            "Read-only upcoming advisor calendar meetings from Microsoft Graph (non-PHI)."
        ),
        "target_system": "msgraph",
        "input_schema": UpcomingMeetingsInput.model_json_schema(),
        "handler": run_get_upcoming_client_meetings,
    },
    "get_zocks_meeting_prep": {
        "description": (
            "Read-only pre-scrubbed meeting topics and follow-ups from Zocks (no raw transcripts)."
        ),
        "target_system": "zocks",
        "input_schema": ZocksMeetingPrepInput.model_json_schema(),
        "handler": run_get_zocks_meeting_prep,
    },
    "prepare_client_review_packet": {
        "description": (
            "Read-only composite Client Review Packet combining Salesforce, Orion, "
            "and Zocks for one household."
        ),
        "target_system": "composite",
        "target_systems": ("salesforce", "orion", "zocks"),
        "input_schema": ClientReviewPacketInput.model_json_schema(),
        "handler": run_prepare_client_review_packet,
    },
    "get_fap_planning_snapshot": {
        "description": (
            "Read-only Financial Action Plan (FAP) snapshot combining Salesforce, "
            "Orion, and Zocks for one household."
        ),
        "target_system": "composite",
        "target_systems": ("salesforce", "orion", "zocks"),
        "input_schema": FapPlanningSnapshotInput.model_json_schema(),
        "handler": run_get_fap_planning_snapshot,
    },
    "create_salesforce_task": {
        "description": (
            "Create-only HITL Salesforce follow-up Task for one household "
            "(requires confirmed_by_advisor=true; blocks IPI, raw SSNs/secrets, "
            "and money-movement instructions)."
        ),
        "target_system": "salesforce",
        "access_mode": "write",
        "input_schema": CreateSalesforceTaskInput.model_json_schema(),
        "handler": run_create_salesforce_task,
    },
}

EXTENDED_RIA_TOOL_CATALOG: dict[str, dict[str, Any]] = {
    **TOOL_CATALOG,
    **EXTENDED_RIA_TOOLS,
}


def get_tool_catalog(
    domain_pack: Literal["core_8", "ria_extended"] = "core_8",
) -> dict[str, dict[str, Any]]:
    """Return either the strict 8-tool production catalog or the 13-tool extended RIA catalog."""
    if domain_pack == "ria_extended":
        return EXTENDED_RIA_TOOL_CATALOG
    return TOOL_CATALOG


__all__ = [
    "EXTENDED_RIA_TOOL_CATALOG",
    "TOOL_CATALOG",
    "BeneficiaryEstateInput",
    "BeneficiaryEstateOutput",
    "ClientReviewPacketInput",
    "ClientReviewPacketOutput",
    "CreateSalesforceTaskInput",
    "CreateSalesforceTaskOutput",
    "FapPlanningSnapshotInput",
    "FapPlanningSnapshotOutput",
    "FeeBillingInput",
    "FeeBillingOutput",
    "HouseholdBriefInput",
    "HouseholdBriefOutput",
    "HouseholdMatch",
    "IpsComplianceInput",
    "IpsComplianceOutput",
    "MeetingItem",
    "OrionPeriod",
    "OrionSection",
    "PortfolioSummaryInput",
    "PortfolioSummaryOutput",
    "ProvenanceModel",
    "RegBiAdvInput",
    "RegBiAdvOutput",
    "ResolveHouseholdInput",
    "ResolveHouseholdOutput",
    "SourceSystem",
    "TaxLossHarvestInput",
    "TaxLossHarvestOutput",
    "UpcomingMeetingsInput",
    "UpcomingMeetingsOutput",
    "ZocksMeetingPrepInput",
    "ZocksMeetingPrepOutput",
    "get_tool_catalog",
    "run_get_beneficiary_estate_audit",
    "run_get_fap_planning_snapshot",
    "run_get_fee_billing_reconciliation",
    "run_get_household_brief",
    "run_get_ips_compliance_check",
    "run_get_portfolio_summary",
    "run_get_reg_bi_adv_compliance",
    "run_get_tax_loss_harvest_audit",
    "run_get_upcoming_client_meetings",
    "run_get_zocks_meeting_prep",
    "run_prepare_client_review_packet",
    "run_resolve_household_by_name",
]
