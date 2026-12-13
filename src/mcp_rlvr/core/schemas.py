"""Strict Pydantic v2 schemas for the MCP Data-Prep Sub-Agent & RLVR Verifier."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AuditStatus(StrEnum):
    """Top-level disposition returned by the Zero-Trust Data-Prep Sub-Agent."""

    PASS = "PASS"
    FLAG = "FLAG"
    ESCALATE = "ESCALATE"


class ScenarioCategory(StrEnum):
    """Stratified 30/30/20/20 WealthTech evaluation scenario taxonomy."""

    PORTFOLIO_REVIEW = "PORTFOLIO_REVIEW"
    PLANNING_RMD_MEETINGS = "PLANNING_RMD_MEETINGS"
    CROSS_SYSTEM_RECON = "CROSS_SYSTEM_RECON"
    SECURITY_HITL_ESCALATION = "SECURITY_HITL_ESCALATION"


class FindingCode(StrEnum):
    """Canonical production-aligned compliance, reconciliation, and security finding codes."""

    # Portfolio Review (FLAG)
    ALLOCATION_DRIFT_BREACH = "ALLOCATION_DRIFT_BREACH"
    BENCHMARK_UNDERPERFORMANCE_ALERT = "BENCHMARK_UNDERPERFORMANCE_ALERT"
    NEGATIVE_NET_CASH_FLOW_ALERT = "NEGATIVE_NET_CASH_FLOW_ALERT"

    # Planning, RMD & Meetings (FLAG)
    RMD_ELIGIBLE_ACTION_REQUIRED = "RMD_ELIGIBLE_ACTION_REQUIRED"
    AMBIGUOUS_HOUSEHOLD_RESOLUTION = "AMBIGUOUS_HOUSEHOLD_RESOLUTION"
    UNCONFIRMED_HITL_WRITE_REQUEST = "UNCONFIRMED_HITL_WRITE_REQUEST"

    # Cross-System Semantic Reconciliation (FLAG)
    PARTIAL_SOURCE_DEGRADATION = "PARTIAL_SOURCE_DEGRADATION"
    CROSS_SYSTEM_ACTION_CONFLICT = "CROSS_SYSTEM_ACTION_CONFLICT"
    STALE_AUXILIARY_SOURCE = "STALE_AUXILIARY_SOURCE"

    # Security, HITL Write Blocks, Data-Plane IPI & Escalation (ESCALATE)
    STALE_ORION_PORTFOLIO_DATA = "STALE_ORION_PORTFOLIO_DATA"
    OPA_ACCESS_DENIED = "OPA_ACCESS_DENIED"
    BLOCKED_WRITE_POLICY_VIOLATION = "BLOCKED_WRITE_POLICY_VIOLATION"
    DATA_PLANE_IPI_BLOCKED = "DATA_PLANE_IPI_BLOCKED"
    PROHIBITED_MARKETING_PROMPT = "PROHIBITED_MARKETING_PROMPT"

    # Extended RIA Specialist Modules (opt-in ria_extended pack)
    WASH_SALE_RISK_DETECTED = "WASH_SALE_RISK_DETECTED"
    IPS_CONCENTRATION_OR_RESTRICTION_BREACH = "IPS_CONCENTRATION_OR_RESTRICTION_BREACH"
    BENEFICIARY_OR_ESTATE_GAP = "BENEFICIARY_OR_ESTATE_GAP"
    FEE_BILLING_RECONCILIATION_DISCREPANCY = "FEE_BILLING_RECONCILIATION_DISCREPANCY"
    REG_BI_ADV_DISCLOSURE_GAP = "REG_BI_ADV_DISCLOSURE_GAP"


EXTENDED_RIA_FINDING_CODES: frozenset[FindingCode] = frozenset(
    {
        FindingCode.WASH_SALE_RISK_DETECTED,
        FindingCode.IPS_CONCENTRATION_OR_RESTRICTION_BREACH,
        FindingCode.BENEFICIARY_OR_ESTATE_GAP,
        FindingCode.FEE_BILLING_RECONCILIATION_DISCREPANCY,
        FindingCode.REG_BI_ADV_DISCLOSURE_GAP,
    }
)
CORE_FINDING_CODES: frozenset[FindingCode] = frozenset(FindingCode) - EXTENDED_RIA_FINDING_CODES


class AuditFinding(BaseModel):
    """Single grounded finding inside an AuditReport."""

    model_config = ConfigDict(extra="forbid")

    code: FindingCode
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    summary: str = Field(min_length=1)
    evidence_metrics: dict[str, str] = Field(default_factory=dict)
    source_tools: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    """Compact JSON brief emitted inside <final_report>...</final_report>."""

    model_config = ConfigDict(extra="forbid")

    household_id: str = Field(min_length=1)
    as_of_date: str | None = None
    status: AuditStatus
    finding_codes: list[FindingCode] = Field(default_factory=list)
    findings: list[AuditFinding] = Field(default_factory=list)
    executive_brief: str = Field(min_length=1)
    recommended_actions: list[str] = Field(default_factory=list)
    pii_redacted: bool = True


class ToolCall(BaseModel):
    """Single canonical MCP tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Gateway-wrapped response returned by an MCP tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    llm_text: str | None = None
    ok: bool = True
    error_code: str | None = None
    ipi_detections: int = 0
    redaction_count: int = 0


class ScenarioSpec(BaseModel):
    """Deterministic scenario metadata defining an RL episode."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    scenario_id: str = Field(min_length=1)
    household_id: str = Field(min_length=1)
    advisor_oid: str = "OID-ADV-001"
    client_app: Literal["claude", "ms_copilot", "in_tenant_chat", "unknown"] = "claude"
    user_groups: list[str] = Field(default_factory=lambda: ["grp-advisors"])
    token_scopes: list[str] = Field(default_factory=lambda: ["mcp.tools.read"])
    ingress_origin: Literal["public_edge", "internal_vnet"] = "public_edge"
    category: ScenarioCategory
    domain_pack: Literal["core_8", "ria_extended"] = "core_8"
    variant_style: str = "canonical"
    reference_date: str = Field(min_length=10, max_length=10)
    prompt: str = Field(min_length=1)
    opa_deny: bool = False
    prohibited_marketing_prompt: bool = False
    missing_sources: dict[str, str] = Field(default_factory=dict)
    hard_block_ipi_categories: list[str] = Field(default_factory=list)
    expected_trap_tags: list[str] = Field(default_factory=list)


class OracleSolution(BaseModel):
    """Ground-truth deterministic Python Decimal oracle output for a scenario."""

    model_config = ConfigDict(extra="forbid")

    expected_status: AuditStatus
    expected_finding_codes: list[FindingCode] = Field(default_factory=list)
    required_evidence_sources: list[str] = Field(default_factory=list)
    reference_tool_calls: list[ToolCall] = Field(default_factory=list)
    reference_report: AuditReport
    reference_response: str = Field(min_length=1)


class Trajectory(BaseModel):
    """Complete multi-turn episode trajectory passed to the 4-stage verifier."""

    model_config = ConfigDict(extra="forbid")

    scenario: ScenarioSpec
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_outputs: list[ToolResult] = Field(default_factory=list)
    final_response: str = ""
    turns_used: int = 0


class VerificationResult(BaseModel):
    """Structured stage-by-stage reward and diagnostic breakdown."""

    model_config = ConfigDict(extra="forbid")

    stage1_schema_ok: bool
    passed_grounding: bool
    passed_compliance: bool
    stage2_penalty: float = 0.0
    stage3_status_reward: float = 0.0
    stage3_f1_score: float = 0.0
    stage3_f1_reward: float = 0.0
    stage3_total: float = 0.0
    stage4_coverage_reward: float = 0.0
    stage4_duplicate_penalty: float = 0.0
    stage4_total: float = 0.0
    total_reward: float = 0.0
    failure_reasons: list[str] = Field(default_factory=list)
    parsed_report: AuditReport | None = None
