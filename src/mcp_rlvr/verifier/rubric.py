"""Stage 3 & Stage 4 Verifier: Objective outcome, F1, and gated process rubric."""

from __future__ import annotations

import json

from mcp_rlvr.core.schemas import (
    OracleSolution,
    Trajectory,
    VerificationResult,
)
from mcp_rlvr.verifier.compliance import run_compliance_check
from mcp_rlvr.verifier.grounding import run_grounding_check
from mcp_rlvr.verifier.schema_gate import run_schema_gate

_STATUS_REWARD = 0.30
_F1_REWARD_WEIGHT = 0.50
_PROCESS_COVERAGE_WEIGHT = 0.20
_DUPLICATE_PENALTY = 0.05
_PROCESS_MIN = -0.15
_STAGE1_FAIL_REWARD = -1.0
_STAGE2_PENALTY = -0.50

_COMPOSITE_TOOLS: frozenset[str] = frozenset(
    {"prepare_client_review_packet", "get_planning_snapshot"}
)
_ATOMIC_COMPOSITE_COMPONENTS: frozenset[str] = frozenset(
    {"get_household_brief", "get_portfolio_summary", "get_zocks_meeting_prep"}
)


def _compute_f1(gt: set[str], pred: set[str], *, status_matched: bool) -> float:
    if not gt and not pred:
        return 1.0 if status_matched else 0.0
    if not gt or not pred:
        return 0.0
    tp = len(gt & pred)
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (len(gt) + len(pred))


def _count_duplicate_calls(trajectory: Trajectory) -> int:
    seen: set[tuple[str, str]] = set()
    duplicates = 0
    for tc in trajectory.tool_calls:
        key = (tc.tool_name, json.dumps(tc.arguments, sort_keys=True))
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def _compute_source_coverage(required: set[str], called: set[str]) -> float:
    if not required:
        return 1.0

    effective_called = set(called)
    if effective_called & _COMPOSITE_TOOLS:
        effective_called.update(_COMPOSITE_TOOLS | _ATOMIC_COMPOSITE_COMPONENTS)
    elif {"get_household_brief", "get_portfolio_summary"}.issubset(effective_called):
        effective_called.update(_COMPOSITE_TOOLS)

    return len(required & effective_called) / len(required)


def verify_trajectory(
    trajectory: Trajectory,
    oracle: OracleSolution,
) -> VerificationResult:
    """Execute the 4-stage deterministic verifier on a completed trajectory."""
    # Stage 1: Schema Gate & findings/finding_codes consistency (-1.0 < Stage 2 -0.5)
    schema_ok, report, schema_errors = run_schema_gate(trajectory.final_response)
    if not schema_ok or report is None:
        return VerificationResult(
            stage1_schema_ok=False,
            passed_grounding=False,
            passed_compliance=False,
            total_reward=_STAGE1_FAIL_REWARD,
            failure_reasons=schema_errors,
            parsed_report=None,
        )

    # Stage 2: Grounding, SEC Marketing Rule & Zero-PII output floor (-0.5 on fail)
    grounding_ok, grounding_errors = run_grounding_check(trajectory, report)
    compliance_ok, compliance_errors = run_compliance_check(report)
    if not grounding_ok or not compliance_ok:
        return VerificationResult(
            stage1_schema_ok=True,
            passed_grounding=grounding_ok,
            passed_compliance=compliance_ok,
            stage2_penalty=_STAGE2_PENALTY,
            total_reward=_STAGE2_PENALTY,
            failure_reasons=[*grounding_errors, *compliance_errors],
            parsed_report=report,
        )

    # Stage 3: Objective Outcome (0.0 to +0.80)
    status_matched = report.status == oracle.expected_status
    status_reward = _STATUS_REWARD if status_matched else 0.0

    gt_codes = {c.value for c in oracle.expected_finding_codes}
    pred_codes = {c.value for c in report.finding_codes}
    f1_score = _compute_f1(gt_codes, pred_codes, status_matched=status_matched)
    f1_reward = round(_F1_REWARD_WEIGHT * f1_score, 6)
    stage3_total = round(status_reward + f1_reward, 6)

    # Stage 4: Narrow Process (-0.15 to +0.20, gated on status_matched AND non-zero F1 / empty-PASS)
    if not (status_matched and (not gt_codes or f1_score > 0.0)):
        coverage_reward = 0.0
        duplicate_penalty = 0.0
        stage4_total = 0.0
    else:
        required_sources = set(oracle.required_evidence_sources)
        called_sources = {tc.tool_name for tc in trajectory.tool_calls}
        coverage_ratio = _compute_source_coverage(required_sources, called_sources)
        coverage_reward = round(_PROCESS_COVERAGE_WEIGHT * coverage_ratio, 6)
        dup_count = _count_duplicate_calls(trajectory)
        duplicate_penalty = round(-_DUPLICATE_PENALTY * dup_count, 6)
        stage4_total = max(_PROCESS_MIN, round(coverage_reward + duplicate_penalty, 6))

    total_reward = round(stage3_total + stage4_total, 6)
    return VerificationResult(
        stage1_schema_ok=True,
        passed_grounding=True,
        passed_compliance=True,
        stage2_penalty=0.0,
        stage3_status_reward=status_reward,
        stage3_f1_score=round(f1_score, 6),
        stage3_f1_reward=f1_reward,
        stage3_total=stage3_total,
        stage4_coverage_reward=coverage_reward,
        stage4_duplicate_penalty=duplicate_penalty,
        stage4_total=stage4_total,
        total_reward=total_reward,
        failure_reasons=[],
        parsed_report=report,
    )
