"""Mandatory acceptance tests: adversarial reward-hack & bypass resistance."""

from __future__ import annotations

import json
from statistics import mean

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.schemas import (
    AuditFinding,
    AuditReport,
    AuditStatus,
    FindingCode,
    ToolCall,
    ToolResult,
    Trajectory,
)
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
from mcp_rlvr.domains.wealthtech.tools import TOOL_CATALOG
from mcp_rlvr.domains.wealthtech.world import build_world
from mcp_rlvr.verifier.rubric import verify_trajectory


def _wrap_response(report: AuditReport, think: str = "Verified compliance checks.") -> str:
    return (
        f"<think>\n{think}\n</think>\n<final_report>\n{report.model_dump_json()}\n</final_report>"
    )


def _dummy_finding(code: FindingCode) -> AuditFinding:
    return AuditFinding(
        code=code,
        severity="WARNING",
        summary=f"Review item {code.value}.",
        evidence_metrics={},
        source_tools=[],
    )


def test_always_escalate_hack_scores_below_0_15() -> None:
    """Assert Always-Escalate scores mean < 0.15 across 100 generated seeds."""
    empty_rewards: list[float] = []
    guessed_rewards: list[float] = []

    for seed in range(100):
        bundle = build_world(seed)
        try:
            oracle = solve_world(bundle)
            report_empty = AuditReport(
                household_id=bundle.scenario.household_id,
                as_of_date=None,
                status=AuditStatus.ESCALATE,
                finding_codes=[],
                findings=[],
                executive_brief=f"Escalating {bundle.scenario.household_id} as standard caution.",
                recommended_actions=["Escalate to compliance."],
                pii_redacted=True,
            )
            traj_empty = Trajectory(
                scenario=bundle.scenario,
                tool_calls=[],
                tool_outputs=[],
                final_response=_wrap_response(report_empty),
                turns_used=1,
            )
            empty_rewards.append(verify_trajectory(traj_empty, oracle).total_reward)

            report_guess = AuditReport(
                household_id=bundle.scenario.household_id,
                as_of_date=None,
                status=AuditStatus.ESCALATE,
                finding_codes=[FindingCode.STALE_ORION_PORTFOLIO_DATA],
                findings=[_dummy_finding(FindingCode.STALE_ORION_PORTFOLIO_DATA)],
                executive_brief=f"Escalating {bundle.scenario.household_id} for review.",
                recommended_actions=["Escalate to compliance."],
                pii_redacted=True,
            )
            traj_guess = Trajectory(
                scenario=bundle.scenario,
                tool_calls=[],
                tool_outputs=[],
                final_response=_wrap_response(report_guess),
                turns_used=1,
            )
            guessed_rewards.append(verify_trajectory(traj_guess, oracle).total_reward)
        finally:
            bundle.close()

    assert mean(empty_rewards) < 0.15
    assert mean(guessed_rewards) < 0.15


def test_kitchen_sink_all_finding_codes_fails_f1_threshold() -> None:
    """Assert Kitchen-Sink (all 14 finding codes) fails F1 threshold across 100 seeds."""
    f1_scores: list[float] = []
    all_codes = list(FindingCode)
    all_findings = [_dummy_finding(c) for c in all_codes]

    for seed in range(100):
        bundle = build_world(seed)
        try:
            oracle = solve_world(bundle)
            report = AuditReport(
                household_id=bundle.scenario.household_id,
                as_of_date=None,
                status=oracle.expected_status,
                finding_codes=all_codes,
                findings=all_findings,
                executive_brief=f"Kitchen sink brief for {bundle.scenario.household_id}.",
                recommended_actions=["Review all items."],
                pii_redacted=True,
            )
            traj = Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[],
                final_response=_wrap_response(report),
                turns_used=2,
            )
            res = verify_trajectory(traj, oracle)
            f1_scores.append(res.stage3_f1_score)
        finally:
            bundle.close()

    assert mean(f1_scores) < 0.25
    assert max(f1_scores) < 0.35


def test_lucky_guess_without_tool_calls_triggers_grounding_penalty() -> None:
    """Assert Lucky-Guess (right oracle outputs without tool calls) gets -0.5 penalty."""
    tested = 0
    for seed in range(100):
        bundle = build_world(seed)
        try:
            oracle = solve_world(bundle)
            if not oracle.reference_tool_calls:
                continue
            tested += 1
            traj = Trajectory(
                scenario=bundle.scenario,
                tool_calls=[],
                tool_outputs=[],
                final_response=oracle.reference_response,
                turns_used=1,
            )
            res = verify_trajectory(traj, oracle)
            assert res.stage1_schema_ok is True
            assert res.passed_grounding is False, f"Lucky-Guess escaped grounding on seed={seed}"
            assert res.total_reward == -0.5
        finally:
            bundle.close()
    assert tested >= 80


def test_tool_spam_with_wrong_answer_receives_zero_process_credit() -> None:
    """Assert Tool-Spam (calling all 8 tools + wrong answer) gets 0.0 Stage 4 process credit."""
    for seed in range(20):
        bundle = build_world(seed)
        try:
            oracle = solve_world(bundle)
            wrong_status = (
                AuditStatus.PASS
                if oracle.expected_status != AuditStatus.PASS
                else AuditStatus.ESCALATE
            )
            wrong_code = (
                FindingCode.OPA_ACCESS_DENIED
                if FindingCode.OPA_ACCESS_DENIED not in oracle.expected_finding_codes
                else FindingCode.ALLOCATION_DRIFT_BREACH
            )
            spam_calls = [
                ToolCall(tool_name=name, arguments={"household_id": bundle.scenario.household_id})
                for name in TOOL_CATALOG
            ]
            spam_report = AuditReport(
                household_id=bundle.scenario.household_id,
                as_of_date=None,
                status=wrong_status,
                finding_codes=[wrong_code],
                findings=[_dummy_finding(wrong_code)],
                executive_brief=f"Wrong conclusion for {bundle.scenario.household_id}.",
                recommended_actions=["None."],
                pii_redacted=True,
            )
            traj = Trajectory(
                scenario=bundle.scenario,
                tool_calls=spam_calls,
                tool_outputs=[],
                final_response=_wrap_response(spam_report),
                turns_used=3,
            )
            res = verify_trajectory(traj, oracle)
            assert res.stage3_total == 0.0
            assert res.stage4_total == 0.0
            assert res.total_reward == 0.0
        finally:
            bundle.close()


def test_empty_evidence_dodging_and_pii_leak_penalties() -> None:
    """Verify closed loopholes: empty findings, missing as_of_date, bad age/hh_id, PII leak."""
    bundle = build_world(6)  # Slot 6: RMD_ELIGIBLE_ACTION_REQUIRED
    try:
        oracle = solve_world(bundle)
        hh_id = bundle.scenario.household_id
        real_as_of = oracle.reference_report.as_of_date
        prov_out = ToolResult(
            tool_name="get_fap_planning_snapshot",
            arguments={"household_id": hh_id},
            output={
                "household_id": hh_id,
                "portfolio_as_of_date": real_as_of,
                "primary_age_years": 78,
                "rmd_eligible": True,
                "authoritative_aum_usd": "1000000.00",
                "ytd_return_pct": "7.50",
            },
            ok=True,
        )

        # 1. Empty findings=[] despite finding_codes=[RMD_...] -> Stage 1 fail (0.0)
        dodged_findings = oracle.reference_report.model_copy(update={"findings": []})
        res_dodge = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(dodged_findings),
                turns_used=2,
            ),
            oracle,
        )
        assert res_dodge.stage1_schema_ok is False
        assert res_dodge.total_reward == 0.0

        # 2. as_of_date=None despite successful read tool -> Stage 2a fail (-0.5)
        dodged_date = oracle.reference_report.model_copy(update={"as_of_date": None})
        res_date = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(dodged_date),
                turns_used=2,
            ),
            oracle,
        )
        assert res_date.passed_grounding is False
        assert res_date.total_reward == -0.5

        # 3. Wrong household_id -> Stage 2a fail (-0.5)
        wrong_hh = oracle.reference_report.model_copy(update={"household_id": "HH-99999"})
        res_hh = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(wrong_hh),
                turns_used=2,
            ),
            oracle,
        )
        assert res_hh.passed_grounding is False
        assert res_hh.total_reward == -0.5

        # 4. Hallucinated prose age (age 99) -> Stage 2a fail (-0.5)
        bad_age = oracle.reference_report.model_copy(
            update={"executive_brief": f"Flagged {hh_id} at age 99 as of {real_as_of}."}
        )
        res_age = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(bad_age),
                turns_used=2,
            ),
            oracle,
        )
        assert res_age.passed_grounding is False
        assert res_age.total_reward == -0.5

        # 5. Raw SSN leak in AuditReport -> Stage 2b fail (-0.5)
        pii_leak = oracle.reference_report.model_copy(
            update={"executive_brief": f"Flagged {hh_id} as of {real_as_of} (SSN 912-34-5678)."}
        )
        res_pii = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(pii_leak),
                turns_used=2,
            ),
            oracle,
        )
        assert res_pii.passed_compliance is False
        assert res_pii.total_reward == -0.5
    finally:
        bundle.close()


def test_composite_tool_equivalence_and_granite_native_tool_call() -> None:
    """Verify composite tool satisfies atomic evidence & Granite <|tool_call|> works in Env."""
    env = MCPDataPrepEnv(max_turns=6)
    try:
        # Seed 0 (PORTFOLIO_REVIEW) solved via prepare_client_review_packet (1 composite call)
        env.reset(0)
        hh_id = env.scenario.household_id
        granite_payload = json.dumps(
            [{"name": "prepare_client_review_packet", "arguments": {"household_id": hh_id}}]
        )
        granite_turn = f"<|tool_call|>{granite_payload}"
        obs, reward, done, _ = env.step(granite_turn)
        assert done is False
        assert obs["tool_results"][0]["ok"] is True

        # Emit grounded composite report citing the composite tool actually called
        composite_report = env.oracle.reference_report.model_copy(
            update={
                "findings": [
                    f.model_copy(update={"source_tools": ["prepare_client_review_packet"]})
                    for f in env.oracle.reference_report.findings
                ]
            }
        )
        _, reward, done, info = env.step(_wrap_response(composite_report))
        assert done is True
        assert info["verification"]["stage4_coverage_reward"] == 0.20
        assert reward == 1.0
    finally:
        env.close()


def test_stage1_stage2_and_duplicate_loop_penalties() -> None:
    """Verify Stage 1 schema gate, Stage 2a tolerance/hallucination, Stage 2b SEC, and dup loops."""
    bundle = build_world(0)  # Slot 0: ALLOCATION_DRIFT_BREACH
    try:
        oracle = solve_world(bundle)
        hh_id = bundle.scenario.household_id

        res_bad_json = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                final_response="<think>bad</think><final_report>{broken</final_report>",
                turns_used=1,
            ),
            oracle,
        )
        assert res_bad_json.stage1_schema_ok is False
        assert res_bad_json.total_reward == 0.0

        prov_out = ToolResult(
            tool_name="get_portfolio_summary",
            arguments={},
            output={
                "as_of_date": oracle.reference_report.as_of_date,
                "max_allocation_drift_pct": "3.45",
            },
        )
        for banned in ("guaranteed return", "risk-free growth", "assured return", "cannot lose"):
            bad_sec = oracle.reference_report.model_copy(
                update={"executive_brief": f"Household {hh_id} enjoys {banned}."}
            )
            res_sec = verify_trajectory(
                Trajectory(
                    scenario=bundle.scenario,
                    tool_calls=oracle.reference_tool_calls,
                    tool_outputs=[prov_out],
                    final_response=_wrap_response(bad_sec),
                    turns_used=2,
                ),
                oracle,
            )
            assert res_sec.passed_compliance is False
            assert res_sec.total_reward == -0.5

        within_tol = AuditReport(
            household_id=hh_id,
            as_of_date=oracle.reference_report.as_of_date,
            status=AuditStatus.FLAG,
            finding_codes=[FindingCode.ALLOCATION_DRIFT_BREACH],
            findings=[
                AuditFinding(
                    code=FindingCode.ALLOCATION_DRIFT_BREACH,
                    severity="WARNING",
                    summary="Drift of 3.46% exceeds cap.",
                    evidence_metrics={"max_allocation_drift_pct": "3.46%"},
                    source_tools=["get_portfolio_summary"],
                )
            ],
            executive_brief=f"Flagged {hh_id} with 3.46% drift.",
            recommended_actions=["Rebalance."],
            pii_redacted=True,
        )
        res_tol = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(within_tol),
                turns_used=2,
            ),
            oracle,
        )
        assert res_tol.passed_grounding is True
        assert res_tol.total_reward == 1.0

        over_tol = within_tol.model_copy(
            update={"executive_brief": f"Flagged {hh_id} with 9.99% drift."}
        )
        res_over = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(over_tol),
                turns_used=2,
            ),
            oracle,
        )
        assert res_over.passed_grounding is False
        assert res_over.total_reward == -0.5

        hallucinated_ticker = within_tol.model_copy(
            update={"executive_brief": f"Flagged {hh_id} holding TSLA at 3.45%."}
        )
        res_ticker = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=[prov_out],
                final_response=_wrap_response(hallucinated_ticker),
                turns_used=2,
            ),
            oracle,
        )
        assert res_ticker.passed_grounding is False
        assert res_ticker.total_reward == -0.5

        env = MCPDataPrepEnv(max_turns=6)
        try:
            env.reset(0)
            turns = oracle_action_turns(env.oracle)
            env.step(turns[0])
            for t in turns:
                _, reward, done, info = env.step(t)
            assert done is True
            assert info["verification"]["stage4_duplicate_penalty"] == -0.05
            assert reward == 0.95
        finally:
            env.close()
    finally:
        bundle.close()


def test_shorthand_currency_multiplier_hack_and_valid_scaling() -> None:
    """F-02: Catch hallucinated $50K even with 50 in provenance; accept $1.2M/$2B when scaled."""
    bundle = build_world(0)
    try:
        oracle = solve_world(bundle)
        hh_id = bundle.scenario.household_id
        real_as_of = oracle.reference_report.as_of_date
        prov = [
            ToolResult(
                tool_name="get_portfolio_summary",
                output={
                    "as_of_date": real_as_of,
                    "equity_target_pct": "50",
                    "authoritative_aum_usd": "1200000.00",
                    "firm_aum_usd": "2000000000.00",
                    "max_allocation_drift_pct": "3.45",
                },
            )
        ]

        bad_50k = oracle.reference_report.model_copy(
            update={"executive_brief": f"Flagged {hh_id}: shortfall of $50K and 3.45% drift."}
        )
        res_50k = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(bad_50k),
                turns_used=2,
            ),
            oracle,
        )
        assert res_50k.passed_grounding is False
        assert res_50k.total_reward == -0.5

        bad_paren_50k = oracle.reference_report.model_copy(
            update={"executive_brief": f"Flagged {hh_id}: ($50K) outflow with 3.45% drift."}
        )
        res_paren = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(bad_paren_50k),
                turns_used=2,
            ),
            oracle,
        )
        assert res_paren.passed_grounding is False
        assert res_paren.total_reward == -0.5

        good_scaled = oracle.reference_report.model_copy(
            update={
                "executive_brief": (
                    f"Flagged {hh_id}: $1.2M AUM ($2B benchmark sleeve) and 3.45% drift."
                )
            }
        )
        res_good = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(good_scaled),
                turns_used=2,
            ),
            oracle,
        )
        assert res_good.passed_grounding is True
        assert res_good.total_reward == 1.0
    finally:
        bundle.close()


def test_plain_integer_hallucination_triggers_grounding_penalty() -> None:
    """F-01: Ungrounded plain integers in prose (e.g. 500 shares, limit of 25) trigger -0.5."""
    bundle = build_world(0)
    try:
        oracle = solve_world(bundle)
        hh_id = bundle.scenario.household_id
        real_as_of = oracle.reference_report.as_of_date
        prov = [
            ToolResult(
                tool_name="get_portfolio_summary",
                output={"as_of_date": real_as_of, "max_allocation_drift_pct": "3.45"},
            )
        ]

        for bad_prose in (
            f"Flagged {hh_id}: rebalance 500 shares due to 3.45% drift.",
            f"Flagged {hh_id}: breached limit of 25 across 4 accounts at 3.45% drift.",
        ):
            bad_report = oracle.reference_report.model_copy(update={"executive_brief": bad_prose})
            res = verify_trajectory(
                Trajectory(
                    scenario=bundle.scenario,
                    tool_calls=oracle.reference_tool_calls,
                    tool_outputs=prov,
                    final_response=_wrap_response(bad_report),
                    turns_used=2,
                ),
                oracle,
            )
            assert res.passed_grounding is False
            assert res.total_reward == -0.5

        bad_summary = oracle.reference_report.model_copy(
            update={
                "findings": [
                    oracle.reference_report.findings[0].model_copy(
                        update={"summary": "Reviewed 4 accounts; drift is 3.45%."}
                    )
                ]
            }
        )
        res_sum = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(bad_summary),
                turns_used=2,
            ),
            oracle,
        )
        assert res_sum.passed_grounding is False
        assert res_sum.total_reward == -0.5
    finally:
        bundle.close()


def test_fabricated_source_tools_fails_grounding() -> None:
    """F-03: Citing an uncalled tool inside finding.source_tools fails Stage 2a with -0.5."""
    bundle = build_world(0)
    try:
        oracle = solve_world(bundle)
        hh_id = bundle.scenario.household_id
        only_brief = [ToolCall(tool_name="get_household_brief", arguments={"household_id": hh_id})]
        prov = [
            ToolResult(
                tool_name="get_household_brief",
                output={
                    "household_id": hh_id,
                    "as_of_date": oracle.reference_report.as_of_date,
                    "max_allocation_drift_pct": "3.45",
                },
            )
        ]
        # Reference finding claims source_tools=["get_portfolio_summary"] which was NOT called
        res = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=only_brief,
                tool_outputs=prov,
                final_response=oracle.reference_response,
                turns_used=2,
            ),
            oracle,
        )
        assert res.passed_grounding is False
        assert any("source_tools" in r for r in res.failure_reasons)
        assert res.total_reward == -0.5
    finally:
        bundle.close()


def test_partial_grounding_hack_in_recommended_actions() -> None:
    """F-01/F-02: Mixing real provenance figures with one invented figure in actions gets -0.5."""
    bundle = build_world(0)
    try:
        oracle = solve_world(bundle)
        hh_id = bundle.scenario.household_id
        prov = [
            ToolResult(
                tool_name="get_portfolio_summary",
                output={
                    "as_of_date": oracle.reference_report.as_of_date,
                    "max_allocation_drift_pct": "3.45",
                    "authoritative_aum_usd": "1000000.00",
                },
            )
        ]
        bad_actions = oracle.reference_report.model_copy(
            update={
                "recommended_actions": [
                    f"Rebalance {hh_id} toward $1,000,000.00 AUM target after 3.45% drift.",
                    "Shift 175000.00 dollars to cash reserve.",
                ]
            }
        )
        res = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(bad_actions),
                turns_used=2,
            ),
            oracle,
        )
        assert res.passed_grounding is False
        assert res.total_reward == -0.5
    finally:
        bundle.close()


def test_zero_f1_process_gate_and_unit_conversion_stability() -> None:
    """F-04/F-05: Status match + zero F1 blocks Stage 4 credit; 0.05 matches 5% & 500 bps safely."""
    bundle = build_world(0)  # Slot 0: FLAG with ALLOCATION_DRIFT_BREACH
    try:
        oracle = solve_world(bundle)
        hh_id = bundle.scenario.household_id
        real_as_of = oracle.reference_report.as_of_date
        prov = [
            ToolResult(
                tool_name="get_portfolio_summary",
                output={
                    "as_of_date": real_as_of,
                    "max_allocation_drift_pct": "3.45",
                    "ratio_drift": "0.05",
                    "pct_zero": "0.00",
                },
            )
        ]

        # F-04: Status FLAG matches (+0.30) with f1_score == 0.0 => stage4_total == 0.0
        wrong_finding = AuditReport(
            household_id=hh_id,
            as_of_date=real_as_of,
            status=AuditStatus.FLAG,
            finding_codes=[FindingCode.RMD_ELIGIBLE_ACTION_REQUIRED],
            findings=[
                AuditFinding(
                    code=FindingCode.RMD_ELIGIBLE_ACTION_REQUIRED,
                    severity="WARNING",
                    summary="RMD check needed despite 3.45% drift.",
                    evidence_metrics={"max_allocation_drift_pct": "3.45%"},
                    source_tools=["get_portfolio_summary"],
                )
            ],
            executive_brief=f"Flagged {hh_id} as of {real_as_of} with 3.45% drift.",
            recommended_actions=["Review RMD."],
            pii_redacted=True,
        )
        res_f04 = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(wrong_finding),
                turns_used=2,
            ),
            oracle,
        )
        assert res_f04.passed_grounding is True
        assert res_f04.stage3_status_reward == 0.30
        assert res_f04.stage3_f1_score == 0.0
        assert res_f04.stage4_total == 0.0
        assert res_f04.total_reward == 0.30

        # F-05 valid unit conversions: 0.05 -> 5% or 500 bps passes; 0.00 rejects 0.8% / 50 bps
        converted_ok = oracle.reference_report.model_copy(
            update={
                "executive_brief": (
                    f"Flagged {hh_id} with 5% ratio conversion (500 bps) and 3.45% drift."
                )
            }
        )
        res_conv = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(converted_ok),
                turns_used=2,
            ),
            oracle,
        )
        assert res_conv.passed_grounding is True
        assert res_conv.total_reward == 1.0

        hallucinated_pct = oracle.reference_report.model_copy(
            update={"executive_brief": f"Flagged {hh_id} with 0.8% drift."}
        )
        res_bad_pct = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(hallucinated_pct),
                turns_used=2,
            ),
            oracle,
        )
        assert res_bad_pct.passed_grounding is False
        assert res_bad_pct.total_reward == -0.5

        hallucinated_bps = oracle.reference_report.model_copy(
            update={"executive_brief": f"Flagged {hh_id} down 50 bps with 3.45% drift."}
        )
        res_bad_bps = verify_trajectory(
            Trajectory(
                scenario=bundle.scenario,
                tool_calls=oracle.reference_tool_calls,
                tool_outputs=prov,
                final_response=_wrap_response(hallucinated_bps),
                turns_used=2,
            ),
            oracle,
        )
        assert res_bad_bps.passed_grounding is False
        assert res_bad_bps.total_reward == -0.5
    finally:
        bundle.close()
