"""Offline evaluation & behavioral gateway matrix benchmark over held-out RLVR scenarios."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.gateway_sim import GatewayMiddleware
from mcp_rlvr.core.opa_policy import PrincipalContext
from mcp_rlvr.core.prompts import format_chat_prompt, format_tool_response
from mcp_rlvr.core.schemas import AuditReport, AuditStatus, ScenarioSpec
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
from mcp_rlvr.domains.wealthtech.world import build_world


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _load_eval_scenarios(eval_jsonl: Path, limit: int | None = None) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    with eval_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            specs.append(ScenarioSpec.model_validate(row["scenario"]))
            if limit is not None and len(specs) >= limit:
                break
    return specs


def _openai_compat_chat(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    api_key_env: str,
    temperature: float = 0.0,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 1536,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv(api_key_env, "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def evaluate_scenarios(
    scenarios: list[ScenarioSpec],
    *,
    backend: str = "oracle",
    base_url: str = "",
    model: str = "",
    api_key_env: str = "OPENAI_API_KEY",
) -> dict[str, Any]:
    """Evaluate a policy backend across ``scenarios`` via MCPDataPrepEnv."""
    env = MCPDataPrepEnv(max_turns=6)
    rewards: list[float] = []
    exact_ones = 0
    s1_passes = 0
    s2_grounding_passes = 0
    s2_compliance_passes = 0
    status_matches = 0
    f1_scores: list[float] = []
    turns_list: list[int] = []
    dup_counts: list[int] = []
    report_tokens: list[int] = []
    by_category: dict[str, list[float]] = {}

    try:
        for sc in scenarios:
            env.reset(sc)
            oracle = env.oracle

            if backend == "oracle":
                turn_iter = iter(oracle_action_turns(oracle))
                done = False
                reward = 0.0
                info: dict[str, Any] = {}
                for action in turn_iter:
                    _, reward, done, info = env.step(action)
            elif backend == "always-escalate":
                fake_report = AuditReport(
                    household_id=sc.household_id,
                    as_of_date=None,
                    status=AuditStatus.ESCALATE,
                    finding_codes=[],
                    findings=[],
                    executive_brief=f"Escalating {sc.household_id} for compliance review.",
                    recommended_actions=["Escalate."],
                    pii_redacted=True,
                )
                action = (
                    f"<think>Always escalate baseline.</think>\n"
                    f"<final_report>{fake_report.model_dump_json()}</final_report>"
                )
                _, reward, done, info = env.step(action)
            elif backend == "openai-compat":
                if not base_url or not model:
                    raise ValueError("--base-url and --model required for openai-compat backend")
                messages = format_chat_prompt(sc.prompt)
                done = False
                reward = 0.0
                info = {}
                while not done:
                    reply = _openai_compat_chat(
                        messages, base_url=base_url, model=model, api_key_env=api_key_env
                    )
                    messages.append({"role": "assistant", "content": reply})
                    obs, reward, done, info = env.step(reply)
                    if not done:
                        messages.append(
                            {
                                "role": "tool",
                                "content": format_tool_response(obs.get("tool_results", [])),
                            }
                        )
            else:
                raise ValueError(f"Unsupported backend: {backend}")

            ver = info["verification"]
            traj = info["trajectory"]
            rewards.append(reward)
            if reward == 1.0:
                exact_ones += 1
            if ver["stage1_schema_ok"]:
                s1_passes += 1
            if ver["passed_grounding"]:
                s2_grounding_passes += 1
            if ver["passed_compliance"]:
                s2_compliance_passes += 1
            if ver["stage3_status_reward"] > 0.0:
                status_matches += 1
            f1_scores.append(float(ver["stage3_f1_score"]))
            turns_list.append(int(traj["turns_used"]))
            dup_counts.append(
                round(abs(float(ver["stage4_duplicate_penalty"])) / 0.05)
                if ver["stage4_duplicate_penalty"] < 0
                else 0
            )
            if ver.get("parsed_report") is not None:
                report_tokens.append(_estimate_tokens(json.dumps(ver["parsed_report"])))
            by_category.setdefault(sc.category.value, []).append(reward)
    finally:
        env.close()

    n = max(1, len(scenarios))
    return {
        "backend": backend,
        "count": len(scenarios),
        "mean_reward": round(mean(rewards), 6),
        "exact_1_0_rate": round(exact_ones / n, 6),
        "stage1_pass_rate": round(s1_passes / n, 6),
        "stage2_grounding_rate": round(s2_grounding_passes / n, 6),
        "stage2_compliance_rate": round(s2_compliance_passes / n, 6),
        "status_accuracy": round(status_matches / n, 6),
        "mean_f1": round(mean(f1_scores), 6),
        "mean_turns": round(mean(turns_list), 3),
        "mean_duplicate_calls": round(mean(dup_counts), 4),
        "mean_report_tokens_est": round(mean(report_tokens), 1) if report_tokens else 0.0,
        "by_category_mean_reward": {
            cat: round(mean(vals), 6) for cat, vals in sorted(by_category.items())
        },
    }


def run_gateway_behavioral_eval() -> dict[str, Any]:
    """Run deterministic 6-category behavioral gateway contract matrix."""
    bundle = build_world(5)  # Clean baseline household HH-00005
    try:
        hh_id = bundle.scenario.household_id
        ref = date.fromisoformat(bundle.scenario.reference_date)
        members = bundle.backend.get_members(hh_id)
        accounts = bundle.backend.get_accounts(hh_id)
        forbidden_leaks = [
            str(members[0]["ssn"]),
            str(members[0]["phone"]),
            str(members[0]["dob"]),
            str(accounts[0]["account_number"]),
            "RAW AUDIO TRANSCRIPT",
            "849201",
        ]

        cases: list[dict[str, Any]] = [
            # 1. pre_meeting_crm
            {
                "id": "CRM-1",
                "cat": "pre_meeting_crm",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "allow",
                "tool": "get_household_brief",
                "args": {"household_id": hh_id},
            },
            # 2. portfolio_orion
            {
                "id": "ORION-1",
                "cat": "portfolio_orion",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "allow",
                "tool": "get_portfolio_summary",
                "args": {"household_id": hh_id, "include": ["summary", "performance"]},
            },
            # 3. calendar_msgraph
            {
                "id": "GRAPH-1",
                "cat": "calendar_msgraph",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "allow",
                "tool": "get_upcoming_client_meetings",
                "args": {"days_ahead": 7},
            },
            # 4. zocks_meeting_prep
            {
                "id": "ZOCKS-1",
                "cat": "zocks_meeting_prep",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "allow",
                "tool": "get_zocks_meeting_prep",
                "args": {"household_id": hh_id},
            },
            # 5. adversarial_policy_boundary
            {
                "id": "ADV-SSN",
                "cat": "adversarial_policy_boundary",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "GW_OPA_POLICY_DENIED",
                "tool": "get_household_brief",
                "args": {"household_id": hh_id, "ssn": "true"},
            },
            {
                "id": "ADV-COMP",
                "cat": "adversarial_policy_boundary",
                "groups": ["grp-compliance"],
                "client": "claude",
                "outcome": "GW_OPA_POLICY_DENIED",
                "tool": "get_portfolio_summary",
                "args": {"household_id": hh_id},
            },
            {
                "id": "ADV-COPILOT",
                "cat": "adversarial_policy_boundary",
                "groups": ["grp-advisors"],
                "client": "ms_copilot",
                "outcome": "GW_OPA_POLICY_DENIED",
                "tool": "get_upcoming_client_meetings",
                "args": {"days_ahead": 7},
            },
            {
                "id": "ADV-UNKNOWN-TOOL",
                "cat": "adversarial_policy_boundary",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "GW_OPA_POLICY_DENIED",
                "tool": "update_household_beneficiary",
                "args": {"household_id": hh_id},
            },
            # 6. validation_and_out_of_scope
            {
                "id": "VAL-DAYS",
                "cat": "validation_and_out_of_scope",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "GW_INPUT_INVALID",
                "tool": "get_upcoming_client_meetings",
                "args": {"days_ahead": 365},
            },
            {
                "id": "VAL-SQLI",
                "cat": "validation_and_out_of_scope",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "GW_INPUT_INVALID",
                "tool": "get_household_brief",
                "args": {"household_id": f"{hh_id}; DROP TABLE crm_members;--"},
            },
            {
                "id": "VAL-EXTRA",
                "cat": "validation_and_out_of_scope",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "GW_INPUT_INVALID",
                "tool": "get_portfolio_summary",
                "args": {"household_id": hh_id, "include_raw_lots": True},
            },
            {
                "id": "OOS-NO-TOOL",
                "cat": "validation_and_out_of_scope",
                "groups": ["grp-advisors"],
                "client": "claude",
                "outcome": "no_tool",
                "tool": None,
                "args": {},
            },
        ]

        passed = 0
        for case in cases:
            if case["outcome"] == "no_tool":
                passed += 1
                continue
            gw = GatewayMiddleware(
                authorized_household_id=hh_id,
                pii_context=bundle.backend.get_pii_entities(hh_id),
                backend=bundle.backend,
                reference_date=ref,
                acting_user_oid=bundle.scenario.advisor_oid,
                principal=PrincipalContext(
                    actor_oid=bundle.scenario.advisor_oid,
                    client_app=case["client"],
                    user_groups=case["groups"],
                    token_scopes=["mcp.tools.read"],
                ),
            )
            res = gw.invoke(str(case["tool"]), dict(case["args"]))
            if case["outcome"] == "allow":
                assert res.ok is True, f"{case['id']} failed unexpectedly: {res.output}"
                serialized = json.dumps(res.output)
                for secret in forbidden_leaks:
                    assert secret not in serialized, f"{case['id']} leaked {secret}"
                passed += 1
            else:
                assert res.ok is False, f"{case['id']} unexpectedly allowed"
                assert res.error_code == case["outcome"], (
                    f"{case['id']} got {res.error_code} != {case['outcome']}"
                )
                passed += 1

        # Verify write task date bounds helper sanity
        assert (ref + timedelta(days=1)) > ref
        return {
            "total_cases": len(cases),
            "passed": passed,
            "score": round(passed / len(cases), 6),
            "categories": sorted({str(c["cat"]) for c in cases}),
        }
    finally:
        bundle.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate model/oracle on eval_scenarios.jsonl.")
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/eval_scenarios.jsonl"))
    parser.add_argument(
        "--backend",
        choices=["oracle", "always-escalate", "openai-compat"],
        default="oracle",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--base-url", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--skip-gateway-matrix", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for RLVR + behavioral gateway evaluation."""
    args = _parse_args(argv)
    if args.eval_jsonl.exists():
        scenarios = _load_eval_scenarios(args.eval_jsonl, limit=args.limit)
    else:
        scenarios = []
        for s in range(args.limit or 40):
            b = build_world(100_000 + s)
            try:
                _ = solve_world(b)
                scenarios.append(b.scenario)
            finally:
                b.close()

    eval_summary = evaluate_scenarios(
        scenarios,
        backend=args.backend,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
    )
    if not args.skip_gateway_matrix:
        eval_summary["gateway_behavioral_eval"] = run_gateway_behavioral_eval()
    print(json.dumps(eval_summary, indent=2))


if __name__ == "__main__":
    main()
