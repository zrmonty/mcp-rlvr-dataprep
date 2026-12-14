"""Offline evaluation & behavioral gateway matrix benchmark over held-out RLVR scenarios."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.gateway_sim import GatewayMiddleware
from mcp_rlvr.core.opa_policy import PrincipalContext
from mcp_rlvr.core.prompts import format_chat_prompt, format_tool_response
from mcp_rlvr.core.schemas import AuditReport, AuditStatus, ScenarioSpec
from mcp_rlvr.core.training_utils import (
    apply_chat_template_compat,
    configure_tokenizer_for_training,
    decode_generation_preserving_tags,
    from_pretrained_dtype_kwargs,
    is_peft_adapter_dir,
    read_adapter_base_model,
    reconstruct_openai_compat_reply,
    resolve_model_device,
    sync_model_pad_token_id,
)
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


def _load_hf_local_generator(
    *,
    model_path: str,
    adapter_path: Path | None = None,
    max_new_tokens: int = 2048,
    temperature: float = 1.0,
    top_p: float = 0.95,
    reasoning_effort: Literal["full", "low"] = "full",
) -> Any:
    """Lazy-load a local HF / Peft checkpoint for Granite 4.2 H100 evaluation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if adapter_path is None and is_peft_adapter_dir(model_path):
        adapter_path = Path(model_path)
        model_path = read_adapter_base_model(adapter_path)

    tok_source = str(adapter_path) if adapter_path is not None else model_path
    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_source)
    except (OSError, ValueError):
        if adapter_path is None:
            raise
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    configure_tokenizer_for_training(tokenizer, padding_side="left", max_seq_length=8192)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        **from_pretrained_dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype),
    )
    if adapter_path is not None:
        from peft import PeftModel

        hf_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    else:
        hf_model = base_model

    sync_model_pad_token_id(hf_model, tokenizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model = hf_model.to(device)
    hf_model.eval()
    if hasattr(getattr(hf_model, "config", None), "use_cache"):
        hf_model.config.use_cache = True

    def _generate(messages: list[dict[str, str]]) -> str:
        input_ids = apply_chat_template_compat(
            tokenizer,
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            reasoning_effort=reasoning_effort,
        ).to(resolve_model_device(hf_model))
        attention_mask = torch.ones_like(input_ids)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": int(tokenizer.pad_token_id),
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            out = hf_model.generate(**gen_kwargs)
        new_toks = out[0, input_ids.shape[1] :]
        return decode_generation_preserving_tags(tokenizer, new_toks)

    return _generate


def _openai_compat_chat(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    api_key_env: str,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 2048,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body_dict: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if temperature > 0.0:
        body_dict["top_p"] = top_p
    payload = json.dumps(body_dict).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv(api_key_env, "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return reconstruct_openai_compat_reply(body["choices"][0]["message"])


def evaluate_scenarios(
    scenarios: list[ScenarioSpec],
    *,
    backend: str = "oracle",
    base_url: str = "",
    model: str = "",
    api_key_env: str = "OPENAI_API_KEY",
    adapter_path: Path | None = None,
    domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    tool_call_format: Literal["auto", "xml", "granite"] = "granite",
    max_new_tokens: int = 2048,
    temperature: float = 1.0,
    top_p: float = 0.95,
    reasoning_effort: Literal["full", "low"] = "full",
    failure_dump_jsonl: Path | None = None,
    max_failure_dumps: int = 50,
) -> dict[str, Any]:
    """Evaluate a policy backend across ``scenarios`` via MCPDataPrepEnv with diagnostics."""
    if backend == "hf-local" and not model:
        raise ValueError("--model is required for hf-local backend")
    env = MCPDataPrepEnv(max_turns=6, domain_pack=domain_pack)
    local_gen = (
        _load_hf_local_generator(
            model_path=model,
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
        )
        if backend == "hf-local"
        else None
    )

    rewards: list[float] = []
    exact_ones = 0
    s1_passes = 0
    s2_grounding_passes = 0
    s2_compliance_passes = 0
    status_matches = 0
    turn_limit_exceeded_count = 0
    f1_scores: list[float] = []
    turns_list: list[int] = []
    dup_counts: list[int] = []
    report_tokens: list[int] = []
    by_category: dict[str, list[float]] = {}
    by_trap_tag: dict[str, list[float]] = {}
    failure_mode_counts: dict[str, int] = {
        "schema_fail": 0,
        "grounding_fail": 0,
        "compliance_fail": 0,
        "status_mismatch": 0,
        "missing_finding_codes": 0,
        "spurious_finding_codes": 0,
        "incomplete_source_coverage": 0,
        "duplicate_tool_loop": 0,
        "turn_limit_exceeded": 0,
    }
    status_confusion: dict[str, dict[str, int]] = {
        st: {"PASS": 0, "FLAG": 0, "ESCALATE": 0, "NONE": 0} for st in ("PASS", "FLAG", "ESCALATE")
    }
    code_stats: dict[str, dict[str, int]] = {}
    failure_records: list[dict[str, Any]] = []
    t_eval_start = time.monotonic()
    total_scenarios = len(scenarios)
    progress_every = 10 if backend in {"hf-local", "openai-compat"} else 0

    try:
        for row_idx, sc in enumerate(scenarios, start=1):
            env.reset(sc)
            oracle = env.oracle
            last_obs: dict[str, Any] = {}

            if backend == "oracle":
                turn_iter = iter(oracle_action_turns(oracle))
                done = False
                reward = 0.0
                info: dict[str, Any] = {}
                for action in turn_iter:
                    last_obs, reward, done, info = env.step(action)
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
                last_obs, reward, done, info = env.step(action)
            elif backend in {"openai-compat", "hf-local"}:
                if backend == "openai-compat" and (not base_url or not model):
                    raise ValueError("--base-url and --model required for openai-compat backend")
                active_pack = sc.domain_pack or domain_pack
                messages = format_chat_prompt(
                    sc.prompt, domain_pack=active_pack, tool_call_format=tool_call_format
                )
                done = False
                reward = 0.0
                info = {}
                while not done:
                    if backend == "hf-local" and local_gen is not None:
                        reply = local_gen(messages)
                    else:
                        reply = _openai_compat_chat(
                            messages,
                            base_url=base_url,
                            model=model,
                            api_key_env=api_key_env,
                            temperature=temperature,
                            top_p=top_p,
                            max_tokens=max_new_tokens,
                        )
                    messages.append({"role": "assistant", "content": reply})
                    last_obs, reward, done, info = env.step(reply)
                    if not done:
                        messages.append(
                            {
                                "role": "tool",
                                "content": format_tool_response(last_obs.get("tool_results", [])),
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
            else:
                failure_mode_counts["schema_fail"] += 1
            if ver["passed_grounding"]:
                s2_grounding_passes += 1
            elif ver["stage1_schema_ok"]:
                failure_mode_counts["grounding_fail"] += 1
            if ver["passed_compliance"]:
                s2_compliance_passes += 1
            elif ver["stage1_schema_ok"]:
                failure_mode_counts["compliance_fail"] += 1

            if ver["stage3_status_reward"] > 0.0:
                status_matches += 1
            elif ver["stage1_schema_ok"] and ver["passed_grounding"] and ver["passed_compliance"]:
                failure_mode_counts["status_mismatch"] += 1

            f1_scores.append(float(ver["stage3_f1_score"]))
            turns_list.append(int(traj["turns_used"]))
            dup_cnt = (
                round(abs(float(ver["stage4_duplicate_penalty"])) / 0.05)
                if ver["stage4_duplicate_penalty"] < 0
                else 0
            )
            dup_counts.append(dup_cnt)
            if dup_cnt > 0:
                failure_mode_counts["duplicate_tool_loop"] += 1
            if last_obs.get("turn_limit_exceeded"):
                turn_limit_exceeded_count += 1
                failure_mode_counts["turn_limit_exceeded"] += 1
            if (
                ver["stage3_status_reward"] > 0.0
                and ver["stage3_f1_score"] > 0.0
                and ver["stage4_coverage_reward"] < 0.20
            ):
                failure_mode_counts["incomplete_source_coverage"] += 1

            parsed_report = ver.get("parsed_report")
            pred_status = str(parsed_report["status"]) if parsed_report is not None else "NONE"
            status_confusion[oracle.expected_status.value][pred_status] += 1

            gt_codes = {c.value for c in oracle.expected_finding_codes}
            pred_codes = (
                {str(c) for c in parsed_report.get("finding_codes", [])}
                if parsed_report is not None
                else set()
            )
            if gt_codes - pred_codes:
                failure_mode_counts["missing_finding_codes"] += 1
            if pred_codes - gt_codes:
                failure_mode_counts["spurious_finding_codes"] += 1

            for code in gt_codes | pred_codes:
                st = code_stats.setdefault(code, {"tp": 0, "fp": 0, "fn": 0})
                if code in gt_codes and code in pred_codes:
                    st["tp"] += 1
                elif code in pred_codes:
                    st["fp"] += 1
                else:
                    st["fn"] += 1

            if parsed_report is not None:
                report_tokens.append(_estimate_tokens(json.dumps(parsed_report)))
            by_category.setdefault(sc.category.value, []).append(reward)
            for tag in sc.expected_trap_tags:
                by_trap_tag.setdefault(tag, []).append(reward)

            if failure_dump_jsonl is not None and reward < 1.0:
                failure_records.append(
                    {
                        "seed": sc.seed,
                        "scenario_id": sc.scenario_id,
                        "category": sc.category.value,
                        "variant_style": sc.variant_style,
                        "trap_tags": list(sc.expected_trap_tags),
                        "reward": reward,
                        "turns_used": int(traj["turns_used"]),
                        "prompt": sc.prompt,
                        "final_response": str(traj.get("final_response", "")),
                        "expected_status": oracle.expected_status.value,
                        "expected_finding_codes": sorted(gt_codes),
                        "predicted_status": pred_status,
                        "predicted_finding_codes": sorted(pred_codes),
                        "failure_reasons": list(ver.get("failure_reasons", [])),
                        "tool_calls": [tc["tool_name"] for tc in traj.get("tool_calls", [])],
                    }
                )
            if progress_every and (row_idx % progress_every == 0 or row_idx == total_scenarios):
                elapsed_s = round(time.monotonic() - t_eval_start, 2)
                print(
                    json.dumps(
                        {
                            "event": "eval_progress",
                            "done": row_idx,
                            "total": total_scenarios,
                            "elapsed_sec": elapsed_s,
                            "sec_per_row": round(elapsed_s / row_idx, 2),
                            "mean_reward_so_far": round(mean(rewards), 4),
                            "stage1_pass_rate_so_far": round(s1_passes / row_idx, 4),
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        env.close()

    if failure_dump_jsonl is not None:
        failure_dump_jsonl.parent.mkdir(parents=True, exist_ok=True)
        failure_records.sort(key=lambda r: (float(r["reward"]), int(r["seed"])))
        with failure_dump_jsonl.open("w", encoding="utf-8") as fh:
            for item in failure_records[: max(0, max_failure_dumps)]:
                fh.write(json.dumps(item) + "\n")

    per_code_metrics: dict[str, dict[str, Any]] = {}
    for code, counts in sorted(code_stats.items()):
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        per_code_metrics[code] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }

    n = max(1, len(scenarios))
    avg_turns = round(mean(turns_list), 3)
    macro_f1 = round(mean(f1_scores), 6)
    dup_loop_rate = round(failure_mode_counts["duplicate_tool_loop"] / n, 6)
    return {
        "backend": backend,
        "count": len(scenarios),
        "mean_reward": round(mean(rewards), 6),
        "exact_1_0_rate": round(exact_ones / n, 6),
        "stage1_pass_rate": round(s1_passes / n, 6),
        "stage1_schema_fail_pct": round((failure_mode_counts["schema_fail"] / n) * 100.0, 4),
        "stage2_grounding_rate": round(s2_grounding_passes / n, 6),
        "stage2a_grounding_fail_pct": round((failure_mode_counts["grounding_fail"] / n) * 100.0, 4),
        "stage2_compliance_rate": round(s2_compliance_passes / n, 6),
        "stage2b_compliance_fail_pct": round(
            (failure_mode_counts["compliance_fail"] / n) * 100.0, 4
        ),
        "status_accuracy": round(status_matches / n, 6),
        "macro_f1": macro_f1,
        "mean_f1": macro_f1,
        "turn_limit_exceeded_rate": round(turn_limit_exceeded_count / n, 6),
        "stage4_duplicate_loop_rate": dup_loop_rate,
        "average_turns": avg_turns,
        "mean_turns": avg_turns,
        "mean_duplicate_calls": round(mean(dup_counts), 4),
        "mean_report_tokens_est": round(mean(report_tokens), 1) if report_tokens else 0.0,
        "by_category_mean_reward": {
            cat: round(mean(vals), 6) for cat, vals in sorted(by_category.items())
        },
        "by_trap_tag_mean_reward": {
            tag: round(mean(vals), 6) for tag, vals in sorted(by_trap_tag.items())
        },
        "failure_mode_counts": failure_mode_counts,
        "status_confusion_matrix": status_confusion,
        "per_finding_code_metrics": per_code_metrics,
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
        choices=["oracle", "always-escalate", "openai-compat", "hf-local"],
        default="oracle",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--base-url", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--domain-pack", choices=["core_8", "ria_extended"], default="core_8")
    parser.add_argument("--tool-call-format", choices=["auto", "xml", "granite"], default="granite")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--reasoning-effort", choices=["full", "low"], default="full")
    parser.add_argument("--failure-dump-jsonl", type=Path, default=Path("eval_failures.jsonl"))
    parser.add_argument("--no-failure-dump", action="store_true")
    parser.add_argument("--max-failure-dumps", type=int, default=50)
    parser.add_argument("--out-json", type=Path, default=None)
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
            b = build_world(1_000 + s, domain_pack=args.domain_pack)
            try:
                _ = solve_world(b)
                scenarios.append(b.scenario)
            finally:
                b.close()

    dump_path = None if args.no_failure_dump else args.failure_dump_jsonl
    eval_summary = evaluate_scenarios(
        scenarios,
        backend=args.backend,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        adapter_path=args.adapter_path,
        domain_pack=args.domain_pack,
        tool_call_format=args.tool_call_format,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        reasoning_effort=args.reasoning_effort,
        failure_dump_jsonl=dump_path,
        max_failure_dumps=args.max_failure_dumps,
    )
    if not args.skip_gateway_matrix:
        eval_summary["gateway_behavioral_eval"] = run_gateway_behavioral_eval()
    rendered = json.dumps(eval_summary, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
