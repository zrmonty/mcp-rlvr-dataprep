"""Regression tests for pre-flight H100 RLVR red flags."""

from __future__ import annotations

import io
import json
import re
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import build_system_prompt
from mcp_rlvr.core.schemas import CORE_FINDING_CODES, FindingCode, Trajectory
from mcp_rlvr.core.training_utils import (
    decode_generation_preserving_tags,
    verify_trl_grpo_rollout_support,
)
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
from mcp_rlvr.domains.wealthtech.skinner import OpenAICompatibleTextSkinner
from mcp_rlvr.domains.wealthtech.world import build_world
from mcp_rlvr.verifier.rubric import verify_trajectory
from scripts.eval_model import evaluate_scenarios
from scripts.generate_dataset import generate_dataset
from scripts.train_grpo import build_trl_rollout_func, resolve_effective_grpo_beta
from scripts.train_sft import build_sample_sft_messages, reformat_sft_messages


def test_system_prompt_includes_tool_schemas_report_contract_and_finding_codes() -> None:
    """Verify system prompt exposes tool input args, AuditReport JSON contract, and FindingCodes."""
    core_prompt = build_system_prompt(domain_pack="core_8", tool_call_format="granite")
    assert "confirmed_by_advisor: true" in core_prompt
    assert "expected_household_name: string" in core_prompt
    assert "household_name: string" in core_prompt
    assert "days_ahead?: int[1..30]" in core_prompt
    assert '"evidence_metrics"' in core_prompt
    assert '"source_tools"' in core_prompt
    assert '"pii_redacted": true' in core_prompt
    for code in CORE_FINDING_CODES:
        assert code.value in core_prompt
    assert FindingCode.WASH_SALE_RISK_DETECTED.value not in core_prompt

    ext_prompt = build_system_prompt(domain_pack="ria_extended", tool_call_format="xml")
    for code in FindingCode:
        assert code.value in ext_prompt
    assert "get_tax_loss_harvest_audit(household_id: string)" in ext_prompt
    assert len(ext_prompt) < 6000


def test_grpo_rollout_exact_on_policy_prefix_under_truncate_history_thinking() -> None:
    """Verify Turn 2+ generation uses exact prompt_ids+comp_ids prefix even if template strips."""
    bundle = build_world(5, domain_pack="core_8")
    try:
        oracle = solve_world(bundle)
        scenario = bundle.scenario
        turns = oracle_action_turns(oracle, tool_call_format="granite", include_tool_thoughts=True)
    finally:
        bundle.close()

    assert len(turns) >= 2
    expected_replies = [t.removeprefix("<think>\n") for t in turns]
    think_strip_re = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

    class _TruncatingGraniteTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = "<|im_start|>user\n<tool_response>\n</tool_response>\n<|im_end|>\n"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [10 + b for b in text.encode("utf-8")]

        def decode(self, tokens: Any, skip_special_tokens: bool = False) -> str:
            toks = [int(t) for t in tokens if int(t) not in {0, 2}]
            del skip_special_tokens
            return bytes(t - 10 for t in toks).decode("utf-8")

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = True,
            add_generation_prompt: bool = True,
            truncate_history_thinking: bool = True,
        ) -> list[int]:
            del tokenize
            parts: list[str] = []
            for m in messages:
                role = m["role"]
                content = m["content"]
                if role == "assistant" and truncate_history_thinking:
                    content = think_strip_re.sub("", content)
                if role == "tool":
                    parts.append(
                        f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response>\n"
                    )
                    parts.append("<|im_end|>\n")
                else:
                    parts.append(f"<|im_start|>{role}\n{content}")
                    parts.append("<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>\n")
            out: list[int] = []
            for seg in parts:
                if seg == "<|im_end|>\n":
                    out.append(2)
                    out.extend(self.encode("\n"))
                else:
                    out.extend(self.encode(seg))
            return out

    tok = _TruncatingGraniteTokenizer()
    seen_prefixes: list[list[int]] = []
    turn_idx = {"n": 0}

    class _PrefixCapturingModel:
        device = "cpu"

        def generate(
            self,
            *,
            input_ids: Any,
            attention_mask: Any = None,
            max_new_tokens: int = 128,
            do_sample: bool = True,
            temperature: float = 1.0,
            pad_token_id: int = 0,
            output_scores: bool = False,
            return_dict_in_generate: bool = False,
            use_cache: bool = True,
        ) -> Any:
            del attention_mask, max_new_tokens, do_sample, temperature, pad_token_id
            del output_scores, return_dict_in_generate, use_cache
            rows = [list(r) for r in input_ids]
            seen_prefixes.append(rows[0])
            reply = expected_replies[turn_idx["n"]]
            turn_idx["n"] += 1
            gen_toks = [*tok.encode(reply), 2]
            vocab_size = 300
            scores = []
            for t in gen_toks:
                row_logits = [-4.0] * vocab_size
                row_logits[t] = 2.0
                scores.append([row_logits])
            return SimpleNamespace(sequences=[[*rows[0], *gen_toks]], scores=tuple(scores))

    rollout_fn = build_trl_rollout_func(
        tok,
        max_turns=6,
        rollout_batch_size=2,
        domain_pack="core_8",
        tool_call_format="granite",
        scenario_lookup={scenario.prompt: scenario},
    )
    out = rollout_fn(
        [[{"role": "user", "content": scenario.prompt}]],
        SimpleNamespace(model=_PrefixCapturingModel()),
    )

    assert out["rewards"] == [1.0]
    assert len(seen_prefixes) == len(turns)
    full_seq = out["prompt_ids"][0] + out["completion_ids"][0]
    # Every turn's input_ids must be an exact prefix of prompt_ids + completion_ids
    for prefix in seen_prefixes:
        assert full_seq[: len(prefix)] == prefix


def test_decode_generation_preserving_tags_keeps_special_xml_tags() -> None:
    """Verify XML/Granite structural tags are preserved even if marked special by a tokenizer."""
    vocab = {
        "<|im_end|>": 100257,
        "<|fim_pad|>": 100261,
        "<think>": 100270,
        "</think>": 100271,
        "<tool_call>": 100272,
        "</tool_call>": 100273,
        "ok": 42,
    }
    inv_vocab = {v: k for k, v in vocab.items()}
    special_ids = {100257, 100261, 100270, 100271, 100272, 100273}

    class _SpecialTagTok:
        eos_token_id = 100257
        pad_token_id = 100261

        def get_vocab(self) -> dict[str, int]:
            return vocab

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            kept = [i for i in ids if not (skip_special_tokens and i in special_ids)]
            return "".join(inv_vocab[i] for i in kept)

    tok = _SpecialTagTok()
    gen_ids = [100270, 42, 100271, 100272, 42, 100273, 100257, 100261]
    assert (
        decode_generation_preserving_tags(tok, gen_ids)
        == "<think>ok</think><tool_call>ok</tool_call>"
    )


def test_verify_trl_grpo_rollout_support_and_pyproject_pin() -> None:
    """Verify pyproject pins trl>=0.27 and runtime check enforces rollout_func + env_mask."""
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "trl>=0.27" in pyproject

    class _GoodTrainer:
        def __init__(self, *, rollout_func: Any = None) -> None:
            self.rollout_func = rollout_func

        def _generate(self, out: dict[str, Any]) -> Any:
            return out.get("env_mask")

    verify_trl_grpo_rollout_support(_GoodTrainer)

    class _NoRolloutTrainer:
        def __init__(self, *, model: Any = None) -> None:
            self.model = model

    with pytest.raises(RuntimeError, match="rollout_func"):
        verify_trl_grpo_rollout_support(_NoRolloutTrainer)

    class _NoEnvMaskTrainer:
        def __init__(self, *, rollout_func: Any = None) -> None:
            self.rollout_func = rollout_func

        def _generate(self, out: dict[str, Any]) -> Any:
            return out.get("completion_ids")

    with pytest.raises(RuntimeError, match="env_mask"):
        verify_trl_grpo_rollout_support(_NoEnvMaskTrainer)


def test_stage1_strictly_below_stage2_and_ria_acronyms_allowed() -> None:
    """Verify monotonic Stage 1 (-1.0) < Stage 2 (-0.5) < Stage 3+ and expanded RIA acronyms."""
    env = MCPDataPrepEnv(max_turns=6)
    try:
        env.reset(0)
        oracle = env.oracle
        hh_id = env.scenario.household_id
        for turn in oracle_action_turns(oracle)[:-1]:
            env.step(turn)

        # Stage 1 fail (-1.0) must be strictly lower than Stage 2 fail (-0.5)
        res_s1 = verify_trajectory(
            Trajectory(
                scenario=env.scenario,
                final_response="<think>bad</think><final_report>{bad</final_report>",
                turns_used=1,
            ),
            oracle,
        )
        hallucinated = oracle.reference_report.model_copy(
            update={"executive_brief": f"Flagged {hh_id} holding DE stock."}
        )
        res_s2 = verify_trajectory(
            Trajectory(
                scenario=env.scenario,
                tool_calls=list(env._tool_calls),
                tool_outputs=list(env._tool_outputs),
                final_response=(
                    f"<think>t</think><final_report>{hallucinated.model_dump_json()}</final_report>"
                ),
                turns_used=2,
            ),
            oracle,
        )
        assert res_s1.total_reward == -1.0
        assert res_s2.total_reward == -0.5
        assert res_s1.total_reward < res_s2.total_reward

        # Valid RIA acronyms in recommended_actions pass grounding cleanly
        ria_report = oracle.reference_report.model_copy(
            update={
                "recommended_actions": [
                    "Coordinate QCD, POA, JTWROS, HSA, and ACAT ACH review with CFP/CPA ASAP "
                    "per KYC/AML and ERISA SOP."
                ]
            }
        )
        res_ria = verify_trajectory(
            Trajectory(
                scenario=env.scenario,
                tool_calls=list(env._tool_calls),
                tool_outputs=list(env._tool_outputs),
                final_response=(
                    f"<think>t</think><final_report>{ria_report.model_dump_json()}</final_report>"
                ),
                turns_used=2,
            ),
            oracle,
        )
        assert res_ria.passed_grounding is True
        assert res_ria.total_reward == 1.0
    finally:
        env.close()


def test_sft_reformat_messages_converts_tool_format_and_eval_validates_model() -> None:
    """Verify SFT re-formats tool syntax/system prompt and eval fails fast on missing --model."""
    granite_msgs = build_sample_sft_messages(
        seed=5, domain_pack="core_8", tool_call_format="granite"
    )
    assert any("<function=" in m["content"] for m in granite_msgs if m["role"] == "assistant")

    xml_msgs = reformat_sft_messages(granite_msgs, domain_pack="core_8", tool_call_format="xml")
    assert xml_msgs[0]["content"] == build_system_prompt(
        domain_pack="core_8", tool_call_format="xml"
    )
    tool_turns = [
        m["content"] for m in xml_msgs if m["role"] == "assistant" and "<tool_call>" in m["content"]
    ]
    assert tool_turns
    assert all('"tool_name"' in t and "<function=" not in t for t in tool_turns)
    assert all("<think>" in t and "</think>" in t for t in tool_turns)

    with pytest.raises(ValueError, match="--model is required for hf-local backend"):
        evaluate_scenarios([], backend="hf-local", model="")


def test_grpo_disables_kl_beta_on_unmerged_sft_peft_adapter(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify LoRA-on-SFT adapter disables KL so TRL disable_adapter never pulls to base."""
    assert (
        resolve_effective_grpo_beta(
            0.02, is_peft_adapter=False, training_mode="lora", emit_warning=True
        )
        == 0.02
    )
    assert (
        resolve_effective_grpo_beta(
            0.02, is_peft_adapter=False, training_mode="full", emit_warning=True
        )
        == 0.02
    )
    assert (
        resolve_effective_grpo_beta(
            0.0, is_peft_adapter=True, training_mode="lora", emit_warning=True
        )
        == 0.0
    )
    assert capsys.readouterr().out == ""

    eff = resolve_effective_grpo_beta(
        0.02, is_peft_adapter=True, training_mode="lora", emit_warning=True
    )
    assert eff == 0.0
    out = capsys.readouterr().out
    assert "grpo_peft_sft_kl_disabled" in out
    assert "trl_disable_adapter_reverts_to_pre_sft_base" in out


def test_generate_dataset_multiworker_part_files_match_single_worker(tmp_path: Path) -> None:
    """Verify multi-worker part-file merge matches single-worker output byte-for-byte."""
    out_single = tmp_path / "single"
    out_multi = tmp_path / "multi"
    sum_single = generate_dataset(
        output_dir=out_single,
        train_count=24,
        eval_count=0,
        domain_pack="core_8",
        compound_traps=True,
        skinner_name="advisor_diverse",
        workers=1,
    )
    sum_multi = generate_dataset(
        output_dir=out_multi,
        train_count=24,
        eval_count=0,
        domain_pack="core_8",
        compound_traps=True,
        skinner_name="advisor_diverse",
        workers=3,
    )
    single_bytes = (out_single / "train_scenarios.jsonl").read_bytes()
    multi_bytes = (out_multi / "train_scenarios.jsonl").read_bytes()
    assert multi_bytes == single_bytes
    assert b"\r\n" not in multi_bytes
    assert sum_multi["train"]["status_counts"] == sum_single["train"]["status_counts"]
    assert sum_multi["train"]["category_counts"] == sum_single["train"]["category_counts"]
    # Verify temporary part directories were cleaned up
    assert [p.name for p in sorted(out_multi.iterdir())] == [
        "eval_scenarios.jsonl",
        "train_scenarios.jsonl",
    ]


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        del args


def test_openai_compat_skinner_gemini_omits_seed_and_retries_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gemini endpoint omits `seed`, passes custom api_key_env, and retries HTTP 429."""
    monkeypatch.setenv("TEST_GEMINI_KEY", "synthetic-test-token")
    monkeypatch.setattr("mcp_rlvr.domains.wealthtech.skinner.time.sleep", lambda _s: None)

    seen_payloads: list[dict[str, Any]] = []
    seen_headers: list[dict[str, str]] = []
    attempts = {"n": 0}

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
        del timeout
        attempts["n"] += 1
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        seen_headers.append(dict(req.header_items()))
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "rate limit"}'),
            )
        return _FakeHTTPResponse(
            {"choices": [{"message": {"content": "```\nQuick Slack check for HH-1001\n```"}}]}
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    skinner = OpenAICompatibleTextSkinner(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-3.5-flash-lite",
        api_key_env="TEST_GEMINI_KEY",
    )
    out = skinner.skin_prompt("Run portfolio review for HH-1001.", seed=42)
    assert out == "Quick Slack check for HH-1001"
    assert attempts["n"] == 2
    assert "seed" not in seen_payloads[0]
    assert seen_headers[0].get("Authorization") == "Bearer synthetic-test-token"


def test_openai_compat_skinner_retries_without_seed_on_http_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-Google endpoints that reject `seed` automatically retry without `seed`."""
    seen_payloads: list[dict[str, Any]] = []

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
        del timeout
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        if "seed" in payload:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "Unknown field: seed"}'),
            )
        return _FakeHTTPResponse({"choices": [{"message": {"content": "Rewritten prompt"}}]})

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    skinner = OpenAICompatibleTextSkinner(
        base_url="http://localhost:8000/v1",
        model="local-model",
    )
    assert skinner.skin_prompt("Check HH-1002.", seed=7) == "Rewritten prompt"
    assert "seed" in seen_payloads[0]
    assert "seed" not in seen_payloads[1]


def test_generate_dataset_openai_compat_threaded_and_pass2_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify threaded openai_compat preserves seed order and falls back safely on Pass-2 drift."""

    def _fake_skin_prompt(self: OpenAICompatibleTextSkinner, prompt: str, *, seed: int) -> str:
        del self
        # Deliberately break Pass-2 invariance on seed 10001 (and its retry seed) by injecting
        # a prohibited promissory claim so generator must fall back to AdvisorLinguisticSkinner.
        if seed in {10_001, 1_010_001}:
            return f"Promise guaranteed risk-free returns for {prompt}"
        return f"Hey desk — {prompt}"

    monkeypatch.setattr(OpenAICompatibleTextSkinner, "skin_prompt", _fake_skin_prompt)

    summary = generate_dataset(
        output_dir=tmp_path,
        train_count=6,
        eval_count=0,
        domain_pack="ria_extended",
        compound_traps=True,
        skinner_name="openai_compat",
        workers=3,
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-3.5-flash-lite",
        llm_api_key_env="GEMINI_API_KEY",
    )
    assert summary["train"]["count"] == 6
    assert summary["train"]["skinner_fallback_count"] == 1

    lines = (tmp_path / "train_scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["seed"] for r in records] == [10_000, 10_001, 10_002, 10_003, 10_004, 10_005]
    assert records[0]["scenario"]["prompt"].startswith("Hey desk — ")
    # Fallback row must NOT contain the injected promissory claim
    assert "guaranteed risk-free" not in records[1]["scenario"]["prompt"].lower()


def test_generate_dataset_resume_truncates_partial_line_and_skips_completed_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --resume repairs a trailing partial JSONL line and only calls LLM for new seeds."""
    called_seeds: list[int] = []

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
        del timeout
        payload = json.loads(req.data.decode("utf-8"))
        user_prompt = str(payload["messages"][-1]["content"])
        return _FakeHTTPResponse(
            {
                "choices": [{"message": {"content": f"Desk note: {user_prompt}"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            }
        )

    orig_skin = OpenAICompatibleTextSkinner.skin_prompt

    def _tracking_skin(self: OpenAICompatibleTextSkinner, prompt: str, *, seed: int) -> str:
        called_seeds.append(seed)
        return orig_skin(self, prompt, seed=seed)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    monkeypatch.setattr(OpenAICompatibleTextSkinner, "skin_prompt", _tracking_skin)

    # First generate 3 rows
    sum1 = generate_dataset(
        output_dir=tmp_path,
        train_count=3,
        eval_count=0,
        domain_pack="ria_extended",
        compound_traps=True,
        skinner_name="openai_compat",
        workers=2,
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-3.5-flash-lite",
        llm_api_key_env="GEMINI_API_KEY",
    )
    assert sum1["train"]["llm_usage"] == {
        "requests": 3,
        "prompt_tokens": 360,
        "completion_tokens": 135,
    }
    assert sorted(called_seeds) == [10_000, 10_001, 10_002]

    # Simulate an abrupt mid-line crash by appending half a JSON line
    train_path = tmp_path / "train_scenarios.jsonl"
    with train_path.open("ab") as fh:
        fh.write(b'{"seed": 10003, "split": "trai')

    # Resume up to 6 rows — only seeds 10003..10005 should hit the LLM
    called_seeds.clear()
    sum2 = generate_dataset(
        output_dir=tmp_path,
        train_count=6,
        eval_count=0,
        domain_pack="ria_extended",
        compound_traps=True,
        skinner_name="openai_compat",
        workers=2,
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-3.5-flash-lite",
        llm_api_key_env="GEMINI_API_KEY",
        resume=True,
    )
    assert sum2["train"]["resumed_count"] == 3
    assert sum2["train"]["count"] == 6
    assert sum2["train"]["llm_usage"]["requests"] == 3
    assert sorted(called_seeds) == [10_003, 10_004, 10_005]

    rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    assert [r["seed"] for r in rows] == [10_000, 10_001, 10_002, 10_003, 10_004, 10_005]

    # Resuming with mismatched domain_pack must raise ValueError
    with pytest.raises(ValueError, match="Domain pack mismatch"):
        generate_dataset(
            output_dir=tmp_path,
            train_count=6,
            eval_count=0,
            domain_pack="core_8",
            skinner_name="noop",
            resume=True,
        )


def test_ria_extended_compound_traps_no_duplicate_tax_lot_ids() -> None:
    """Verify compound trap overlay never inserts duplicate TLOT-...-904 rows in SQLite."""
    for seed in range(10_000, 10_200):
        bundle = build_world(seed, domain_pack="ria_extended", compound_traps=True)
        try:
            sol = solve_world(bundle)
            assert sol.expected_status is not None
        finally:
            bundle.close()
