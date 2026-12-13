"""Tests covering all 4 pillars of the 200 H100-hour RIA powerhouse roadmap."""

from __future__ import annotations

import contextlib
import gc
import json
import math
import sys
import weakref
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.gateway_sim import GatewayMiddleware
from mcp_rlvr.core.opa_policy import PrincipalContext
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
from mcp_rlvr.domains.wealthtech.skinner import AdvisorLinguisticSkinner
from mcp_rlvr.domains.wealthtech.world import build_world
from scripts.eval_model import evaluate_scenarios
from scripts.generate_dataset import generate_dataset
from scripts.train_grpo import (
    GRPOTrainingConfig,
    _extract_token_ids_and_logprobs,
    _generate_turn_batch,
    build_trl_rollout_func,
    run_training,
)
from scripts.train_grpo import _parse_args as parse_grpo_args
from scripts.train_sft import (
    SFTWarmupConfig,
    run_sft_warmup,
)
from scripts.train_sft import _parse_args as parse_sft_args


class _BatchedDummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self, texts_to_ids: dict[str, list[int]] | None = None) -> None:
        self._vocab_offset = 100
        self._texts_to_ids = texts_to_ids or {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self._texts_to_ids:
            return list(self._texts_to_ids[text])
        return [self._vocab_offset + (b % 200) for b in text.encode("utf-8")]

    def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
        tok_list = tokens.tolist() if hasattr(tokens, "tolist") else [int(x) for x in tokens]
        if skip_special_tokens:
            tok_list = [t for t in tok_list if t not in {0, 2}]
        for text, expected in self._texts_to_ids.items():
            if tok_list == expected:
                return text
        raise ValueError(f"Unexpected token ids in mock decode: {tok_list}")

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        return_tensors: str | None = None,
    ) -> Any:
        del tokenize, add_generation_prompt
        serialized = json.dumps(messages, ensure_ascii=False)
        raw_bytes = [300 + b for b in serialized.encode("utf-8")]
        if return_tensors == "pt":
            return [raw_bytes]
        return raw_bytes


class _BatchedScoredOracleModel:
    device = "cpu"

    def __init__(
        self,
        turns_by_prompt: dict[str, list[str]],
        reply_to_tok: dict[str, int],
        *,
        vocab_size: int = 512,
    ) -> None:
        self._turns_by_prompt = turns_by_prompt
        self._reply_to_tok = reply_to_tok
        self._vocab_size = vocab_size
        self.batch_sizes_seen: list[int] = []

    def generate(
        self,
        *,
        input_ids: Any,
        attention_mask: Any = None,
        max_new_tokens: int = 128,
        do_sample: bool = True,
        temperature: float = 0.7,
        pad_token_id: int = 0,
        output_scores: bool = False,
        return_dict_in_generate: bool = False,
    ) -> Any:
        del attention_mask, max_new_tokens, do_sample, temperature, output_scores
        del return_dict_in_generate
        batch_rows = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        self.batch_sizes_seen.append(len(batch_rows))

        chosen_toks: list[int] = []
        for row in batch_rows:
            raw_bytes = bytes(tok - 300 for tok in row if tok != pad_token_id and tok >= 300)
            messages = json.loads(raw_bytes.decode("utf-8"))
            user_prompt = next(m["content"] for m in messages if m["role"] == "user")
            asst_seen = sum(1 for m in messages if m["role"] == "assistant")
            reply = self._turns_by_prompt[user_prompt][asst_seen]
            chosen_toks.append(self._reply_to_tok[reply])

        # Step 0 emits unique token for each reply, Step 1 emits EOS (token_id=2)
        sequences = [[*row, tok, 2] for row, tok in zip(batch_rows, chosen_toks, strict=True)]

        step0_logits = [[-4.0] * self._vocab_size for _ in batch_rows]
        for r_idx, tok in enumerate(chosen_toks):
            step0_logits[r_idx][tok] = 2.0
        step1_logits = [[-5.0] * self._vocab_size for _ in batch_rows]
        for r_idx in range(len(batch_rows)):
            step1_logits[r_idx][2] = 3.0

        return SimpleNamespace(sequences=sequences, scores=(step0_logits, step1_logits))


def test_extended_ria_5_modules_decimal_and_zero_pii() -> None:
    """Verify all 5 extended RIA tools enforce Decimal math, RBAC, and zero PII leaks."""
    # Seeds 20..24 target the 5 extended RIA specialist slots when cycle == 0
    for seed, expected_tool, expected_flag_key in (
        (20, "get_tax_loss_harvest_audit", "wash_sale_risk_detected"),
        (21, "get_ips_compliance_check", "ips_breach_detected"),
        (22, "get_beneficiary_estate_audit", "gap_detected"),
        (23, "get_fee_billing_reconciliation", "discrepancy_detected"),
        (24, "get_reg_bi_adv_compliance", "reg_bi_adv_gap_detected"),
    ):
        bundle = build_world(seed, domain_pack="ria_extended")
        try:
            sc = bundle.scenario
            ref = date.fromisoformat(sc.reference_date)
            members = bundle.backend.get_members(sc.household_id)
            accounts = bundle.backend.get_accounts(sc.household_id)
            raw_secrets = [
                str(members[0]["ssn"]),
                str(members[0]["dob"]),
                str(members[0]["full_name"]),
                str(members[1]["full_name"]),
                str(accounts[0]["account_number"]),
            ]

            gw = GatewayMiddleware(
                authorized_household_id=sc.household_id,
                pii_context=bundle.backend.get_pii_entities(sc.household_id),
                backend=bundle.backend,
                reference_date=ref,
                acting_user_oid=sc.advisor_oid,
                principal=PrincipalContext(actor_oid=sc.advisor_oid),
                domain_pack="ria_extended",
            )
            res = gw.invoke(expected_tool, {"household_id": sc.household_id})
            assert res.ok is True, f"Seed {seed} {expected_tool} failed: {res.output}"
            assert res.output[expected_flag_key] is True
            serialized = res.llm_text or ""
            for secret in raw_secrets:
                assert secret not in serialized, f"Leaked {secret} in {expected_tool}"

            if expected_tool == "get_fee_billing_reconciliation":
                aum = Decimal(str(res.output["billable_aum_usd"]))
                bps = Decimal(str(res.output["contracted_annual_bps"]))
                exp_fee = Decimal(str(res.output["expected_quarterly_fee_usd"]))
                billed_fee = Decimal(str(res.output["billed_quarterly_fee_usd"]))
                variance = Decimal(str(res.output["fee_variance_usd"]))
                assert billed_fee - exp_fee == variance
                assert abs((aum * bps / Decimal("10000") / Decimal("4")) - exp_fee) < Decimal(
                    "0.01"
                )
        finally:
            bundle.close()

    # OPA check: core_8 blocks extended tools; grp-compliance allows brief + reg_bi in extended
    b24 = build_world(24, domain_pack="ria_extended")
    try:
        sc = b24.scenario
        ref = date.fromisoformat(sc.reference_date)
        gw_core = GatewayMiddleware(
            authorized_household_id=sc.household_id,
            pii_context=b24.backend.get_pii_entities(sc.household_id),
            backend=b24.backend,
            reference_date=ref,
            domain_pack="core_8",
        )
        res_core = gw_core.invoke("get_reg_bi_adv_compliance", {"household_id": sc.household_id})
        assert res_core.ok is False

        gw_comp = GatewayMiddleware(
            authorized_household_id=sc.household_id,
            pii_context=b24.backend.get_pii_entities(sc.household_id),
            backend=b24.backend,
            reference_date=ref,
            principal=PrincipalContext(user_groups=["grp-compliance"]),
            domain_pack="ria_extended",
        )
        res_reg = gw_comp.invoke("get_reg_bi_adv_compliance", {"household_id": sc.household_id})
        res_fee = gw_comp.invoke(
            "get_fee_billing_reconciliation", {"household_id": sc.household_id}
        )
        assert res_reg.ok is True
        assert res_fee.ok is False
    finally:
        b24.close()


def test_compound_traps_advisor_skinner_and_ood_split(tmp_path: Path) -> None:
    """Verify 2-4 simultaneous compound traps, messy linguistic skinner, and strict OOD split."""
    # 1. Compound traps overlay 2-4 simultaneous findings & remain 100% solvable
    multi_finding_episodes = 0
    env = MCPDataPrepEnv(max_turns=6, domain_pack="ria_extended")
    try:
        for seed in range(25):
            bundle = build_world(seed, domain_pack="ria_extended", compound_traps=True)
            sc = bundle.scenario
            bundle.close()
            _, _ = env.reset(sc)
            turns = oracle_action_turns(env.oracle)
            done = False
            reward = 0.0
            for t in turns:
                _, reward, done, _ = env.step(t)
            assert done is True
            assert reward == 1.0
            if (
                "COMPOUND_MULTI_TRAP" in sc.expected_trap_tags
                and len(env.oracle.expected_finding_codes) >= 2
            ):
                multi_finding_episodes += 1
        assert multi_finding_episodes >= 10

        # 2. Verify OOD pools are disjoint from train pools & skinner keeps reward == 1.0
        train_lasts: set[str] = set()
        train_states: set[str] = set()
        train_tickers: set[str] = set()
        ood_lasts: set[str] = set()
        ood_states: set[str] = set()
        ood_tickers: set[str] = set()

        for s in range(20):
            b_tr = build_world(s, domain_pack="core_8", ood_mode=False)
            hh_tr = b_tr.backend.get_household(b_tr.scenario.household_id)
            assert hh_tr is not None
            train_lasts.add(str(hh_tr["household_name"]).split()[0])
            train_states.add(str(hh_tr["tax_state"]))
            train_tickers.update(
                str(lot["ticker"]) for lot in b_tr.backend.get_tax_lots(b_tr.scenario.household_id)
            )
            b_tr.close()

            b_ood = build_world(
                100_000 + s, domain_pack="ria_extended", compound_traps=True, ood_mode=True
            )
            ood_sc = b_ood.scenario
            hh_ood = b_ood.backend.get_household(ood_sc.household_id)
            assert hh_ood is not None
            ood_lasts.add(str(hh_ood["household_name"]).split()[0])
            ood_states.add(str(hh_ood["tax_state"]))
            ood_tickers.update(
                str(lot["ticker"]) for lot in b_ood.backend.get_tax_lots(ood_sc.household_id)
            )
            b_ood.close()

            skinned = AdvisorLinguisticSkinner(style_mode="ood").skin_prompt(ood_sc.prompt, seed=s)
            ood_skinned = ood_sc.model_copy(update={"prompt": skinned})
            env.reset(ood_skinned)
            turns = oracle_action_turns(env.oracle)
            for t in turns:
                _, reward, done, _ = env.step(t)
            assert done and reward == 1.0

        assert train_lasts.isdisjoint(ood_lasts)
        assert train_states.isdisjoint(ood_states)
        assert train_tickers.isdisjoint(ood_tickers)
    finally:
        env.close()

    # 3. End-to-end dataset generation with extended pack + compound + diverse skinner + OOD split
    summary = generate_dataset(
        output_dir=tmp_path,
        train_count=25,
        eval_count=10,
        ood_count=25,
        domain_pack="ria_extended",
        compound_traps=True,
        skinner_name="advisor_diverse",
        workers=1,
    )
    assert summary["train"]["count"] == 25
    assert summary["eval"]["count"] == 10
    assert summary["eval_ood"]["count"] == 25
    ood_path = tmp_path / "eval_ood_scenarios.jsonl"
    assert ood_path.exists()
    first_ood = json.loads(ood_path.read_text(encoding="utf-8").splitlines()[0])
    assert first_ood["scenario"]["domain_pack"] == "ria_extended"
    assert first_ood["scenario"]["variant_style"] == "ood"


def test_grpo_batched_rollout_and_real_logprobs() -> None:
    """Verify batched GRPO rollouts capture exact non-zero assistant token logprobs."""
    # Direct unit test of _extract_token_ids_and_logprobs (EOS cutoff + pad strip + log_softmax)
    row0_scores = [[[0.0, 2.0, 0.0, 0.0]], [[0.0, 0.0, 3.0, -1.0]], [[1.0, 0.0, 0.0, 0.0]]]
    gen_ids, lps = _extract_token_ids_and_logprobs(
        [99, 1, 2, 0],
        prompt_len=1,
        scores=row0_scores,
        row_idx=0,
        eos_token_id=2,
        pad_token_id=0,
    )
    assert gen_ids == [1, 2]
    assert len(lps) == 2
    expected_lp0 = 2.0 - math.log(math.exp(2.0) + 3.0)
    assert abs(lps[0] - expected_lp0) < 1e-6
    assert lps[0] < 0.0 and lps[1] < 0.0

    # End-to-end batched build_trl_rollout_func across 6 prompts with rollout_batch_size=3
    lookup = {}
    turns_by_prompt: dict[str, list[str]] = {}
    reply_to_tok: dict[str, int] = {}
    texts_to_ids: dict[str, list[int]] = {}
    next_tok = 400
    for s in (0, 1, 6, 12, 20, 24):
        b = build_world(s, domain_pack="ria_extended")
        try:
            oracle = solve_world(b)
            lookup[b.scenario.prompt] = b.scenario
            turns = oracle_action_turns(oracle)
            turns_by_prompt[b.scenario.prompt] = turns
            for t in turns:
                if t not in reply_to_tok:
                    reply_to_tok[t] = next_tok
                    texts_to_ids[t] = [next_tok]
                    next_tok += 1
        finally:
            b.close()

    tokenizer = _BatchedDummyTokenizer(texts_to_ids=texts_to_ids)
    model = _BatchedScoredOracleModel(turns_by_prompt, reply_to_tok, vocab_size=next_tok + 16)
    rollout_fn = build_trl_rollout_func(
        tokenizer,
        max_turns=6,
        rollout_batch_size=3,
        domain_pack="ria_extended",
        scenario_lookup=lookup,
    )

    prompts = [[{"role": "user", "content": p}] for p in turns_by_prompt]
    out = rollout_fn(prompts, SimpleNamespace(model=model))

    assert out["rewards"] == [1.0] * len(prompts)
    assert any(bs == 3 for bs in model.batch_sizes_seen)
    assert max(model.batch_sizes_seen) == 3

    for comp_ids, mask, lps in zip(
        out["completion_ids"], out["completion_mask"], out["logprobs"], strict=True
    ):
        assert len(comp_ids) == len(mask) == len(lps)
        assert any(m == 1 and lp < 0.0 for m, lp in zip(mask, lps, strict=True))
        assert all(lp == 0.0 for m, lp in zip(mask, lps, strict=True) if m == 0)


def test_full_ft_config_and_eval_failure_diagnostics(tmp_path: Path) -> None:
    """Verify full-FT CLI/config support and eval failure-mode diagnostics & failure dumps."""
    argv_sft = [
        "--training-mode",
        "full",
        "--domain-pack",
        "ria_extended",
        "--tool-call-format",
        "granite",
        "--learning-rate",
        "1e-5",
        "--num-train-epochs",
        "2",
    ]
    ns_sft = parse_sft_args(argv_sft)
    cfg_sft = SFTWarmupConfig(
        training_mode=ns_sft.training_mode,
        domain_pack=ns_sft.domain_pack,
        tool_call_format=ns_sft.tool_call_format,
        learning_rate=ns_sft.learning_rate,
        num_train_epochs=ns_sft.num_train_epochs,
    )
    dry_sft = run_sft_warmup(cfg_sft, dry_run=True)
    assert dry_sft["resolved_optim"] == "adamw_bnb_8bit"
    assert dry_sft["config"]["domain_pack"] == "ria_extended"
    assert dry_sft["config"]["tool_call_format"] == "granite"

    argv_grpo = [*argv_sft, "--rollout-batch-size", "8"]
    ns_grpo = parse_grpo_args(argv_grpo)
    cfg_grpo = GRPOTrainingConfig(
        training_mode=ns_grpo.training_mode,
        domain_pack=ns_grpo.domain_pack,
        tool_call_format=ns_grpo.tool_call_format,
        learning_rate=ns_grpo.learning_rate,
        num_train_epochs=ns_grpo.num_train_epochs,
        rollout_batch_size=ns_grpo.rollout_batch_size,
    )
    dry_grpo = run_training(cfg_grpo, dry_run=True)
    assert dry_grpo["resolved_optim"] == "adamw_bnb_8bit"
    assert dry_grpo["smoke_reward"] == 1.0
    assert dry_grpo["config"]["rollout_batch_size"] == 8

    # Failure diagnostics & dump JSONL on always-escalate baseline across extended scenarios
    eval_scenarios = []
    for s in range(15):
        b = build_world(200 + s, domain_pack="ria_extended", compound_traps=True)
        try:
            eval_scenarios.append(b.scenario)
        finally:
            b.close()

    dump_path = tmp_path / "failures.jsonl"
    summary = evaluate_scenarios(
        eval_scenarios,
        backend="always-escalate",
        domain_pack="ria_extended",
        failure_dump_jsonl=dump_path,
        max_failure_dumps=10,
    )
    assert "failure_mode_counts" in summary
    assert summary["failure_mode_counts"]["status_mismatch"] >= 1
    assert summary["failure_mode_counts"]["missing_finding_codes"] >= 1
    assert "status_confusion_matrix" in summary
    assert "per_finding_code_metrics" in summary
    assert "by_trap_tag_mean_reward" in summary
    assert dump_path.exists()
    dumped = [json.loads(line) for line in dump_path.read_text(encoding="utf-8").splitlines()]
    assert 1 <= len(dumped) <= 10
    assert all(row["reward"] < 1.0 for row in dumped)


def test_generate_turn_batch_no_grad_eval_cache_and_scores_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _generate_turn_batch toggles no_grad/eval/use_cache, frees scores, and restores."""
    assert GRPOTrainingConfig().max_completion_length == 4096

    state = {"no_grad_active": False, "no_grad_entries": 0}

    @contextlib.contextmanager
    def _fake_no_grad() -> Any:
        state["no_grad_entries"] += 1
        state["no_grad_active"] = True
        try:
            yield
        finally:
            state["no_grad_active"] = False

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=_fake_no_grad))

    class _ScoresContainer(list[Any]):
        """Weakref-able scores sequence to verify immediate deallocation after extraction."""

    scores_refs: list[weakref.ref[Any]] = []
    observed: dict[str, Any] = {}

    class _StatefulMockModel:
        device = "cpu"

        def __init__(self, *, should_fail: bool = False) -> None:
            self.training = True
            self.config = SimpleNamespace(use_cache=False)
            self._should_fail = should_fail

        def eval(self) -> None:
            self.training = False

        def train(self, mode: bool = True) -> None:
            self.training = bool(mode)

        def generate(
            self,
            *,
            input_ids: Any,
            attention_mask: Any = None,
            max_new_tokens: int = 128,
            do_sample: bool = True,
            temperature: float = 0.7,
            pad_token_id: int = 0,
            output_scores: bool = False,
            return_dict_in_generate: bool = False,
            use_cache: bool | None = None,
        ) -> Any:
            del attention_mask, max_new_tokens, do_sample, temperature, pad_token_id
            del output_scores, return_dict_in_generate
            observed["no_grad_active"] = state["no_grad_active"]
            observed["training_in_generate"] = self.training
            observed["config_use_cache_in_generate"] = self.config.use_cache
            observed["use_cache_kwarg"] = use_cache
            if self._should_fail:
                raise RuntimeError("simulated generate failure")
            rows = list(input_ids)
            sequences = [[*r, 401, 2] for r in rows]
            scores_obj = _ScoresContainer([[[0.0] * 405], [[0.0] * 405]])
            scores_obj[0][0][401] = 2.0
            scores_obj[1][0][2] = 3.0
            scores_refs.append(weakref.ref(scores_obj))
            return SimpleNamespace(sequences=sequences, scores=scores_obj)

    tok = _BatchedDummyTokenizer(texts_to_ids={"ok-reply": [401]})
    model = _StatefulMockModel(should_fail=False)
    results = _generate_turn_batch(
        model,
        tok,
        [[{"role": "user", "content": "check HH-00001"}]],
        max_new_tokens=32,
        temperature=0.7,
    )
    gc.collect()

    assert len(results) == 1
    assert results[0][0] == "ok-reply"
    assert results[0][1] == [401, 2]
    assert results[0][2] is not None and all(lp < 0.0 for lp in results[0][2])
    assert observed == {
        "no_grad_active": True,
        "training_in_generate": False,
        "config_use_cache_in_generate": True,
        "use_cache_kwarg": True,
    }
    assert state["no_grad_active"] is False
    assert state["no_grad_entries"] == 1
    assert model.training is True
    assert model.config.use_cache is False
    assert scores_refs and scores_refs[0]() is None

    # Exception path must still restore training mode, use_cache, and exit no_grad
    failing_model = _StatefulMockModel(should_fail=True)
    with pytest.raises(RuntimeError, match="simulated generate failure"):
        _generate_turn_batch(
            failing_model,
            tok,
            [[{"role": "user", "content": "check HH-00001"}]],
            max_new_tokens=32,
            temperature=0.7,
        )
    assert state["no_grad_active"] is False
    assert state["no_grad_entries"] == 2
    assert failing_model.training is True
    assert failing_model.config.use_cache is False
