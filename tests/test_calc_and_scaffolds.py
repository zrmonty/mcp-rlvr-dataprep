"""Unit tests for Decimal math, SECURE 2.0 RMD, Env caps, adapters, SFT/GRPO & evals."""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.opa_policy import PrincipalContext
from mcp_rlvr.domains.wealthtech.adapters import (
    DataBackend,
    OrionAdapterConfig,
    OrionPortfolioAdapter,
    PostgresReadReplicaAdapter,
    PostgresReadReplicaConfig,
    RedisLookaheadCacheAdapter,
    RedisLookaheadCacheConfig,
    SalesforceFSCAdapter,
    SalesforceFSCConfig,
)
from mcp_rlvr.domains.wealthtech.tools.common import (
    ProvenanceModel,
    derive_age_context,
    reference_clock,
)
from mcp_rlvr.domains.wealthtech.world import build_world
from scripts.eval_model import evaluate_scenarios
from scripts.generate_dataset import generate_dataset
from scripts.train_grpo import (
    GRPOTrainingConfig,
    MultiTurnRolloutRunner,
    rlvr_reward_func,
    run_training,
)
from scripts.train_sft import SFTWarmupConfig, run_sft_warmup


def test_decimal_aum_and_secure2_rmd_and_provenance() -> None:
    """Verify exact Decimal AUM, SECURE 2.0 RMD ages, and deterministic ProvenanceModel."""
    bundle = build_world(0)
    try:
        hh_id = bundle.scenario.household_id
        summary = bundle.backend.get_portfolio_summary_raw(hh_id)
        assert summary is not None
        assert isinstance(summary["authoritative_aum_usd"], Decimal)

        accounts = bundle.backend.get_accounts(hh_id)
        lots = bundle.backend.get_tax_lots(hh_id)
        expected_cash = sum(
            (Decimal(str(a["cash_balance"])) for a in accounts),
            start=Decimal("0.00"),
        )
        expected_lots = sum(
            (Decimal(str(lot["market_value"])) for lot in lots),
            start=Decimal("0.00"),
        )
        assert summary["authoritative_aum_usd"] == expected_cash + expected_lots

        ref = date.fromisoformat(bundle.scenario.reference_date)
        with reference_clock(ref):
            # SECURE 2.0 RMD birth-year thresholds (72 / 73 / 75)
            assert derive_age_context("1950-01-15", ref)["rmd_eligible"] is True
            assert derive_age_context("1952-01-15", ref)["rmd_eligible"] is True
            assert derive_age_context("1965-01-15", ref)["rmd_eligible"] is False

            fresh_orion = ProvenanceModel(
                source_system="orion",
                as_of_date=(ref - timedelta(days=2)).isoformat(),
            )
            stale_orion = ProvenanceModel(
                source_system="orion",
                as_of_date=(ref - timedelta(days=4)).isoformat(),
            )
            fresh_zocks = ProvenanceModel(
                source_system="zocks",
                as_of_date=(ref - timedelta(days=45)).isoformat(),
            )
            assert fresh_orion.data_age_days == 2
            assert fresh_orion.is_stale is False
            assert stale_orion.data_age_days == 4
            assert stale_orion.is_stale is True
            assert fresh_zocks.is_stale is False
    finally:
        bundle.close()


def test_env_max_turns_and_malformed_calls() -> None:
    """Verify MCPDataPrepEnv enforces max_turns=6 and handles malformed tool calls cleanly."""
    env = MCPDataPrepEnv(max_turns=6)
    try:
        obs, _ = env.reset(0)
        assert obs["max_turns"] == 6
        assert len(obs["tools"]) == 8

        obs1, r1, d1, _ = env.step("<tool_call>{bad json</tool_call>")
        assert d1 is False
        assert r1 == 0.0
        assert obs1["tool_results"][0]["error_code"] == "GW_INPUT_INVALID"

        for _ in range(4):
            _, r_mid, d_mid, _ = env.step("plain text without tags")
            assert d_mid is False
            assert r_mid == 0.0

        obs6, r6, d6, info6 = env.step("still no final report")
        assert d6 is True
        assert r6 == -1.0
        assert obs6["turn_limit_exceeded"] is True
        assert info6["verification"]["stage1_schema_ok"] is False
    finally:
        env.close()


def test_production_adapter_protocol_and_redis_lookahead_cache() -> None:
    """Verify DataBackend Protocol conformance, stub errors, and 5-bday Redis cache."""
    pg = PostgresReadReplicaAdapter(PostgresReadReplicaConfig())
    sf = SalesforceFSCAdapter(SalesforceFSCConfig())
    orion = OrionPortfolioAdapter(OrionAdapterConfig())

    assert isinstance(pg, DataBackend)
    assert isinstance(sf, DataBackend)
    assert isinstance(orion, DataBackend)

    with pytest.raises(NotImplementedError):
        pg.get_household("HH-00000")
    with pytest.raises(PermissionError):
        pg.create_salesforce_task({}, "OID-1", date(2026, 6, 15))
    with pytest.raises(NotImplementedError):
        sf.get_household_brief_raw("HH-00000")
    with pytest.raises(NotImplementedError):
        orion.get_portfolio_summary_raw("HH-00000")

    bundle = build_world(11)
    try:
        cache = RedisLookaheadCacheAdapter(
            bundle.backend,
            RedisLookaheadCacheConfig(lookahead_business_days=5),
        )
        assert isinstance(cache, DataBackend)
        ref = date.fromisoformat(bundle.scenario.reference_date)
        hh_id = bundle.scenario.household_id

        with reference_clock(ref):
            warmed = cache.warm_lookahead(bundle.scenario.advisor_oid, ref)
            assert hh_id in warmed
            assert cache.cache_misses == 4
            _ = cache.get_household_brief_raw(hh_id)
            _ = cache.get_portfolio_summary_raw(hh_id)
            assert cache.cache_hits == 2

            hh_name = str(bundle.backend.get_household(hh_id)["household_name"])
            cache.create_salesforce_task(
                {
                    "household_id": hh_id,
                    "expected_household_name": hh_name,
                    "subject": "Cache invalidation check",
                    "notes": "Confirmed test.",
                    "due_date": (ref + timedelta(days=5)).isoformat(),
                    "priority": "Normal",
                },
                bundle.scenario.advisor_oid,
                ref,
            )
            _ = cache.get_household_brief_raw(hh_id)
            assert cache.cache_misses == 5

        with reference_clock(ref + timedelta(days=14)):
            _ = cache.get_portfolio_summary_raw(hh_id)
            assert cache.cache_misses == 6
    finally:
        bundle.close()


def test_dataset_sft_grpo_and_eval_scaffolds(tmp_path: Path) -> None:
    """Verify 2-pass dataset (prompt + SFT messages), SFT/GRPO dry runs, and eval harness."""
    summary = generate_dataset(
        output_dir=tmp_path,
        train_count=20,
        eval_count=20,
    )
    assert summary["train"]["count"] == 20
    assert summary["eval"]["count"] == 20

    train_path = tmp_path / "train_scenarios.jsonl"
    eval_path = tmp_path / "eval_scenarios.jsonl"
    assert eval_path.exists()
    train_lines = train_path.read_text(encoding="utf-8").strip().splitlines()
    eval_lines = eval_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(train_lines) == 20
    assert len(eval_lines) == 20

    first = json.loads(train_lines[0])
    eval_first = json.loads(eval_lines[0])
    assert first["seed"] == 10_000
    assert eval_first["seed"] == 1_000
    assert len(first["prompt"]) == 2
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][-1]["role"] == "assistant"
    assert any(m["role"] == "tool" for m in first["messages"])

    sft_dry = run_sft_warmup(SFTWarmupConfig(), dry_run=True)
    assert sft_dry["mode"] == "dry_run"
    assert sft_dry["sample_message_count"] >= 4

    grpo_dry = run_training(GRPOTrainingConfig(), dry_run=True)
    assert grpo_dry["mode"] == "dry_run"
    assert grpo_dry["smoke_reward"] == 1.0
    assert grpo_dry["loss_mask_values"] == [0, 1]

    # Verify MultiTurnRolloutRunner & TRL singular kwargs reward callback
    assert isinstance(MultiTurnRolloutRunner(), MultiTurnRolloutRunner)
    assert isinstance(PrincipalContext(), PrincipalContext)
    assert rlvr_reward_func(
        ["<think>bad</think><final_report>{}</final_report>"],
        seed=[0],
    ) == [-1.0]

    # Evaluate generated eval split with oracle & always-escalate backends
    eval_scenarios = [build_world(1_000 + i).scenario for i in range(20)]
    oracle_eval = evaluate_scenarios(eval_scenarios, backend="oracle")
    assert oracle_eval["mean_reward"] == 1.0
    assert oracle_eval["exact_1_0_rate"] == 1.0

    esc_eval = evaluate_scenarios(eval_scenarios, backend="always-escalate")
    assert esc_eval["mean_reward"] < 0.15
