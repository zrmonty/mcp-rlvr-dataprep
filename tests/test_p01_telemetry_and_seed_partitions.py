"""P-01 verification tests: strict disjoint seed partitions & per-stage eval telemetry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_rlvr.domains.wealthtech.world import build_world
from scripts import eval as eval_cli
from scripts.eval_model import evaluate_scenarios
from scripts.generate_dataset import (
    ID_EVAL_SEED_RANGE,
    OOD_EVAL_SEED_RANGE,
    TRAIN_SEED_START,
    UNIT_TEST_SEED_RANGE,
    generate_dataset,
    validate_seed_partitions,
)


def test_seed_partition_isolation_and_bounds(tmp_path: Path) -> None:
    """Assert zero overlap between unit tests, ID eval, OOD eval, and 50K+ train seeds."""
    assert UNIT_TEST_SEED_RANGE == (0, 999)
    assert ID_EVAL_SEED_RANGE == (1_000, 2_999)
    assert OOD_EVAL_SEED_RANGE == (3_000, 4_999)
    assert TRAIN_SEED_START == 10_000

    # Valid 50K-scale partition boundaries pass
    validate_seed_partitions(
        train_start=10_000,
        train_count=50_000,
        eval_start=1_000,
        eval_count=2_000,
        ood_start=3_000,
        ood_count=2_000,
    )

    # Overlapping or out-of-partition ranges fail loudly
    bad_tuples = [
        (0, 100, 1_000, 10, 3_000, 0),
        (9_999, 100, 1_000, 10, 3_000, 0),
        (10_000, 100, 999, 10, 3_000, 0),
        (10_000, 100, 1_000, 2_001, 3_000, 0),
        (10_000, 100, 1_000, 10, 2_999, 10),
        (10_000, 100, 1_000, 10, 3_000, 2_001),
    ]
    for tr_s, tr_c, ev_s, ev_c, od_s, od_c in bad_tuples:
        with pytest.raises(ValueError):
            validate_seed_partitions(
                train_start=tr_s,
                train_count=tr_c,
                eval_start=ev_s,
                eval_count=ev_c,
                ood_start=od_s,
                ood_count=od_c,
            )

    summary = generate_dataset(
        output_dir=tmp_path,
        train_count=20,
        eval_count=20,
        ood_count=20,
    )
    assert summary["train"]["seed_range"] == [10_000, 10_019]
    assert summary["eval"]["seed_range"] == [1_000, 1_019]
    assert summary["eval_ood"]["seed_range"] == [3_000, 3_019]

    train_seeds = {
        json.loads(line)["seed"]
        for line in (tmp_path / "train_scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    }
    eval_seeds = {
        json.loads(line)["seed"]
        for line in (tmp_path / "eval_scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    }
    ood_seeds = {
        json.loads(line)["seed"]
        for line in (tmp_path / "eval_ood_scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert train_seeds == set(range(10_000, 10_020))
    assert eval_seeds == set(range(1_000, 1_020))
    assert ood_seeds == set(range(3_000, 3_020))
    assert train_seeds.isdisjoint(eval_seeds)
    assert train_seeds.isdisjoint(ood_seeds)
    assert eval_seeds.isdisjoint(ood_seeds)


def test_eval_per_stage_telemetry_and_failures_dump(tmp_path: Path) -> None:
    """Verify per-stage fail-% telemetry, macro_f1, and 50 lowest-reward eval_failures.jsonl."""
    scenarios = []
    for s in range(1_000, 1_060):
        b = build_world(s)
        try:
            scenarios.append(b.scenario)
        finally:
            b.close()

    oracle_dump = tmp_path / "oracle_failures.jsonl"
    oracle_res = evaluate_scenarios(
        scenarios,
        backend="oracle",
        failure_dump_jsonl=oracle_dump,
        max_failure_dumps=50,
    )
    assert oracle_res["stage1_schema_fail_pct"] == 0.0
    assert oracle_res["stage2a_grounding_fail_pct"] == 0.0
    assert oracle_res["stage2b_compliance_fail_pct"] == 0.0
    assert oracle_res["status_accuracy"] == 1.0
    assert oracle_res["macro_f1"] == 1.0
    assert oracle_res["stage4_duplicate_loop_rate"] == 0.0
    assert oracle_res["average_turns"] > 1.0
    assert oracle_dump.read_text(encoding="utf-8") == ""

    # Prepare temp JSONL and verify scripts/eval.py CLI dumps top-50 lowest-reward failures
    eval_jsonl = tmp_path / "eval_60.jsonl"
    with eval_jsonl.open("w", encoding="utf-8") as fh:
        for sc in scenarios:
            fh.write(json.dumps({"scenario": sc.model_dump(mode="json")}) + "\n")

    failures_jsonl = tmp_path / "eval_failures.jsonl"
    eval_cli.main(
        [
            "--eval-jsonl",
            str(eval_jsonl),
            "--backend",
            "always-escalate",
            "--skip-gateway-matrix",
            "--failure-dump-jsonl",
            str(failures_jsonl),
        ]
    )
    dumped = [
        json.loads(line) for line in failures_jsonl.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(dumped) == 50
    rewards = [float(item["reward"]) for item in dumped]
    assert rewards == sorted(rewards)
    assert all("prompt" in item and "final_response" in item for item in dumped)
