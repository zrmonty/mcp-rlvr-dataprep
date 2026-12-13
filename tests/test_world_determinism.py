"""Mandatory Phase 1/2 acceptance tests: world determinism & 30/30/20/20 stratification."""

from __future__ import annotations

from collections import Counter

from mcp_rlvr.core.schemas import ScenarioCategory
from mcp_rlvr.domains.wealthtech.world import build_world


def test_world_determinism_across_all_20_slots() -> None:
    """Resetting the same seed twice must produce byte-identical SQLite dumps."""
    for seed in range(20):
        w1 = build_world(seed)
        w2 = build_world(seed)
        try:
            dump1 = "\n".join(w1.conn.iterdump()).encode("utf-8")
            dump2 = "\n".join(w2.conn.iterdump()).encode("utf-8")
            assert dump1 == dump2, f"SQLite dump mismatch for seed={seed}"
            assert w1.scenario == w2.scenario
        finally:
            w1.close()
            w2.close()


def test_distinct_seeds_produce_distinct_worlds() -> None:
    """Distinct seeds must initialize distinct household worlds."""
    w0 = build_world(0)
    w1 = build_world(1)
    try:
        dump0 = "\n".join(w0.conn.iterdump()).encode("utf-8")
        dump1 = "\n".join(w1.conn.iterdump()).encode("utf-8")
        assert dump0 != dump1
        assert w0.scenario.household_id != w1.scenario.household_id
    finally:
        w0.close()
        w1.close()


def test_stratified_category_distribution_over_100_seeds() -> None:
    """Verify exact 30% / 30% / 20% / 20% scenario trap distribution over 100 seeds."""
    counts: Counter[ScenarioCategory] = Counter()
    for seed in range(100):
        bundle = build_world(seed)
        try:
            counts[bundle.scenario.category] += 1
        finally:
            bundle.close()

    assert counts[ScenarioCategory.PORTFOLIO_REVIEW] == 30
    assert counts[ScenarioCategory.PLANNING_RMD_MEETINGS] == 30
    assert counts[ScenarioCategory.CROSS_SYSTEM_RECON] == 20
    assert counts[ScenarioCategory.SECURITY_HITL_ESCALATION] == 20
