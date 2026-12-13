"""Mandatory Phase 2 acceptance test: 100% oracle solvability across 100 generated seeds."""

from __future__ import annotations

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.schemas import AuditStatus, FindingCode
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns
from mcp_rlvr.domains.wealthtech.tools import TOOL_CATALOG


def test_oracle_solvability_100_seeds() -> None:
    """Replay the Python oracle's reference trajectory across 100 seeds (100% score 1.0)."""
    observed_statuses: set[AuditStatus] = set()
    observed_codes: set[FindingCode] = set()
    observed_tools: set[str] = set()

    env = MCPDataPrepEnv(max_turns=6)
    try:
        for seed in range(100):
            _, _ = env.reset(seed)
            turns = oracle_action_turns(env.oracle)
            assert len(turns) <= 6, f"Oracle exceeded max_turns on seed={seed}: {len(turns)}"

            done = False
            reward = 0.0
            info: dict[str, object] = {}
            for turn_action in turns:
                _, reward, done, info = env.step(turn_action)

            assert done is True, f"Episode did not terminate on seed={seed}"
            assert reward == 1.0, (
                f"Seed {seed} ({env.scenario.category.value}, {env.scenario.expected_trap_tags}) "
                f"scored {reward} != 1.0; details={info.get('verification')}"
            )

            observed_statuses.add(env.oracle.expected_status)
            observed_codes.update(env.oracle.expected_finding_codes)
            for tc in env.oracle.reference_tool_calls:
                observed_tools.add(tc.tool_name)
    finally:
        env.close()

    assert observed_statuses == {AuditStatus.PASS, AuditStatus.FLAG, AuditStatus.ESCALATE}
    assert observed_codes == set(FindingCode)
    assert observed_tools == set(TOOL_CATALOG.keys())
