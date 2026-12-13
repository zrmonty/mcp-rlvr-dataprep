"""Offline 2-pass RLVR + SFT dataset generator.

Pass 1: Builds isolated SQLite worlds, runs ``solve_world``, verifies ``reward == 1.0``
        via ``MCPDataPrepEnv``, and records both TRL ``prompt`` and multi-turn SFT ``messages``.
Pass 2: Applies optional ``TextSkinner`` while asserting exact post-skin invariance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import format_chat_prompt, format_tool_response
from mcp_rlvr.core.schemas import AuditReport, OracleSolution, ScenarioSpec
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns


class DatasetRecord(BaseModel):
    """Single JSONL training or evaluation record supporting both SFT and GRPO."""

    model_config = ConfigDict(extra="forbid")

    seed: int
    split: str
    scenario: ScenarioSpec
    oracle: OracleSolution
    reference_turns: list[str]
    prompt: list[dict[str, str]]
    messages: list[dict[str, str]]


class TextSkinner(Protocol):
    """Optional Pass 2 natural-language rephraser preserving numeric & policy invariants."""

    def skin_prompt(self, prompt: str, *, seed: int) -> str:
        """Rephrase prompt surface text without changing numbers, dates, or policy rules."""
        ...

    def skin_brief(self, report: AuditReport, *, seed: int) -> AuditReport:
        """Rephrase narrative brief without altering status, codes, or grounded figures."""
        ...


class NoOpTextSkinner:
    """Deterministic identity skinner used for offline reproducible dataset generation."""

    def skin_prompt(self, prompt: str, *, seed: int) -> str:
        del seed
        return prompt

    def skin_brief(self, report: AuditReport, *, seed: int) -> AuditReport:
        del seed
        return report


class OpenAICompatibleTextSkinner:
    """Stub Pass 2 LLM skinner targeting any OpenAI-compatible inference endpoint."""

    def __init__(self, *, base_url: str, model: str, api_key_env: str = "OPENAI_API_KEY") -> None:
        self.base_url = base_url
        self.model = model
        self.api_key_env = api_key_env

    def skin_prompt(self, prompt: str, *, seed: int) -> str:
        del prompt, seed
        raise NotImplementedError(
            "OpenAICompatibleTextSkinner is a Phase 3 stub; supply an HTTP client in production."
        )

    def skin_brief(self, report: AuditReport, *, seed: int) -> AuditReport:
        del report, seed
        raise NotImplementedError(
            "OpenAICompatibleTextSkinner is a Phase 3 stub; supply an HTTP client in production."
        )


def _generate_split(
    *,
    split: str,
    start_seed: int,
    count: int,
    skinner: TextSkinner,
    output_path: Path,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = MCPDataPrepEnv(max_turns=6)
    status_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}

    try:
        with output_path.open("w", encoding="utf-8") as fh:
            for offset in range(count):
                seed = start_seed + offset
                _, _ = env.reset(seed)
                oracle = env.oracle
                turns = oracle_action_turns(oracle)

                skinned_prompt = skinner.skin_prompt(env.scenario.prompt, seed=seed)
                messages: list[dict[str, str]] = format_chat_prompt(skinned_prompt)

                # Pass 1: self-verify exact 1.0 score and capture multi-turn SFT messages
                done = False
                reward = 0.0
                for turn_action in turns:
                    messages.append({"role": "assistant", "content": turn_action})
                    obs, reward, done, _ = env.step(turn_action)
                    if not done:
                        tool_text = format_tool_response(obs.get("tool_results", []))
                        messages.append({"role": "tool", "content": tool_text})

                if not done or reward != 1.0:
                    raise RuntimeError(
                        f"Pass 1 oracle verification failed for seed={seed}: "
                        f"done={done}, reward={reward}"
                    )

                # Pass 2: optional text skinning with invariance check
                skinned_scenario = env.scenario.model_copy(update={"prompt": skinned_prompt})
                skinned_report = skinner.skin_brief(oracle.reference_report, seed=seed)
                if (
                    skinned_report.status != oracle.expected_status
                    or skinned_report.finding_codes != oracle.expected_finding_codes
                ):
                    raise RuntimeError(f"Pass 2 skinner mutated oracle labels on seed={seed}")

                skinned_oracle = oracle.model_copy(update={"reference_report": skinned_report})
                record = DatasetRecord(
                    seed=seed,
                    split=split,
                    scenario=skinned_scenario,
                    oracle=skinned_oracle,
                    reference_turns=turns,
                    prompt=messages[:2],
                    messages=messages,
                )
                fh.write(json.dumps(record.model_dump(mode="json")) + "\n")

                st = oracle.expected_status.value
                cat = skinned_scenario.category.value
                status_counts[st] = status_counts.get(st, 0) + 1
                category_counts[cat] = category_counts.get(cat, 0) + 1
    finally:
        env.close()

    return {
        "split": split,
        "count": count,
        "output_path": str(output_path),
        "status_counts": status_counts,
        "category_counts": category_counts,
    }


def generate_dataset(
    *,
    output_dir: Path,
    train_count: int = 3000,
    eval_count: int = 300,
    base_seed: int = 0,
    eval_seed_offset: int = 100_000,
    skinner: TextSkinner | None = None,
) -> dict[str, Any]:
    """Generate stratified train and held-out eval JSONL files."""
    active_skinner = skinner or NoOpTextSkinner()
    train_summary = _generate_split(
        split="train",
        start_seed=base_seed,
        count=train_count,
        skinner=active_skinner,
        output_path=output_dir / "train_scenarios.jsonl",
    )
    eval_summary = _generate_split(
        split="eval",
        start_seed=base_seed + eval_seed_offset,
        count=eval_count,
        skinner=active_skinner,
        output_path=output_dir / "eval_scenarios.jsonl",
    )
    return {"train": train_summary, "eval": eval_summary}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate RLVR/SFT WealthTech JSONL datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-count", type=int, default=3000)
    parser.add_argument("--eval-count", type=int, default=300)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--eval-seed-offset", type=int, default=100_000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for dataset generation."""
    args = _parse_args(argv)
    summary = generate_dataset(
        output_dir=args.output_dir,
        train_count=args.train_count,
        eval_count=args.eval_count,
        base_seed=args.base_seed,
        eval_seed_offset=args.eval_seed_offset,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
