"""Offline 2-pass RLVR + SFT dataset generator.

Pass 1: Builds isolated SQLite worlds, runs ``solve_world``, verifies ``reward == 1.0``
        via ``MCPDataPrepEnv``, and records both TRL ``prompt`` and multi-turn SFT ``messages``.
Pass 2: Applies optional ``TextSkinner`` while asserting exact post-skin invariance.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import format_chat_prompt, format_tool_response
from mcp_rlvr.core.schemas import AuditReport, OracleSolution, ScenarioSpec
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns
from mcp_rlvr.domains.wealthtech.skinner import AdvisorLinguisticSkinner
from mcp_rlvr.domains.wealthtech.skinner import (
    OpenAICompatibleTextSkinner as _OpenAICompatibleTextSkinnerImpl,
)
from mcp_rlvr.domains.wealthtech.world import build_world

UNIT_TEST_SEED_RANGE: tuple[int, int] = (0, 999)
ID_EVAL_SEED_RANGE: tuple[int, int] = (1_000, 2_999)
OOD_EVAL_SEED_RANGE: tuple[int, int] = (3_000, 4_999)
TRAIN_SEED_START: int = 10_000


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) <= min(a[1], b[1])


def validate_seed_partitions(
    *,
    train_start: int,
    train_count: int,
    eval_start: int,
    eval_count: int,
    ood_start: int,
    ood_count: int,
) -> None:
    """Enforce strictly disjoint seed partitions across unit tests, ID eval, OOD eval, and train."""
    if train_count < 0 or eval_count < 0 or ood_count < 0:
        raise ValueError("Split counts must be non-negative.")

    active: list[tuple[str, tuple[int, int]]] = [("unit_tests", UNIT_TEST_SEED_RANGE)]

    if train_count > 0:
        if train_start < TRAIN_SEED_START:
            raise ValueError(
                f"train_start_seed ({train_start}) must be >= {TRAIN_SEED_START} "
                "to avoid leaking unit test and evaluation partitions."
            )
        active.append(("train", (train_start, train_start + train_count - 1)))

    if eval_count > 0:
        eval_end = eval_start + eval_count - 1
        if eval_start < ID_EVAL_SEED_RANGE[0] or eval_end > ID_EVAL_SEED_RANGE[1]:
            raise ValueError(
                f"ID eval seed range [{eval_start}, {eval_end}] must stay within "
                f"{ID_EVAL_SEED_RANGE[0]}..{ID_EVAL_SEED_RANGE[1]}."
            )
        active.append(("eval", (eval_start, eval_end)))

    if ood_count > 0:
        ood_end = ood_start + ood_count - 1
        if ood_start < OOD_EVAL_SEED_RANGE[0] or ood_end > OOD_EVAL_SEED_RANGE[1]:
            raise ValueError(
                f"OOD eval seed range [{ood_start}, {ood_end}] must stay within "
                f"{OOD_EVAL_SEED_RANGE[0]}..{OOD_EVAL_SEED_RANGE[1]}."
            )
        active.append(("eval_ood", (ood_start, ood_end)))

    for idx, (name_a, range_a) in enumerate(active):
        for name_b, range_b in active[idx + 1 :]:
            if _ranges_overlap(range_a, range_b):
                raise ValueError(
                    f"Overlapping seed partitions detected between {name_a}={range_a} "
                    f"and {name_b}={range_b}."
                )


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


class OpenAICompatibleTextSkinner(_OpenAICompatibleTextSkinnerImpl):
    """Pass 2 LLM skinner targeting any OpenAI-compatible inference endpoint."""


def _make_skinner(
    skinner_name: Literal["noop", "advisor_diverse", "openai_compat"],
    *,
    style_mode: Literal["train_diverse", "ood"] = "train_diverse",
    skinner: TextSkinner | None = None,
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key_env: str = "OPENAI_API_KEY",
) -> TextSkinner:
    if skinner is not None:
        return skinner
    if skinner_name == "advisor_diverse":
        return AdvisorLinguisticSkinner(style_mode=style_mode)
    if skinner_name == "openai_compat":
        if not llm_base_url or not llm_model:
            raise ValueError("--llm-base-url and --llm-model are required for openai_compat.")
        return OpenAICompatibleTextSkinner(
            base_url=llm_base_url,
            model=llm_model,
            api_key_env=llm_api_key_env,
            style_mode=style_mode,
        )
    return NoOpTextSkinner()


def _verify_pass2_prompt(
    *,
    base_scenario: ScenarioSpec,
    skinned_prompt: str,
    oracle: OracleSolution,
    tool_call_format: Literal["auto", "xml", "granite"],
    include_tool_thoughts: bool,
    env: MCPDataPrepEnv,
) -> ScenarioSpec:
    """Verify Pass-2 prompt invariance against the deterministic oracle and reward == 1.0."""
    skinned_scenario = base_scenario.model_copy(update={"prompt": skinned_prompt})
    if skinned_prompt == base_scenario.prompt:
        return skinned_scenario

    _, _ = env.reset(skinned_scenario)
    if (
        env.oracle.expected_status != oracle.expected_status
        or env.oracle.expected_finding_codes != oracle.expected_finding_codes
    ):
        raise RuntimeError(
            f"Pass 2 skinner mutated oracle routing labels on seed={base_scenario.seed}"
        )
    done2 = False
    reward2 = 0.0
    for turn_action in oracle_action_turns(
        env.oracle,
        tool_call_format=tool_call_format,
        include_tool_thoughts=include_tool_thoughts,
    ):
        _, reward2, done2, _ = env.step(turn_action)
    if not done2 or reward2 != 1.0:
        raise RuntimeError(
            f"Pass 2 skinned oracle verification failed for seed={base_scenario.seed}: "
            f"reward={reward2}"
        )
    return skinned_scenario


def _build_record_for_seed(
    seed: int,
    *,
    split: str,
    domain_pack: Literal["core_8", "ria_extended"],
    tool_call_format: Literal["auto", "xml", "granite"] = "granite",
    include_tool_thoughts: bool = True,
    compound_traps: bool,
    ood_mode: bool,
    active_skinner: TextSkinner,
    env: MCPDataPrepEnv,
    style_mode: Literal["train_diverse", "ood"] = "train_diverse",
) -> tuple[str, str, str, bool]:
    bundle = build_world(
        seed,
        domain_pack=domain_pack,
        compound_traps=compound_traps,
        ood_mode=ood_mode,
    )
    base_scenario = bundle.scenario
    bundle.close()

    _, _ = env.reset(base_scenario)
    oracle = env.oracle
    turns = oracle_action_turns(
        oracle,
        tool_call_format=tool_call_format,
        include_tool_thoughts=include_tool_thoughts,
    )

    # Pass 1: self-verify exact 1.0 score and capture multi-turn assistant/tool messages
    pass1_tail_messages: list[dict[str, str]] = []
    done = False
    reward = 0.0
    for turn_action in turns:
        pass1_tail_messages.append({"role": "assistant", "content": turn_action})
        obs, reward, done, _ = env.step(turn_action)
        if not done:
            tool_text = format_tool_response(obs.get("tool_results", []))
            pass1_tail_messages.append({"role": "tool", "content": tool_text})

    if not done or reward != 1.0:
        raise RuntimeError(
            f"Pass 1 oracle verification failed for seed={seed}: done={done}, reward={reward}"
        )

    # Pass 2: text skinning + invariance verification (safe fallback for stochastic LLM skinners)
    used_fallback = False
    is_llm_skinner = isinstance(active_skinner, _OpenAICompatibleTextSkinnerImpl)
    if is_llm_skinner:
        skinned_scenario: ScenarioSpec | None = None
        for attempt_seed in (seed, seed + 1_000_000):
            try:
                candidate_prompt = active_skinner.skin_prompt(
                    base_scenario.prompt, seed=attempt_seed
                )
                skinned_scenario = _verify_pass2_prompt(
                    base_scenario=base_scenario,
                    skinned_prompt=candidate_prompt,
                    oracle=oracle,
                    tool_call_format=tool_call_format,
                    include_tool_thoughts=include_tool_thoughts,
                    env=env,
                )
                break
            except Exception:
                continue
        if skinned_scenario is None:
            fallback_skinner = AdvisorLinguisticSkinner(style_mode=style_mode)
            fallback_prompt = fallback_skinner.skin_prompt(base_scenario.prompt, seed=seed)
            skinned_scenario = _verify_pass2_prompt(
                base_scenario=base_scenario,
                skinned_prompt=fallback_prompt,
                oracle=oracle,
                tool_call_format=tool_call_format,
                include_tool_thoughts=include_tool_thoughts,
                env=env,
            )
            used_fallback = True
    else:
        skinned_prompt = active_skinner.skin_prompt(base_scenario.prompt, seed=seed)
        skinned_scenario = _verify_pass2_prompt(
            base_scenario=base_scenario,
            skinned_prompt=skinned_prompt,
            oracle=oracle,
            tool_call_format=tool_call_format,
            include_tool_thoughts=include_tool_thoughts,
            env=env,
        )

    messages: list[dict[str, str]] = (
        format_chat_prompt(
            skinned_scenario.prompt,
            domain_pack=domain_pack,
            tool_call_format=tool_call_format,
        )
        + pass1_tail_messages
    )

    skinned_report = active_skinner.skin_brief(oracle.reference_report, seed=seed)
    if (
        skinned_report.status != oracle.expected_status
        or skinned_report.finding_codes != oracle.expected_finding_codes
    ):
        raise RuntimeError(f"Pass 2 skinner mutated oracle report labels on seed={seed}")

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
    return (
        json.dumps(record.model_dump(mode="json")),
        oracle.expected_status.value,
        skinned_scenario.category.value,
        used_fallback,
    )


def _generate_chunk_worker(
    args: tuple[Any, ...],
) -> tuple[str, dict[str, int], dict[str, int], int]:
    (
        split,
        seeds,
        part_path_str,
        domain_pack,
        tool_call_format,
        include_tool_thoughts,
        compound_traps,
        ood_mode,
        skinner_name,
        style_mode,
        llm_base_url,
        llm_model,
        llm_api_key_env,
    ) = args
    active_skinner = _make_skinner(
        skinner_name,
        style_mode=style_mode,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key_env=llm_api_key_env,
    )
    status_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    fallback_count = 0
    part_path = Path(part_path_str)
    env = MCPDataPrepEnv(max_turns=6, domain_pack=domain_pack)
    try:
        with part_path.open("w", encoding="utf-8", newline="\n") as fh:
            for seed in seeds:
                line_json, st, cat, used_fallback = _build_record_for_seed(
                    seed,
                    split=split,
                    domain_pack=domain_pack,
                    tool_call_format=tool_call_format,
                    include_tool_thoughts=include_tool_thoughts,
                    compound_traps=compound_traps,
                    ood_mode=ood_mode,
                    active_skinner=active_skinner,
                    env=env,
                    style_mode=style_mode,
                )
                fh.write(line_json + "\n")
                status_counts[st] = status_counts.get(st, 0) + 1
                category_counts[cat] = category_counts.get(cat, 0) + 1
                if used_fallback:
                    fallback_count += 1
        return part_path_str, status_counts, category_counts, fallback_count
    finally:
        env.close()


def _generate_threaded_chunk(
    *,
    split: str,
    seeds: list[int],
    domain_pack: Literal["core_8", "ria_extended"],
    tool_call_format: Literal["auto", "xml", "granite"],
    include_tool_thoughts: bool,
    compound_traps: bool,
    ood_mode: bool,
    active_skinner: TextSkinner,
    style_mode: Literal["train_diverse", "ood"],
) -> tuple[list[str], dict[str, int], dict[str, int], int]:
    lines: list[str] = []
    status_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    fallback_count = 0
    env = MCPDataPrepEnv(max_turns=6, domain_pack=domain_pack)
    try:
        for seed in seeds:
            line_json, st, cat, used_fallback = _build_record_for_seed(
                seed,
                split=split,
                domain_pack=domain_pack,
                tool_call_format=tool_call_format,
                include_tool_thoughts=include_tool_thoughts,
                compound_traps=compound_traps,
                ood_mode=ood_mode,
                active_skinner=active_skinner,
                env=env,
                style_mode=style_mode,
            )
            lines.append(line_json)
            status_counts[st] = status_counts.get(st, 0) + 1
            category_counts[cat] = category_counts.get(cat, 0) + 1
            if used_fallback:
                fallback_count += 1
        return lines, status_counts, category_counts, fallback_count
    finally:
        env.close()


def _generate_split(
    *,
    split: str,
    start_seed: int,
    count: int,
    skinner: TextSkinner,
    output_path: Path,
    domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    tool_call_format: Literal["auto", "xml", "granite"] = "granite",
    include_tool_thoughts: bool = True,
    compound_traps: bool = False,
    ood_mode: bool = False,
    workers: int = 1,
    skinner_name: Literal["noop", "advisor_diverse", "openai_compat"] = "noop",
    style_mode: Literal["train_diverse", "ood"] = "train_diverse",
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key_env: str = "OPENAI_API_KEY",
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    fallback_count = 0
    seeds = [start_seed + offset for offset in range(count)]

    if workers > 1 and count >= 20 and type(skinner) in {NoOpTextSkinner, AdvisorLinguisticSkinner}:
        chunk_size = max(1, (count + workers - 1) // workers)
        chunks = [seeds[i : i + chunk_size] for i in range(0, len(seeds), chunk_size)]
        with tempfile.TemporaryDirectory(
            dir=output_path.parent, prefix=f".{output_path.stem}_parts_"
        ) as tmp_dir:
            tmp_root = Path(tmp_dir)
            tasks = [
                (
                    split,
                    chunk,
                    str(tmp_root / f"part_{chunk_idx:04d}.jsonl"),
                    domain_pack,
                    tool_call_format,
                    include_tool_thoughts,
                    compound_traps,
                    ood_mode,
                    skinner_name,
                    style_mode,
                    llm_base_url,
                    llm_model,
                    llm_api_key_env,
                )
                for chunk_idx, chunk in enumerate(chunks)
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                chunk_results = list(pool.map(_generate_chunk_worker, tasks))
            with output_path.open("wb") as out_fh:
                for part_path_str, part_statuses, part_categories, part_fb in chunk_results:
                    with Path(part_path_str).open("rb") as part_fh:
                        shutil.copyfileobj(part_fh, out_fh)
                    for st, cnt in part_statuses.items():
                        status_counts[st] = status_counts.get(st, 0) + cnt
                    for cat, cnt in part_categories.items():
                        category_counts[cat] = category_counts.get(cat, 0) + cnt
                    fallback_count += part_fb
    elif workers > 1 and count >= 2 and isinstance(skinner, _OpenAICompatibleTextSkinnerImpl):
        effective_workers = min(workers, count)
        chunk_size = max(1, (count + effective_workers - 1) // effective_workers)
        chunks = [seeds[i : i + chunk_size] for i in range(0, len(seeds), chunk_size)]
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            futures = [
                pool.submit(
                    _generate_threaded_chunk,
                    split=split,
                    seeds=chunk,
                    domain_pack=domain_pack,
                    tool_call_format=tool_call_format,
                    include_tool_thoughts=include_tool_thoughts,
                    compound_traps=compound_traps,
                    ood_mode=ood_mode,
                    active_skinner=skinner,
                    style_mode=style_mode,
                )
                for chunk in chunks
            ]
            with output_path.open("w", encoding="utf-8", newline="\n") as fh:
                for fut in futures:
                    chunk_lines, part_statuses, part_categories, part_fb = fut.result()
                    for line_json in chunk_lines:
                        fh.write(line_json + "\n")
                    for st, cnt in part_statuses.items():
                        status_counts[st] = status_counts.get(st, 0) + cnt
                    for cat, cnt in part_categories.items():
                        category_counts[cat] = category_counts.get(cat, 0) + cnt
                    fallback_count += part_fb
    else:
        env = MCPDataPrepEnv(max_turns=6, domain_pack=domain_pack)
        try:
            with output_path.open("w", encoding="utf-8", newline="\n") as fh:
                for seed in seeds:
                    line_json, st, cat, used_fallback = _build_record_for_seed(
                        seed,
                        split=split,
                        domain_pack=domain_pack,
                        tool_call_format=tool_call_format,
                        include_tool_thoughts=include_tool_thoughts,
                        compound_traps=compound_traps,
                        ood_mode=ood_mode,
                        active_skinner=skinner,
                        env=env,
                        style_mode=style_mode,
                    )
                    fh.write(line_json + "\n")
                    status_counts[st] = status_counts.get(st, 0) + 1
                    category_counts[cat] = category_counts.get(cat, 0) + 1
                    if used_fallback:
                        fallback_count += 1
        finally:
            env.close()

    return {
        "split": split,
        "count": count,
        "seed_range": [start_seed, start_seed + count - 1] if count > 0 else None,
        "output_path": str(output_path),
        "status_counts": status_counts,
        "category_counts": category_counts,
        "skinner_fallback_count": fallback_count,
    }


def generate_dataset(
    *,
    output_dir: Path,
    train_count: int = 3000,
    eval_count: int = 300,
    ood_count: int = 0,
    train_start_seed: int = TRAIN_SEED_START,
    eval_start_seed: int = ID_EVAL_SEED_RANGE[0],
    ood_start_seed: int = OOD_EVAL_SEED_RANGE[0],
    domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    tool_call_format: Literal["auto", "xml", "granite"] = "granite",
    include_tool_thoughts: bool = True,
    compound_traps: bool = False,
    skinner: TextSkinner | None = None,
    skinner_name: Literal["noop", "advisor_diverse", "openai_compat"] = "noop",
    workers: int = 1,
    llm_base_url: str = "",
    llm_model: str = "",
    llm_api_key_env: str = "OPENAI_API_KEY",
) -> dict[str, Any]:
    """Generate stratified, strictly disjoint train, ID eval, and optional OOD eval JSONL files."""
    validate_seed_partitions(
        train_start=train_start_seed,
        train_count=train_count,
        eval_start=eval_start_seed,
        eval_count=eval_count,
        ood_start=ood_start_seed,
        ood_count=ood_count,
    )
    active_skinner = _make_skinner(
        skinner_name,
        style_mode="train_diverse",
        skinner=skinner,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key_env=llm_api_key_env,
    )
    train_summary = _generate_split(
        split="train",
        start_seed=train_start_seed,
        count=train_count,
        skinner=active_skinner,
        output_path=output_dir / "train_scenarios.jsonl",
        domain_pack=domain_pack,
        tool_call_format=tool_call_format,
        include_tool_thoughts=include_tool_thoughts,
        compound_traps=compound_traps,
        ood_mode=False,
        workers=workers,
        skinner_name=skinner_name,
        style_mode="train_diverse",
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key_env=llm_api_key_env,
    )
    eval_summary = _generate_split(
        split="eval",
        start_seed=eval_start_seed,
        count=eval_count,
        skinner=active_skinner,
        output_path=output_dir / "eval_scenarios.jsonl",
        domain_pack=domain_pack,
        tool_call_format=tool_call_format,
        include_tool_thoughts=include_tool_thoughts,
        compound_traps=compound_traps,
        ood_mode=False,
        workers=workers,
        skinner_name=skinner_name,
        style_mode="train_diverse",
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_api_key_env=llm_api_key_env,
    )
    result: dict[str, Any] = {
        "train": train_summary,
        "eval": eval_summary,
        "tool_call_format": tool_call_format,
        "include_tool_thoughts": include_tool_thoughts,
    }
    if ood_count > 0:
        ood_skinner_name: Literal["noop", "advisor_diverse", "openai_compat"] = (
            "advisor_diverse" if skinner is None and skinner_name == "noop" else skinner_name
        )
        ood_skinner = _make_skinner(
            ood_skinner_name,
            style_mode="ood",
            skinner=skinner,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key_env=llm_api_key_env,
        )
        result["eval_ood"] = _generate_split(
            split="eval_ood",
            start_seed=ood_start_seed,
            count=ood_count,
            skinner=ood_skinner,
            output_path=output_dir / "eval_ood_scenarios.jsonl",
            domain_pack=domain_pack,
            tool_call_format=tool_call_format,
            include_tool_thoughts=include_tool_thoughts,
            compound_traps=True,
            ood_mode=True,
            workers=workers,
            skinner_name=ood_skinner_name,
            style_mode="ood",
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key_env=llm_api_key_env,
        )
    return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate RLVR/SFT WealthTech JSONL datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-count", type=int, default=3000)
    parser.add_argument("--eval-count", type=int, default=300)
    parser.add_argument("--ood-count", type=int, default=0)
    parser.add_argument("--train-start-seed", type=int, default=TRAIN_SEED_START)
    parser.add_argument("--eval-start-seed", type=int, default=ID_EVAL_SEED_RANGE[0])
    parser.add_argument("--ood-start-seed", type=int, default=OOD_EVAL_SEED_RANGE[0])
    parser.add_argument("--domain-pack", choices=["core_8", "ria_extended"], default="core_8")
    parser.add_argument("--tool-call-format", choices=["auto", "xml", "granite"], default="granite")
    parser.add_argument(
        "--no-tool-thoughts",
        action="store_true",
        help="Omit intermediate <think> blocks on oracle tool-call turns.",
    )
    parser.add_argument("--compound-traps", action="store_true")
    parser.add_argument(
        "--skinner", choices=["noop", "advisor_diverse", "openai_compat"], default="noop"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--llm-base-url", type=str, default="")
    parser.add_argument("--llm-model", type=str, default="")
    parser.add_argument("--llm-api-key-env", type=str, default="OPENAI_API_KEY")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for dataset generation."""
    args = _parse_args(argv)
    summary = generate_dataset(
        output_dir=args.output_dir,
        train_count=args.train_count,
        eval_count=args.eval_count,
        ood_count=args.ood_count,
        train_start_seed=args.train_start_seed,
        eval_start_seed=args.eval_start_seed,
        ood_start_seed=args.ood_start_seed,
        domain_pack=args.domain_pack,
        tool_call_format=args.tool_call_format,
        include_tool_thoughts=not args.no_tool_thoughts,
        compound_traps=args.compound_traps,
        skinner_name=args.skinner,
        workers=args.workers,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_api_key_env=args.llm_api_key_env,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
