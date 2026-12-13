"""Phase 3 multi-turn TRL GRPOTrainer + Unsloth H100 harness targeting IBM Granite 4.2 8B."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import build_system_prompt, format_chat_prompt, format_tool_response
from mcp_rlvr.core.schemas import ScenarioSpec


class GRPOTrainingConfig(BaseModel):
    """Hyperparameters for multi-turn GRPO/DAPO RLVR training on Colab H100 80 GB."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = "ibm-granite/granite-4.2-8b-instruct"
    num_generations: int = Field(default=16, ge=2, le=64)
    max_turns: int = Field(default=6, ge=1, le=12)
    max_seq_length: int = 8192
    max_prompt_length: int = 2048
    max_completion_length: int = 2048
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-6
    num_train_epochs: int = 1
    bf16: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    train_jsonl: Path = Path("data/train_scenarios.jsonl")
    eval_jsonl: Path = Path("data/eval_scenarios.jsonl")
    output_dir: Path = Path("outputs/granite-4.2-8b-mcp-rlvr")
    save_strategy: Literal["steps"] = "steps"
    save_steps: int = Field(default=50, ge=50, le=100)
    save_total_limit: int = Field(default=4, ge=1, le=20)
    save_safetensors: bool = True
    logging_steps: int = Field(default=10, ge=1, le=100)
    resume_from_checkpoint: str | None = None
    seed: int = 42


_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def resolve_resume_checkpoint(
    output_dir: Path,
    resume_from_checkpoint: str | None,
    *,
    must_exist: bool = True,
) -> str | None:
    """Resolve an explicit checkpoint path or 'latest' step checkpoint under output_dir."""
    if resume_from_checkpoint is None or not resume_from_checkpoint.strip():
        return None
    raw = resume_from_checkpoint.strip()
    if raw.lower() == "latest":
        if not output_dir.exists():
            return None
        candidates: list[tuple[int, Path]] = []
        for entry in output_dir.iterdir():
            if not entry.is_dir():
                continue
            match = _CHECKPOINT_DIR_RE.match(entry.name)
            if match is not None:
                candidates.append((int(match.group(1)), entry))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return str(candidates[-1][1])

    explicit = Path(raw)
    if must_exist and not explicit.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {explicit}")
    return str(explicit)


@dataclass(slots=True)
class MultiTurnRolloutResult:
    """Single completed multi-turn rollout with assistant-only loss mask."""

    reward: float
    turns_used: int
    segments: list[tuple[str, int]]  # (text, loss_mask: 1=assistant, 0=tool_response)
    completion_text: str
    verification: dict[str, Any]
    trajectory: dict[str, Any]


class MultiTurnRolloutRunner:
    """Interactive multi-turn rollout loop stepping MCPDataPrepEnv up to max_turns=6."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns

    def run_episode(
        self,
        generate_fn: Callable[[list[dict[str, str]]], str],
        *,
        seed: int | None = None,
        scenario: ScenarioSpec | None = None,
    ) -> MultiTurnRolloutResult:
        """Execute one full multi-turn episode with assistant-only loss masking."""
        env = MCPDataPrepEnv(max_turns=self.max_turns)
        try:
            env.reset(scenario if scenario is not None else (seed or 0))
            messages = format_chat_prompt(env.scenario.prompt)
            segments: list[tuple[str, int]] = []
            done = False
            reward = 0.0
            info: dict[str, Any] = {}

            while not done:
                assistant_reply = generate_fn(messages)
                messages.append({"role": "assistant", "content": assistant_reply})
                segments.append((assistant_reply, 1))
                obs, reward, done, info = env.step(assistant_reply)
                if not done:
                    tool_msg = format_tool_response(obs.get("tool_results", []))
                    messages.append({"role": "tool", "content": tool_msg})
                    segments.append((f"\n{tool_msg}\n", 0))

            return MultiTurnRolloutResult(
                reward=float(reward),
                turns_used=int(info.get("trajectory", {}).get("turns_used", self.max_turns)),
                segments=segments,
                completion_text="".join(text for text, _ in segments),
                verification=dict(info.get("verification", {})),
                trajectory=dict(info.get("trajectory", {})),
            )
        finally:
            env.close()


def evaluate_completion(
    completion: str,
    *,
    seed: int | None = None,
    scenario: ScenarioSpec | None = None,
    max_turns: int = 6,
) -> float:
    """Score a single-turn completion string against MCPDataPrepEnv."""
    env = MCPDataPrepEnv(max_turns=max_turns)
    try:
        env.reset(scenario if scenario is not None else (seed or 0))
        _, reward, done, _ = env.step(completion)
        if not done:
            for _ in range(max_turns - 1):
                _, reward, done, _ = env.step("")
                if done:
                    break
        return float(reward)
    finally:
        env.close()


def rlvr_reward_func(
    completions: list[Any],
    seed: list[int] | None = None,
    seeds: list[int] | None = None,
    scenario: list[dict[str, Any]] | None = None,
    scenarios: list[dict[str, Any]] | None = None,
    rewards: list[float] | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible deterministic RLVR reward callback.

    Accepts precomputed multi-turn ``rewards`` (when TRL uses ``rollout_func``),
    or scores completion strings against ``seed``/``scenario`` dataset columns.
    """
    del kwargs
    if rewards is not None and len(rewards) == len(completions):
        return [float(r) for r in rewards]

    seed_col = seed if seed is not None else seeds
    scenario_col = scenario if scenario is not None else scenarios
    out: list[float] = []
    for idx, comp in enumerate(completions):
        if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
            comp_text = str(comp[-1].get("content", ""))
        else:
            comp_text = str(comp)

        sc_obj: ScenarioSpec | None = None
        if scenario_col is not None and idx < len(scenario_col):
            sc_obj = ScenarioSpec.model_validate(scenario_col[idx])
        seed_val = seed_col[idx] if seed_col is not None and idx < len(seed_col) else idx
        out.append(evaluate_completion(comp_text, seed=seed_val, scenario=sc_obj))
    return out


_PROMPT_HH_RE = re.compile(r"\bHH-(\d+)\b")


def load_scenario_lookup(jsonl_path: Path) -> dict[str, ScenarioSpec]:
    """Load unique prompt -> ScenarioSpec lookup table from JSONL dataset."""
    lookup: dict[str, ScenarioSpec] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sc = ScenarioSpec.model_validate(row["scenario"])
            lookup.setdefault(sc.prompt, sc)
    return lookup


def _extract_user_prompt_text(prompt_msgs: Any) -> str:
    if isinstance(prompt_msgs, list):
        for msg in reversed(prompt_msgs):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
        for msg in reversed(prompt_msgs):
            if isinstance(msg, dict) and "content" in msg:
                return str(msg["content"])
    return str(prompt_msgs)


def _resolve_scenario_for_prompt(
    user_text: str,
    *,
    fallback_seed: int,
    scenario_lookup: dict[str, ScenarioSpec] | None = None,
) -> tuple[int, ScenarioSpec | None]:
    if scenario_lookup is not None and user_text in scenario_lookup:
        sc = scenario_lookup[user_text]
        return sc.seed, sc
    match = _PROMPT_HH_RE.search(user_text)
    if match is not None:
        return int(match.group(1)), None
    return fallback_seed, None


def build_trl_rollout_func(
    tokenizer: Any,
    *,
    max_turns: int = 6,
    max_new_tokens_per_turn: int = 1024,
    scenario_lookup: dict[str, ScenarioSpec] | None = None,
) -> Callable[[list[Any], Any], dict[str, Any]]:
    """Build a TRL GRPOTrainer ``rollout_func`` executing interactive MCPDataPrepEnv loops."""
    runner = MultiTurnRolloutRunner(max_turns=max_turns)

    def _rollout_func(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        prompt_ids_all: list[list[int]] = []
        completion_ids_all: list[list[int]] = []
        completion_masks_all: list[list[int]] = []
        logprobs_all: list[list[float]] = []
        rewards_all: list[float] = []

        model = trainer.model
        for idx, prompt_msgs in enumerate(prompts):
            user_text = _extract_user_prompt_text(prompt_msgs)

            resolved_seed, resolved_sc = _resolve_scenario_for_prompt(
                user_text,
                fallback_seed=idx,
                scenario_lookup=scenario_lookup,
            )

            p_ids: list[int] = tokenizer.apply_chat_template(
                format_chat_prompt(user_text),
                tokenize=True,
                add_generation_prompt=True,
            )

            def _gen_turn(messages: list[dict[str, str]]) -> str:
                input_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                ).to(model.device)
                gen_out = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens_per_turn,
                    do_sample=True,
                    temperature=0.7,
                )
                new_tokens = gen_out[0, input_ids.shape[1] :]
                return str(tokenizer.decode(new_tokens, skip_special_tokens=True))

            rollout = runner.run_episode(_gen_turn, seed=resolved_seed, scenario=resolved_sc)
            comp_ids: list[int] = []
            comp_mask: list[int] = []
            for seg_text, mask_val in rollout.segments:
                toks = tokenizer.encode(seg_text, add_special_tokens=False)
                comp_ids.extend(toks)
                comp_mask.extend([mask_val] * len(toks))

            prompt_ids_all.append(p_ids)
            completion_ids_all.append(comp_ids)
            completion_masks_all.append(comp_mask)
            logprobs_all.append([0.0] * len(comp_ids))
            rewards_all.append(rollout.reward)

        return {
            "prompt_ids": prompt_ids_all,
            "completion_ids": completion_ids_all,
            "completion_mask": completion_masks_all,
            "logprobs": logprobs_all,
            "rewards": rewards_all,
        }

    return _rollout_func


def run_training(config: GRPOTrainingConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Validate configuration or launch TRL GRPOTrainer + Unsloth training."""
    sys_prompt = build_system_prompt()
    if dry_run:
        from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
        from mcp_rlvr.domains.wealthtech.world import build_world

        bundle = build_world(0)
        try:
            turns = oracle_action_turns(solve_world(bundle))
        finally:
            bundle.close()

        turn_iter = iter(turns)
        runner = MultiTurnRolloutRunner(max_turns=config.max_turns)
        rollout = runner.run_episode(lambda _msgs: next(turn_iter), seed=0)
        mask_values = {m for _, m in rollout.segments}
        resolved_resume = resolve_resume_checkpoint(
            config.output_dir, config.resume_from_checkpoint, must_exist=False
        )
        return {
            "mode": "dry_run",
            "config": config.model_dump(mode="json"),
            "resolved_resume_checkpoint": resolved_resume,
            "system_prompt_chars": len(sys_prompt),
            "smoke_reward": rollout.reward,
            "smoke_turns": rollout.turns_used,
            "loss_mask_values": sorted(mask_values),
        }

    # Lazy GPU / training imports so CPU validation and pytest never require CUDA.
    from datasets import load_dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel

    resume_ckpt = resolve_resume_checkpoint(
        config.output_dir, config.resume_from_checkpoint, must_exist=True
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        load_in_4bit=False,
        fast_inference=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.lora_target_modules,
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
    )

    dataset = load_dataset("json", data_files=str(config.train_jsonl), split="train")
    scenario_lookup = (
        load_scenario_lookup(config.train_jsonl) if config.train_jsonl.exists() else None
    )
    grpo_args = GRPOConfig(
        output_dir=str(config.output_dir),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_generations=config.num_generations,
        max_prompt_length=config.max_prompt_length,
        max_completion_length=config.max_completion_length,
        num_train_epochs=config.num_train_epochs,
        bf16=config.bf16,
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        save_safetensors=config.save_safetensors,
        logging_steps=config.logging_steps,
        seed=config.seed,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[rlvr_reward_func],
        rollout_func=build_trl_rollout_func(
            tokenizer,
            max_turns=config.max_turns,
            scenario_lookup=scenario_lookup,
        ),
        args=grpo_args,
        train_dataset=dataset,
    )
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))
    return {
        "mode": "trained",
        "output_dir": str(config.output_dir),
        "resumed_from": resume_ckpt,
        "save_strategy": config.save_strategy,
        "save_steps": config.save_steps,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPOTrainer harness for IBM Granite 4.2 8B.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without GPU.")
    parser.add_argument("--model-name", type=str, default="ibm-granite/granite-4.2-8b-instruct")
    parser.add_argument("--num-generations", type=int, default=16)
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train_scenarios.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/granite-4.2-8b-mcp-rlvr"))
    parser.add_argument(
        "--save-steps",
        type=int,
        default=50,
        help="Save a checkpoint every N optimizer steps (50-100; default: 50).",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=4,
        help="Maximum rolling checkpoints to keep in output_dir (default: 4).",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=10,
        help="Log training metrics every N optimizer steps (default: 10).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Checkpoint path or 'latest' to auto-resume from output_dir.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for GRPO training harness."""
    args = _parse_args(argv)
    cfg = GRPOTrainingConfig(
        model_name=args.model_name,
        num_generations=args.num_generations,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    print(json.dumps(run_training(cfg, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
