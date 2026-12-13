"""Phase 3 SFT warmup harness targeting IBM Granite 4.2 8B prior to GRPO RLVR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import format_chat_prompt, format_tool_response
from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns


class SFTWarmupConfig(BaseModel):
    """Hyperparameters for supervised trajectory warmup on Colab H100 80 GB."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = "ibm-granite/granite-4.2-8b-instruct"
    max_seq_length: int = 8192
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    num_train_epochs: int = 1
    warmup_ratio: float = 0.05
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
    output_dir: Path = Path("outputs/granite-4.2-8b-sft-warmup")
    seed: int = 42


def build_sample_sft_messages(seed: int = 0) -> list[dict[str, str]]:
    """Build one verified multi-turn SFT conversation for CPU smoke validation."""
    env = MCPDataPrepEnv(max_turns=6)
    try:
        env.reset(seed)
        messages = format_chat_prompt(env.scenario.prompt)
        for turn_action in oracle_action_turns(env.oracle):
            messages.append({"role": "assistant", "content": turn_action})
            obs, reward, done, _ = env.step(turn_action)
            if not done:
                messages.append(
                    {"role": "tool", "content": format_tool_response(obs.get("tool_results", []))}
                )
        if reward != 1.0:
            raise RuntimeError(f"Sample SFT trajectory failed verification: reward={reward}")
        return messages
    finally:
        env.close()


def run_sft_warmup(config: SFTWarmupConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Validate configuration or execute Unsloth + TRL SFTTrainer warmup."""
    if dry_run:
        sample = build_sample_sft_messages(seed=0)
        return {
            "mode": "dry_run",
            "config": config.model_dump(mode="json"),
            "sample_message_count": len(sample),
            "sample_roles": [m["role"] for m in sample],
        }

    # Lazy GPU / TRL imports so CPU validation and pytest never require CUDA.
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        load_in_4bit=False,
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
    sft_args = SFTConfig(
        output_dir=str(config.output_dir),
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        bf16=config.bf16,
        max_length=config.max_seq_length,
        assistant_only_loss=True,
        seed=config.seed,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_args,
        train_dataset=dataset,
    )
    trainer.train()
    return {"mode": "trained", "output_dir": str(config.output_dir)}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT warmup harness for IBM Granite 4.2 8B.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without GPU.")
    parser.add_argument("--model-name", type=str, default="ibm-granite/granite-4.2-8b-instruct")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train_scenarios.jsonl"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/granite-4.2-8b-sft-warmup")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for SFT warmup."""
    args = _parse_args(argv)
    cfg = SFTWarmupConfig(
        model_name=args.model_name,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
    )
    print(json.dumps(run_sft_warmup(cfg, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
