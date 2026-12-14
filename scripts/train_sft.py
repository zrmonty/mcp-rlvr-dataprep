"""Phase 3 SFT warmup harness targeting IBM Granite 4.2 8B prior to GRPO RLVR."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import build_system_prompt, format_chat_prompt, format_tool_response
from mcp_rlvr.core.training_utils import (
    WallTimeGuard,
    build_filtered_hf_config,
    build_transformers_wall_time_callback,
    configure_tokenizer_for_training,
    ensure_assistant_generation_tags,
    from_pretrained_dtype_kwargs,
    is_peft_adapter_dir,
    prepare_messages_for_tokenizer,
    prepare_model_for_gradient_checkpointing,
    read_adapter_base_model,
    resolve_latest_checkpoint_dir,
    resolve_runtime_optimizer,
    resolve_sft_learning_rate,
    sync_model_pad_token_id,
)
from mcp_rlvr.domains.wealthtech.oracle import format_tool_call_block, oracle_action_turns

_THINK_BLOCK_RE = re.compile(r"(<think>.*?</think>)", re.DOTALL | re.IGNORECASE)


class SFTWarmupConfig(BaseModel):
    """Hyperparameters for supervised trajectory warmup on Colab H100 80 GB."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = "ibm-granite/granite-4.2-8b"
    training_mode: Literal["lora", "full"] = "lora"
    domain_pack: Literal["core_8", "ria_extended"] = "core_8"
    tool_call_format: Literal["auto", "xml", "granite"] = "granite"
    max_seq_length: int = 8192
    per_device_train_batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float | None = Field(default=None, gt=0.0)
    optim: str | None = None
    num_train_epochs: int = Field(default=2, ge=1)
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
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
    save_strategy: Literal["steps"] = "steps"
    save_steps: int = Field(default=50, ge=50, le=100)
    save_total_limit: int = Field(default=4, ge=1, le=20)
    save_safetensors: bool = True
    logging_steps: int = Field(default=10, ge=1, le=100)
    report_to: str = "none"
    resume_from_checkpoint: str | None = None
    max_wall_time_hours: float | None = Field(default=None, gt=0.0, le=168.0)
    use_unsloth: bool = True
    seed: int = 42


def resolve_resume_checkpoint(
    output_dir: Path,
    resume_from_checkpoint: str | None,
    *,
    must_exist: bool = True,
) -> str | None:
    """Resolve an explicit checkpoint path or 'latest' step checkpoint under output_dir."""
    return resolve_latest_checkpoint_dir(
        output_dir,
        resume_from_checkpoint,
        must_exist=must_exist,
    )


def reformat_sft_messages(
    messages: list[dict[str, str]],
    *,
    domain_pack: Literal["core_8", "ria_extended"],
    tool_call_format: Literal["auto", "xml", "granite"],
) -> list[dict[str, str]]:
    """Align SFT system prompt and assistant tool-call syntax with requested training flags."""
    sys_prompt = build_system_prompt(domain_pack=domain_pack, tool_call_format=tool_call_format)
    parser_env = MCPDataPrepEnv(max_turns=1, domain_pack=domain_pack)
    updated: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "")
        content = str(msg.get("content", ""))
        if role == "system":
            updated.append({**msg, "content": sys_prompt})
            continue
        if role == "assistant" and "<tool_call>" in content and "<final_report>" not in content:
            calls, parse_errors = parser_env._parse_tool_calls(content)
            if calls and not parse_errors:
                blocks = [
                    format_tool_call_block(tc, tool_call_format=tool_call_format) for tc in calls
                ]
                think_match = _THINK_BLOCK_RE.search(content)
                rendered = (
                    f"{think_match.group(1)}\n" + "\n".join(blocks)
                    if think_match is not None
                    else "\n".join(blocks)
                )
                updated.append({**msg, "content": rendered})
                continue
        updated.append(dict(msg))
    return updated


def build_sample_sft_messages(
    seed: int = 0,
    *,
    domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    tool_call_format: Literal["auto", "xml", "granite"] = "granite",
) -> list[dict[str, str]]:
    """Build one verified multi-turn SFT conversation for CPU smoke validation."""
    env = MCPDataPrepEnv(max_turns=6, domain_pack=domain_pack)
    try:
        env.reset(seed)
        messages = format_chat_prompt(
            env.scenario.prompt,
            domain_pack=domain_pack,
            tool_call_format=tool_call_format,
        )
        for turn_action in oracle_action_turns(env.oracle, tool_call_format=tool_call_format):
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
    resolved_lr = resolve_sft_learning_rate(
        config.learning_rate, training_mode=config.training_mode
    )
    if dry_run:
        resolved_optim = resolve_runtime_optimizer(
            config.optim, training_mode=config.training_mode, check_available=False
        )
        sample_seed = 20 if config.domain_pack == "ria_extended" else 0
        sample = build_sample_sft_messages(
            seed=sample_seed,
            domain_pack=config.domain_pack,
            tool_call_format=config.tool_call_format,
        )
        resolved_resume = resolve_resume_checkpoint(
            config.output_dir, config.resume_from_checkpoint, must_exist=False
        )
        return {
            "mode": "dry_run",
            "config": config.model_dump(mode="json"),
            "resolved_learning_rate": resolved_lr,
            "resolved_optim": resolved_optim,
            "resolved_resume_checkpoint": resolved_resume,
            "sample_message_count": len(sample),
            "sample_roles": [m["role"] for m in sample],
        }

    if not config.train_jsonl.is_file():
        raise FileNotFoundError(f"Training dataset not found: {config.train_jsonl}")

    resolved_optim = resolve_runtime_optimizer(
        config.optim, training_mode=config.training_mode, check_available=True
    )
    resume_ckpt = resolve_resume_checkpoint(
        config.output_dir, config.resume_from_checkpoint, must_exist=True
    )

    # Lazy GPU imports; import Unsloth BEFORE trl/transformers/peft so its patches take effect.
    import torch

    is_adapter = is_peft_adapter_dir(config.model_name)
    dtype = torch.bfloat16 if config.bf16 else torch.float32
    loaded_with_unsloth = False

    if config.training_mode == "lora" and config.use_unsloth:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=config.model_name,
                max_seq_length=config.max_seq_length,
                load_in_4bit=False,
            )
            if not is_adapter and not hasattr(model, "peft_config"):
                model = FastLanguageModel.get_peft_model(
                    model,
                    r=config.lora_r,
                    lora_alpha=config.lora_alpha,
                    target_modules=config.lora_target_modules,
                    use_gradient_checkpointing="unsloth",
                    random_state=config.seed,
                )
            else:
                for_training = getattr(FastLanguageModel, "for_training", None)
                if callable(for_training):
                    for_training(model)
            loaded_with_unsloth = True
        except (
            ImportError,
            NotImplementedError,
            ValueError,
            RuntimeError,
            KeyError,
            AttributeError,
            TypeError,
        ) as exc:
            print(
                json.dumps(
                    {
                        "event": "unsloth_fallback",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                ),
                flush=True,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            loaded_with_unsloth = False

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    if config.training_mode == "full":
        if is_adapter:
            raise ValueError(
                f"Cannot run --training-mode full on LoRA adapter directory '{config.model_name}'. "
                "Pass a base/merged model path or use --training-mode lora."
            )
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            **from_pretrained_dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype),
        )
        prepare_model_for_gradient_checkpointing(model, is_peft_base=False)
    elif not loaded_with_unsloth:
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if is_adapter:
            base_model_name = read_adapter_base_model(config.model_name)
            try:
                tokenizer = AutoTokenizer.from_pretrained(config.model_name)
            except (OSError, ValueError):
                tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                **from_pretrained_dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype),
            )
            prepare_model_for_gradient_checkpointing(base_model, is_peft_base=True)
            model = PeftModel.from_pretrained(
                base_model,
                config.model_name,
                is_trainable=True,
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(config.model_name)
            base_model = AutoModelForCausalLM.from_pretrained(
                config.model_name,
                **from_pretrained_dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype),
            )
            prepare_model_for_gradient_checkpointing(base_model, is_peft_base=True)
            lora_cfg = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                target_modules=config.lora_target_modules,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg)

    configure_tokenizer_for_training(
        tokenizer,
        padding_side="right",
        max_seq_length=config.max_seq_length,
    )
    sync_model_pad_token_id(model, tokenizer)
    has_gen_tags = ensure_assistant_generation_tags(tokenizer)
    if not has_gen_tags:
        print(
            json.dumps(
                {
                    "event": "assistant_only_loss_disabled",
                    "reason": "chat_template_missing_generation_tags",
                }
            ),
            flush=True,
        )

    dataset = load_dataset("json", data_files=str(config.train_jsonl), split="train")
    if "scenario" in dataset.column_names and len(dataset) > 0:
        first_sc = dataset[0].get("scenario")
        if isinstance(first_sc, dict):
            ds_pack = first_sc.get("domain_pack")
            if isinstance(ds_pack, str) and ds_pack != config.domain_pack:
                raise ValueError(
                    f"Dataset {config.train_jsonl} has domain_pack='{ds_pack}', "
                    f"which does not match --domain-pack '{config.domain_pack}'."
                )
    extra_cols = [c for c in dataset.column_names if c != "messages"]
    if extra_cols:
        dataset = dataset.remove_columns(extra_cols)
    domain_pack = config.domain_pack
    tool_call_format = config.tool_call_format
    dataset = dataset.map(
        lambda row: {
            "messages": reformat_sft_messages(
                row["messages"],
                domain_pack=domain_pack,
                tool_call_format=tool_call_format,
            )
        }
    )
    tpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tpl, str) and "<tool_response>" in tpl:
        dataset = dataset.map(
            lambda row: {"messages": prepare_messages_for_tokenizer(row["messages"], tokenizer)}
        )
    use_hf_gc = not loaded_with_unsloth
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(config.output_dir),
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": resolved_lr,
        "lr_scheduler_type": config.lr_scheduler_type,
        "num_train_epochs": config.num_train_epochs,
        "bf16": config.bf16,
        "optim": resolved_optim,
        "max_length": config.max_seq_length,
        "assistant_only_loss": has_gen_tags,
        "gradient_checkpointing": use_hf_gc,
        "activation_checkpointing": use_hf_gc,
        "save_strategy": config.save_strategy,
        "save_steps": config.save_steps,
        "save_total_limit": config.save_total_limit,
        "save_safetensors": config.save_safetensors,
        "logging_steps": config.logging_steps,
        "report_to": config.report_to,
        "seed": config.seed,
    }
    if use_hf_gc:
        sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        sft_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    sft_args = build_filtered_hf_config(SFTConfig, sft_kwargs, warmup_ratio=config.warmup_ratio)
    wall_guard = (
        WallTimeGuard(config.max_wall_time_hours)
        if config.max_wall_time_hours is not None
        else None
    )
    callbacks = [build_transformers_wall_time_callback(wall_guard)] if wall_guard else None
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_args,
        train_dataset=dataset,
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))
    return {
        "mode": "trained",
        "training_mode": config.training_mode,
        "domain_pack": config.domain_pack,
        "output_dir": str(config.output_dir),
        "resumed_from": resume_ckpt,
        "save_strategy": config.save_strategy,
        "save_steps": config.save_steps,
        "wound_down_for_wall_time": bool(wall_guard.triggered) if wall_guard else False,
        "wound_down_step": wall_guard.triggered_step if wall_guard else None,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT warmup harness for 4B-8B SLMs.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without GPU.")
    parser.add_argument("--model-name", type=str, default="ibm-granite/granite-4.2-8b")
    parser.add_argument("--training-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--domain-pack", choices=["core_8", "ria_extended"], default="core_8")
    parser.add_argument("--tool-call-format", choices=["auto", "xml", "granite"], default="granite")
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override LR (default: auto 1e-4 for LoRA, 2e-5 for full FT).",
    )
    parser.add_argument("--lr-scheduler-type", type=str, default="cosine")
    parser.add_argument("--num-train-epochs", type=int, default=2)
    parser.add_argument("--optim", type=str, default=None)
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train_scenarios.jsonl"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/granite-4.2-8b-sft-warmup")
    )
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
        "--report-to",
        type=str,
        default="none",
        help="Metric tracker backend ('none', 'wandb', 'tensorboard'; default: 'none').",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Checkpoint path or 'latest' to auto-resume from output_dir.",
    )
    parser.add_argument(
        "--max-wall-time-hours",
        type=float,
        default=None,
        help="Gracefully save a checkpoint and stop after N hours (e.g. 22.0 for Colab 24h limit).",
    )
    parser.add_argument(
        "--no-unsloth",
        action="store_true",
        help="Use native HuggingFace transformers + PEFT instead of Unsloth for LoRA.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for SFT warmup."""
    args = _parse_args(argv)
    cfg = SFTWarmupConfig(
        model_name=args.model_name,
        training_mode=args.training_mode,
        domain_pack=args.domain_pack,
        tool_call_format=args.tool_call_format,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        num_train_epochs=args.num_train_epochs,
        optim=args.optim,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        report_to=args.report_to,
        resume_from_checkpoint=args.resume_from_checkpoint,
        max_wall_time_hours=args.max_wall_time_hours,
        use_unsloth=not args.no_unsloth,
    )
    print(json.dumps(run_sft_warmup(cfg, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
