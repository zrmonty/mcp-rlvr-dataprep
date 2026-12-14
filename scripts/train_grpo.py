"""Phase 3 multi-turn TRL GRPOTrainer + Unsloth H100 harness targeting IBM Granite 4.2 8B."""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mcp_rlvr.core.env import MCPDataPrepEnv
from mcp_rlvr.core.prompts import build_system_prompt, format_chat_prompt, format_tool_response
from mcp_rlvr.core.schemas import ScenarioSpec
from mcp_rlvr.core.training_utils import (
    WallTimeGuard,
    apply_chat_template_compat,
    build_filtered_hf_config,
    build_transformers_wall_time_callback,
    configure_tokenizer_for_training,
    decode_generation_preserving_tags,
    from_pretrained_dtype_kwargs,
    inference_mode_for_generation,
    is_peft_adapter_dir,
    prepare_messages_for_tokenizer,
    prepare_model_for_gradient_checkpointing,
    read_adapter_base_model,
    resolve_latest_checkpoint_dir,
    resolve_model_device,
    resolve_runtime_optimizer,
    sync_model_pad_token_id,
    verify_trl_grpo_rollout_support,
)


class GRPOTrainingConfig(BaseModel):
    """Hyperparameters for multi-turn GRPO/DAPO RLVR training on Colab H100 80 GB."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = "ibm-granite/granite-4.2-8b"
    training_mode: Literal["lora", "full"] = "lora"
    domain_pack: Literal["core_8", "ria_extended"] = "core_8"
    tool_call_format: Literal["auto", "xml", "granite"] = "granite"
    num_generations: int = Field(default=16, ge=2, le=64)
    max_turns: int = Field(default=6, ge=1, le=12)
    rollout_batch_size: int = Field(default=4, ge=1, le=128)
    rollout_temperature: float = Field(default=1.0, gt=0.0, le=2.0)
    rollout_top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    rollout_max_new_tokens: int = Field(default=2048, ge=64, le=8192)
    reasoning_effort: Literal["full", "low"] = "full"
    use_unsloth: bool = True
    max_seq_length: int = 8192
    max_prompt_length: int = 2048
    max_completion_length: int = 4096
    per_device_train_batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    learning_rate: float = 5e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    beta: float = Field(default=0.02, ge=0.0, le=1.0)
    epsilon: float = Field(default=0.2, gt=0.0, le=1.0)
    epsilon_high: float = Field(default=0.28, gt=0.0, le=1.0)
    mask_truncated_completions: bool = True
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    optim: str | None = None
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
    report_to: str = "none"
    resume_from_checkpoint: str | None = None
    max_wall_time_hours: float | None = Field(default=None, gt=0.0, le=168.0)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_generation_batch_divisibility(self) -> GRPOTrainingConfig:
        eff_batch = self.per_device_train_batch_size * self.gradient_accumulation_steps
        if eff_batch % self.num_generations != 0:
            raise ValueError(
                f"per_device_train_batch_size ({self.per_device_train_batch_size}) * "
                f"gradient_accumulation_steps ({self.gradient_accumulation_steps}) = {eff_batch} "
                f"must be divisible by num_generations ({self.num_generations})."
            )
        return self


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


def resolve_effective_grpo_beta(
    requested_beta: float,
    *,
    is_peft_adapter: bool,
    training_mode: Literal["lora", "full"],
    emit_warning: bool = True,
) -> float:
    """Disable KL penalty when resuming GRPO directly on an unmerged PEFT SFT adapter.

    TRL ``GRPOTrainer`` computes KL logprobs on PEFT models via ``model.disable_adapter()``,
    which reverts all the way back to the pre-SFT base model instead of the SFT warmup
    policy. For LoRA-on-SFT runs, forcing ``beta=0.0`` (DAPO standard) prevents pulling
    the policy backward away from SFT; merge SFT weights first if SFT-anchored KL is desired.
    """
    if training_mode == "lora" and is_peft_adapter and requested_beta > 0.0:
        if emit_warning:
            print(
                json.dumps(
                    {
                        "event": "grpo_peft_sft_kl_disabled",
                        "requested_beta": float(requested_beta),
                        "effective_beta": 0.0,
                        "reason": "trl_disable_adapter_reverts_to_pre_sft_base",
                    }
                ),
                flush=True,
            )
        return 0.0
    return float(requested_beta)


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

    def __init__(
        self,
        max_turns: int = 6,
        domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    ) -> None:
        self.max_turns = max_turns
        self.domain_pack = domain_pack

    def run_episode(
        self,
        generate_fn: Callable[[list[dict[str, str]]], str],
        *,
        seed: int | None = None,
        scenario: ScenarioSpec | None = None,
        tool_call_format: Literal["auto", "xml", "granite"] = "auto",
    ) -> MultiTurnRolloutResult:
        """Execute one full multi-turn episode with assistant-only loss masking."""
        active_pack = scenario.domain_pack if scenario is not None else self.domain_pack
        env = MCPDataPrepEnv(max_turns=self.max_turns, domain_pack=active_pack)
        try:
            env.reset(scenario if scenario is not None else (seed or 0))
            messages = format_chat_prompt(
                env.scenario.prompt,
                domain_pack=active_pack,
                tool_call_format=tool_call_format,
            )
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
    domain_pack: Literal["core_8", "ria_extended"] = "core_8",
) -> float:
    """Score a single-turn completion string against MCPDataPrepEnv."""
    active_pack = scenario.domain_pack if scenario is not None else domain_pack
    env = MCPDataPrepEnv(max_turns=max_turns, domain_pack=active_pack)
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
_CHATML_USER_BLOCK_RE = re.compile(r"<\|im_start\|>user\n(.*?)(?:<\|im_end\|>|\Z)", re.DOTALL)


def load_scenario_lookup(jsonl_path: Path) -> dict[str, ScenarioSpec]:
    """Load unique prompt -> first ScenarioSpec lookup table from JSONL dataset."""
    lookup: dict[str, ScenarioSpec] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sc = ScenarioSpec.model_validate(row["scenario"])
            lookup.setdefault(sc.prompt, sc)
    return lookup


def load_scenario_pool(jsonl_path: Path) -> dict[str, list[ScenarioSpec]]:
    """Load prompt -> ordered list of all ScenarioSpecs sharing that prompt."""
    pool: dict[str, list[ScenarioSpec]] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sc = ScenarioSpec.model_validate(row["scenario"])
            pool.setdefault(sc.prompt, []).append(sc)
    return pool


def _extract_user_prompt_text(prompt_msgs: Any) -> str:
    if isinstance(prompt_msgs, list):
        for msg in reversed(prompt_msgs):
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
        for msg in reversed(prompt_msgs):
            if isinstance(msg, dict) and "content" in msg:
                return str(msg["content"])
    if isinstance(prompt_msgs, str) and "<|im_start|>user\n" in prompt_msgs:
        matches = _CHATML_USER_BLOCK_RE.findall(prompt_msgs)
        if matches:
            return matches[-1].strip()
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


def _to_int_list(seq_row: Any) -> list[int]:
    if isinstance(seq_row, Mapping) and "input_ids" in seq_row:
        seq_row = seq_row["input_ids"]
    if hasattr(seq_row, "tolist"):
        return [int(x) for x in seq_row.tolist()]
    return [int(x) for x in seq_row]


def _extract_token_logprob_from_row(logits_row: Any, tok_id: int) -> float:
    """Compute exact log-softmax probability of ``tok_id`` without importing torch unless tensor."""
    if hasattr(logits_row, "dim") and hasattr(logits_row, "log_softmax"):
        lp = logits_row.float().log_softmax(dim=-1)[tok_id]
        return float(lp.item())
    if hasattr(logits_row, "tolist"):
        vals = [float(x) for x in logits_row.tolist()]
    else:
        vals = [float(x) for x in logits_row]
    max_v = max(vals)
    exp_sum = sum(math.exp(v - max_v) for v in vals)
    return (vals[tok_id] - max_v) - math.log(exp_sum)


def _trim_gen_ids_and_logprobs(
    raw_gen: list[int],
    raw_lps: list[float] | None,
    *,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> tuple[list[int], list[float]]:
    """Trim generated IDs (and optional paired logprobs) at first EOS (inclusive) or PAD."""
    gen_ids: list[int] = []
    lps: list[float] = []
    for idx, tok in enumerate(raw_gen):
        if pad_token_id is not None and pad_token_id != eos_token_id and tok == pad_token_id:
            if not gen_ids:
                continue
            break
        gen_ids.append(int(tok))
        if raw_lps is not None and idx < len(raw_lps):
            lps.append(float(raw_lps[idx]))
        else:
            lps.append(0.0)
        if eos_token_id is not None and tok == eos_token_id:
            break
    return gen_ids, lps


def _extract_token_ids_and_logprobs(
    sequence_row: Any,
    prompt_len: int,
    scores: Any,
    row_idx: int,
    *,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> tuple[list[int], list[float]]:
    """Slice generated token IDs after ``prompt_len`` and pair with real step logprobs."""
    raw_gen = _to_int_list(sequence_row)[prompt_len:]
    gen_ids, _ = _trim_gen_ids_and_logprobs(
        raw_gen,
        None,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )

    if scores is None or len(scores) == 0:
        return gen_ids, [0.0] * len(gen_ids)

    n_steps = min(len(gen_ids), len(scores))
    gen_ids = gen_ids[:n_steps]
    lps = [
        _extract_token_logprob_from_row(scores[step][row_idx], gen_ids[step])
        for step in range(n_steps)
    ]
    return gen_ids, lps


def _extract_batch_ids_and_logprobs(
    sequences: Any,
    prompt_len: int,
    scores: Any,
    batch_size: int,
    *,
    torch_mod: Any = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> list[tuple[list[int], list[float]]]:
    """Vectorized GPU batch logprob extraction with safe fallback for non-tensor mocks."""
    tensor_cls = getattr(torch_mod, "Tensor", None)
    if (
        isinstance(tensor_cls, type)
        and scores is not None
        and len(scores) > 0
        and isinstance(sequences, tensor_cls)
        and isinstance(scores[0], tensor_cls)
    ):
        gen_tensor = sequences[:, prompt_len:]
        n_steps = min(int(gen_tensor.shape[1]), len(scores))
        if n_steps > 0:
            step_lp_cols = [
                scores[step]
                .float()
                .log_softmax(dim=-1)
                .gather(1, gen_tensor[:, step : step + 1])
                .squeeze(1)
                for step in range(n_steps)
            ]
            lp_rows: list[list[float]] = torch_mod.stack(step_lp_cols, dim=1).cpu().tolist()
            del step_lp_cols
        else:
            lp_rows = [[] for _ in range(batch_size)]
        gen_rows: list[list[int]] = gen_tensor[:, :n_steps].cpu().tolist()
        del gen_tensor
        return [
            _trim_gen_ids_and_logprobs(
                gen_rows[row_idx],
                lp_rows[row_idx],
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
            for row_idx in range(batch_size)
        ]

    return [
        _extract_token_ids_and_logprobs(
            sequences[row_idx],
            prompt_len,
            scores,
            row_idx,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        for row_idx in range(batch_size)
    ]


def _compute_batch_logprobs_via_forward(
    model: Any,
    sequences: Any,
    prompt_mask: Any,
    prompt_len: int,
    *,
    temperature: float,
    torch_mod: Any,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    chunk_size: int = 256,
) -> list[tuple[list[int], list[float]]]:
    """Compute exact unwarped policy logprobs via one chunked no-grad forward pass.

    Avoids holding a ``(max_new_tokens, batch, vocab)`` fp32 ``scores`` tuple in GPU VRAM
    and avoids ``TopPLogitsWarper`` ``-inf`` distortion on sampled logprobs.
    """
    batch_size = int(sequences.shape[0])
    gen_tensor = sequences[:, prompt_len:]
    gen_len = int(gen_tensor.shape[1])
    if gen_len == 0:
        return [([], []) for _ in range(batch_size)]

    if pad_token_id is not None and pad_token_id != eos_token_id:
        gen_mask = (gen_tensor != int(pad_token_id)).to(prompt_mask.dtype)
    else:
        gen_mask = torch_mod.ones(
            (batch_size, gen_len), dtype=prompt_mask.dtype, device=sequences.device
        )
    full_mask = torch_mod.cat([prompt_mask, gen_mask], dim=1)

    fwd_out = model(input_ids=sequences, attention_mask=full_mask, use_cache=False)
    logits = fwd_out.logits
    inv_temp = 1.0 / float(temperature)
    lp_chunks: list[Any] = []
    for start in range(0, gen_len, chunk_size):
        end = min(gen_len, start + chunk_size)
        chunk_logits = logits[:, prompt_len - 1 + start : prompt_len - 1 + end, :].float()
        if inv_temp != 1.0:
            chunk_logits = chunk_logits * inv_temp
        chunk_targets = gen_tensor[:, start:end]
        chunk_nll = torch_mod.nn.functional.cross_entropy(
            chunk_logits.reshape(-1, chunk_logits.shape[-1]),
            chunk_targets.reshape(-1),
            reduction="none",
        ).view(batch_size, end - start)
        lp_chunks.append((-chunk_nll).cpu())
        del chunk_logits, chunk_nll

    lp_rows: list[list[float]] = torch_mod.cat(lp_chunks, dim=1).tolist()
    gen_rows: list[list[int]] = gen_tensor.cpu().tolist()
    del fwd_out, logits, full_mask, gen_mask, gen_tensor, lp_chunks
    return [
        _trim_gen_ids_and_logprobs(
            gen_rows[row_idx],
            lp_rows[row_idx],
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        for row_idx in range(batch_size)
    ]


def _supports_batched_scored_generate(model: Any, tokenizer: Any) -> bool:
    try:
        sig = inspect.signature(model.generate)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    has_scores = "output_scores" in params or has_var_kw
    has_mask = "attention_mask" in params or has_var_kw
    return bool(has_scores and has_mask and hasattr(tokenizer, "pad_token_id"))


def _generate_turn_batch(
    model: Any,
    tokenizer: Any,
    message_batches: list[list[dict[str, str]]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    reasoning_effort: Literal["full", "low"] = "full",
    token_id_batches: list[list[int]] | None = None,
) -> list[tuple[str, list[int] | None, list[float] | None]]:
    """Generate one synchronized turn for a batch of active multi-turn conversations."""
    try:
        import torch

        no_grad_ctx: Any = torch.no_grad()
    except ImportError:
        torch = None  # type: ignore[assignment]
        no_grad_ctx = contextlib.nullcontext()

    with inference_mode_for_generation(model), no_grad_ctx:
        if _supports_batched_scored_generate(model, tokenizer):
            if token_id_batches is not None:
                tok_lists: list[list[int]] = [list(t) for t in token_id_batches]
            else:
                tok_lists = [
                    _to_int_list(
                        apply_chat_template_compat(
                            tokenizer,
                            msgs,
                            tokenize=True,
                            add_generation_prompt=True,
                            reasoning_effort=reasoning_effort,
                            truncate_history_thinking=False,
                        )
                    )
                    for msgs in message_batches
                ]
            max_len = max(len(t) for t in tok_lists)
            eos_id = getattr(tokenizer, "eos_token_id", None)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = eos_id if eos_id is not None else 0

            padded_ids: list[list[int]] = []
            attn_masks: list[list[int]] = []
            for t in tok_lists:
                pad_cnt = max_len - len(t)
                padded_ids.append([int(pad_id)] * pad_cnt + t)
                attn_masks.append([0] * pad_cnt + [1] * len(t))

            if torch is not None and hasattr(torch, "tensor"):
                device = resolve_model_device(model)
                input_tensor: Any = torch.tensor(padded_ids, dtype=torch.long, device=device)
                mask_tensor: Any = torch.tensor(attn_masks, dtype=torch.long, device=device)
            else:
                input_tensor = padded_ids
                mask_tensor = attn_masks

            nn_module_cls = getattr(getattr(torch, "nn", None), "Module", None)
            use_forward_logprobs = bool(
                torch is not None
                and isinstance(nn_module_cls, type)
                and isinstance(model, nn_module_cls)
                and hasattr(input_tensor, "shape")
            )

            gen_params = inspect.signature(model.generate).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_params.values())
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_tensor,
                "attention_mask": mask_tensor,
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": temperature,
                "pad_token_id": int(pad_id),
                "output_scores": not use_forward_logprobs,
                "return_dict_in_generate": True,
            }
            if "use_cache" in gen_params or has_var_kw:
                gen_kwargs["use_cache"] = True
            if "top_p" in gen_params or has_var_kw:
                gen_kwargs["top_p"] = top_p

            gen_out = model.generate(**gen_kwargs)
            sequences = getattr(gen_out, "sequences", gen_out)

            if use_forward_logprobs:
                extracted = _compute_batch_logprobs_via_forward(
                    model,
                    sequences,
                    mask_tensor,
                    max_len,
                    temperature=temperature,
                    torch_mod=torch,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )
                has_scores = True
                del sequences, gen_out
            else:
                scores = getattr(gen_out, "scores", None)
                has_scores = scores is not None
                extracted = _extract_batch_ids_and_logprobs(
                    sequences,
                    max_len,
                    scores,
                    len(message_batches),
                    torch_mod=torch,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )
                del scores, sequences, gen_out

            results: list[tuple[str, list[int] | None, list[float] | None]] = []
            for gen_ids, lps in extracted:
                reply = decode_generation_preserving_tags(tokenizer, gen_ids)
                results.append(
                    (
                        reply,
                        gen_ids if has_scores else None,
                        lps if has_scores else None,
                    )
                )
            return results

        # Fallback supporting lightweight CPU mocks and non-torch test harnesses
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        sig = inspect.signature(model.generate)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        wants_scores = "output_scores" in params or has_var_kw
        wants_use_cache = "use_cache" in params or has_var_kw
        wants_top_p = "top_p" in params or has_var_kw
        wants_mask = "attention_mask" in params or has_var_kw
        wants_pad = "pad_token_id" in params or has_var_kw
        fallback_device = resolve_model_device(model)

        fallback_results: list[tuple[str, list[int] | None, list[float] | None]] = []
        for msgs in message_batches:
            input_ids = apply_chat_template_compat(
                tokenizer,
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                reasoning_effort=reasoning_effort,
                truncate_history_thinking=False,
            ).to(fallback_device)
            prompt_len = int(input_ids.shape[1])
            gen_kwargs = {
                "input_ids": input_ids,
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": temperature,
            }
            if torch is not None and wants_mask and hasattr(input_ids, "shape"):
                gen_kwargs["attention_mask"] = torch.ones_like(input_ids)
            if pad_id is not None and wants_pad:
                gen_kwargs["pad_token_id"] = int(pad_id)
            if wants_scores:
                gen_kwargs["output_scores"] = True
                gen_kwargs["return_dict_in_generate"] = True
            if wants_use_cache:
                gen_kwargs["use_cache"] = True
            if wants_top_p:
                gen_kwargs["top_p"] = top_p
            gen_out = model.generate(**gen_kwargs)
            sequences = getattr(gen_out, "sequences", gen_out)
            scores = getattr(gen_out, "scores", None)
            if scores is not None:
                gen_ids, lps = _extract_token_ids_and_logprobs(
                    sequences[0],
                    prompt_len,
                    scores,
                    0,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )
                del scores, sequences, gen_out
                reply = decode_generation_preserving_tags(tokenizer, gen_ids)
                fallback_results.append((reply, gen_ids, lps))
            else:
                new_tokens = sequences[0, prompt_len:]
                del scores, sequences, gen_out
                reply = decode_generation_preserving_tags(tokenizer, new_tokens)
                fallback_results.append((reply, None, None))
        return fallback_results


def build_trl_rollout_func(
    tokenizer: Any,
    *,
    max_turns: int = 6,
    max_new_tokens_per_turn: int = 2048,
    max_completion_length: int = 4096,
    temperature: float = 1.0,
    top_p: float = 0.95,
    rollout_batch_size: int = 4,
    domain_pack: Literal["core_8", "ria_extended"] = "core_8",
    tool_call_format: Literal["auto", "xml", "granite"] = "auto",
    reasoning_effort: Literal["full", "low"] = "full",
    scenario_lookup: dict[str, ScenarioSpec] | None = None,
    scenario_pool: dict[str, list[ScenarioSpec]] | None = None,
) -> Callable[[list[Any], Any], dict[str, Any]]:
    """Build a batched, turn-synchronized TRL GRPOTrainer ``rollout_func`` with real logprobs."""
    pool_cursors: dict[str, int] = {}

    def _rollout_func(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        prompt_ids_all: list[list[int]] = []
        completion_ids_all: list[list[int]] = []
        completion_masks_all: list[list[int]] = []
        logprobs_all: list[list[float]] = []
        rewards_all: list[float] = []

        raw_model = trainer.model
        accelerator = getattr(trainer, "accelerator", None)
        unwrap_fn = getattr(accelerator, "unwrap_model", None)
        model = unwrap_fn(raw_model) if callable(unwrap_fn) else raw_model
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        fallback_tok = int(eos_id if eos_id is not None else (pad_id if pad_id is not None else 0))
        step_size = max(1, rollout_batch_size)

        # Resolve per-prompt (seed, scenario) before chunking so contiguous GRPO groups (size G)
        # evaluate against the exact same world while duplicate prompts cycle across distinct seeds.
        user_texts = [_extract_user_prompt_text(p) for p in prompts]
        raw_num_gens = getattr(getattr(trainer, "args", None), "num_generations", None)
        group_cap = int(raw_num_gens) if isinstance(raw_num_gens, int) and raw_num_gens > 0 else 0
        resolved_pairs: list[tuple[int, ScenarioSpec | None]] = []
        idx = 0
        while idx < len(user_texts):
            u_text = user_texts[idx]
            run_end = idx + 1
            while run_end < len(user_texts) and user_texts[run_end] == u_text:
                if group_cap > 0 and (run_end - idx) >= group_cap:
                    break
                run_end += 1
            if scenario_pool is not None and u_text in scenario_pool and scenario_pool[u_text]:
                pool = scenario_pool[u_text]
                cursor = pool_cursors.get(u_text, 0) % len(pool)
                pool_cursors[u_text] = (cursor + 1) % len(pool)
                chosen_sc = pool[cursor]
                for _ in range(idx, run_end):
                    resolved_pairs.append((chosen_sc.seed, chosen_sc))
            else:
                for pos in range(idx, run_end):
                    resolved_pairs.append(
                        _resolve_scenario_for_prompt(
                            u_text,
                            fallback_seed=pos,
                            scenario_lookup=scenario_lookup,
                        )
                    )
            idx = run_end

        for chunk_start in range(0, len(prompts), step_size):
            chunk = prompts[chunk_start : chunk_start + step_size]
            envs: list[MCPDataPrepEnv] = []
            try:
                states: list[dict[str, Any]] = []
                for local_idx, _prompt_msgs in enumerate(chunk):
                    global_idx = chunk_start + local_idx
                    resolved_seed, resolved_sc = resolved_pairs[global_idx]
                    active_pack = (
                        resolved_sc.domain_pack if resolved_sc is not None else domain_pack
                    )
                    env = MCPDataPrepEnv(max_turns=max_turns, domain_pack=active_pack)
                    envs.append(env)
                    env.reset(resolved_sc if resolved_sc is not None else resolved_seed)
                    chat_prompt = format_chat_prompt(
                        env.scenario.prompt,
                        domain_pack=active_pack,
                        tool_call_format=tool_call_format,
                    )
                    p_ids = _to_int_list(
                        apply_chat_template_compat(
                            tokenizer,
                            chat_prompt,
                            tokenize=True,
                            add_generation_prompt=True,
                            reasoning_effort=reasoning_effort,
                        )
                    )
                    states.append(
                        {
                            "env": env,
                            "messages": list(chat_prompt),
                            "prompt_ids": p_ids,
                            "comp_ids": [],
                            "comp_mask": [],
                            "logprobs": [],
                            "done": False,
                            "reward": 0.0,
                        }
                    )

                has_chat_template = isinstance(getattr(tokenizer, "chat_template", None), str)
                while any(not st["done"] for st in states):
                    active_states = [st for st in states if not st["done"]]
                    max_remaining = max(
                        1,
                        max(max_completion_length - len(st["comp_ids"]) for st in active_states),
                    )
                    gen_batch = _generate_turn_batch(
                        model,
                        tokenizer,
                        [st["messages"] for st in active_states],
                        max_new_tokens=min(max_new_tokens_per_turn, max_remaining),
                        temperature=temperature,
                        top_p=top_p,
                        reasoning_effort=reasoning_effort,
                        token_id_batches=(
                            [st["prompt_ids"] + st["comp_ids"] for st in active_states]
                            if has_chat_template
                            else None
                        ),
                    )
                    for st, (reply_text, tok_ids, tok_lps) in zip(
                        active_states, gen_batch, strict=True
                    ):
                        st["messages"].append({"role": "assistant", "content": reply_text})
                        if tok_ids is not None and tok_lps is not None:
                            asst_toks = tok_ids
                            asst_lps = tok_lps
                        else:
                            asst_toks = _to_int_list(
                                tokenizer.encode(reply_text, add_special_tokens=False)
                            )
                            asst_lps = [0.0] * len(asst_toks)
                        st["comp_ids"].extend(asst_toks)
                        st["comp_mask"].extend([1] * len(asst_toks))
                        st["logprobs"].extend(asst_lps)

                        obs, reward, done, _ = st["env"].step(reply_text)
                        if done:
                            st["reward"] = float(reward)
                            st["done"] = True
                            continue
                        if len(st["comp_ids"]) >= max_completion_length:
                            st["reward"] = -1.0
                            st["done"] = True
                            continue
                        st["reward"] = float(reward)

                        tool_msg = format_tool_response(obs.get("tool_results", []))
                        prev_ids = st["prompt_ids"] + st["comp_ids"]
                        st["messages"].append({"role": "tool", "content": tool_msg})
                        next_full_ids = _to_int_list(
                            apply_chat_template_compat(
                                tokenizer,
                                st["messages"],
                                tokenize=True,
                                add_generation_prompt=True,
                                reasoning_effort=reasoning_effort,
                                truncate_history_thinking=False,
                            )
                        )
                        if (
                            len(next_full_ids) > len(prev_ids)
                            and next_full_ids[: len(prev_ids)] == prev_ids
                        ):
                            tool_toks = next_full_ids[len(prev_ids) :]
                        else:
                            tpl = getattr(tokenizer, "chat_template", None)
                            if (
                                isinstance(tpl, str)
                                and "<|im_start|>" in tpl
                                and "<tool_response>" in tpl
                            ):
                                clean_tool = prepare_messages_for_tokenizer(
                                    [{"role": "tool", "content": tool_msg}], tokenizer
                                )[0]["content"]
                                needs_end = eos_id is not None and (
                                    not asst_toks or asst_toks[-1] != eos_id
                                )
                                prefix_end = "<|im_end|>" if needs_end else ""
                                tool_seg = (
                                    f"{prefix_end}\n<|im_start|>user\n<tool_response>\n"
                                    f"{clean_tool}\n"
                                    "</tool_response>\n<|im_end|>\n<|im_start|>assistant\n"
                                    "<think>\n"
                                )
                            else:
                                tool_seg = f"\n{tool_msg}\n"
                            tool_toks = _to_int_list(
                                tokenizer.encode(tool_seg, add_special_tokens=False)
                            )
                        st["comp_ids"].extend(tool_toks)
                        st["comp_mask"].extend([0] * len(tool_toks))
                        st["logprobs"].extend([0.0] * len(tool_toks))
                        if len(st["comp_ids"]) >= max_completion_length:
                            st["reward"] = -1.0
                            st["done"] = True

                for st in states:
                    comp_ids = st["comp_ids"][:max_completion_length]
                    comp_mask = st["comp_mask"][:max_completion_length]
                    comp_lps = st["logprobs"][:max_completion_length]
                    if not comp_ids:
                        comp_ids = [fallback_tok]
                        comp_mask = [0]
                        comp_lps = [0.0]
                    prompt_ids_all.append(st["prompt_ids"])
                    completion_ids_all.append(comp_ids)
                    completion_masks_all.append(comp_mask)
                    logprobs_all.append(comp_lps)
                    rewards_all.append(st["reward"])
            finally:
                for env in envs:
                    env.close()

        return {
            "prompt_ids": prompt_ids_all,
            "completion_ids": completion_ids_all,
            "env_mask": completion_masks_all,
            "completion_mask": completion_masks_all,
            "logprobs": logprobs_all,
            "rewards": rewards_all,
        }

    return _rollout_func


def run_training(config: GRPOTrainingConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Validate configuration or launch TRL GRPOTrainer + Unsloth training."""
    sys_prompt = build_system_prompt(
        domain_pack=config.domain_pack, tool_call_format=config.tool_call_format
    )
    if dry_run:
        from mcp_rlvr.domains.wealthtech.oracle import oracle_action_turns, solve_world
        from mcp_rlvr.domains.wealthtech.world import build_world

        smoke_seed = 20 if config.domain_pack == "ria_extended" else 0
        bundle = build_world(smoke_seed, domain_pack=config.domain_pack)
        try:
            turns = oracle_action_turns(
                solve_world(bundle),
                tool_call_format=config.tool_call_format,
            )
            smoke_scenario = bundle.scenario
        finally:
            bundle.close()

        turn_iter = iter(turns)
        runner = MultiTurnRolloutRunner(max_turns=config.max_turns, domain_pack=config.domain_pack)
        rollout = runner.run_episode(
            lambda _msgs: next(turn_iter),
            scenario=smoke_scenario,
            tool_call_format=config.tool_call_format,
        )
        mask_values = {m for _, m in rollout.segments}
        resolved_resume = resolve_resume_checkpoint(
            config.output_dir, config.resume_from_checkpoint, must_exist=False
        )
        resolved_optim = resolve_runtime_optimizer(
            config.optim, training_mode=config.training_mode, check_available=False
        )
        effective_beta = resolve_effective_grpo_beta(
            config.beta,
            is_peft_adapter=is_peft_adapter_dir(config.model_name),
            training_mode=config.training_mode,
            emit_warning=False,
        )
        return {
            "mode": "dry_run",
            "config": config.model_dump(mode="json"),
            "resolved_optim": resolved_optim,
            "effective_beta": effective_beta,
            "resolved_resume_checkpoint": resolved_resume,
            "system_prompt_chars": len(sys_prompt),
            "smoke_reward": rollout.reward,
            "smoke_turns": rollout.turns_used,
            "loss_mask_values": sorted(mask_values),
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
                fast_inference=False,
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
    from trl import GRPOConfig, GRPOTrainer

    verify_trl_grpo_rollout_support(GRPOTrainer)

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
        padding_side="left",
        max_seq_length=config.max_seq_length,
    )
    sync_model_pad_token_id(model, tokenizer)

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
    keep_cols = {"prompt", "seed", "scenario"}
    extra_cols = [c for c in dataset.column_names if c not in keep_cols]
    if extra_cols:
        dataset = dataset.remove_columns(extra_cols)
    scenario_pool = load_scenario_pool(config.train_jsonl) if config.train_jsonl.exists() else None
    effective_beta = resolve_effective_grpo_beta(
        config.beta,
        is_peft_adapter=is_adapter,
        training_mode=config.training_mode,
        emit_warning=True,
    )
    use_hf_gc = not loaded_with_unsloth
    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(config.output_dir),
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": config.lr_scheduler_type,
        "beta": effective_beta,
        "epsilon": config.epsilon,
        "epsilon_high": config.epsilon_high,
        "mask_truncated_completions": config.mask_truncated_completions,
        "max_grad_norm": config.max_grad_norm,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "num_generations": config.num_generations,
        "max_prompt_length": config.max_prompt_length,
        "max_completion_length": config.max_completion_length,
        "temperature": config.rollout_temperature,
        "top_p": config.rollout_top_p,
        "num_train_epochs": config.num_train_epochs,
        "bf16": config.bf16,
        "optim": resolved_optim,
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
        grpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        grpo_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    grpo_args = build_filtered_hf_config(GRPOConfig, grpo_kwargs, warmup_ratio=config.warmup_ratio)
    wall_guard = (
        WallTimeGuard(config.max_wall_time_hours)
        if config.max_wall_time_hours is not None
        else None
    )
    callbacks = [build_transformers_wall_time_callback(wall_guard)] if wall_guard else None
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[rlvr_reward_func],
        rollout_func=build_trl_rollout_func(
            tokenizer,
            max_turns=config.max_turns,
            max_new_tokens_per_turn=config.rollout_max_new_tokens,
            max_completion_length=config.max_completion_length,
            temperature=config.rollout_temperature,
            top_p=config.rollout_top_p,
            rollout_batch_size=config.rollout_batch_size,
            domain_pack=config.domain_pack,
            tool_call_format=config.tool_call_format,
            reasoning_effort=config.reasoning_effort,
            scenario_pool=scenario_pool,
        ),
        args=grpo_args,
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
    parser = argparse.ArgumentParser(description="GRPOTrainer harness for 4B-8B SLMs.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without GPU.")
    parser.add_argument("--model-name", type=str, default="ibm-granite/granite-4.2-8b")
    parser.add_argument("--training-mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--domain-pack", choices=["core_8", "ria_extended"], default="core_8")
    parser.add_argument("--tool-call-format", choices=["auto", "xml", "granite"], default="granite")
    parser.add_argument("--num-generations", type=int, default=16)
    parser.add_argument("--rollout-batch-size", type=int, default=4)
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-top-p", type=float, default=0.95)
    parser.add_argument("--rollout-max-new-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=["full", "low"], default="full")
    parser.add_argument(
        "--no-unsloth",
        action="store_true",
        help="Use native HuggingFace transformers + PEFT instead of Unsloth for LoRA.",
    )
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--lr-scheduler-type", type=str, default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--epsilon-high", type=float, default=0.28)
    parser.add_argument(
        "--no-mask-truncated-completions",
        action="store_true",
        help="Disable masking of truncated completions (default: masked).",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--optim", type=str, default=None)
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train_scenarios.jsonl"))
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/eval_scenarios.jsonl"))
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for GRPO training harness."""
    args = _parse_args(argv)
    cfg = GRPOTrainingConfig(
        model_name=args.model_name,
        training_mode=args.training_mode,
        domain_pack=args.domain_pack,
        tool_call_format=args.tool_call_format,
        num_generations=args.num_generations,
        rollout_batch_size=args.rollout_batch_size,
        rollout_temperature=args.rollout_temperature,
        rollout_top_p=args.rollout_top_p,
        rollout_max_new_tokens=args.rollout_max_new_tokens,
        reasoning_effort=args.reasoning_effort,
        use_unsloth=not args.no_unsloth,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        beta=args.beta,
        epsilon=args.epsilon,
        epsilon_high=args.epsilon_high,
        mask_truncated_completions=not args.no_mask_truncated_completions,
        max_grad_norm=args.max_grad_norm,
        num_train_epochs=args.num_train_epochs,
        optim=args.optim,
        train_jsonl=args.train_jsonl,
        eval_jsonl=args.eval_jsonl,
        output_dir=args.output_dir,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        report_to=args.report_to,
        resume_from_checkpoint=args.resume_from_checkpoint,
        max_wall_time_hours=args.max_wall_time_hours,
    )
    print(json.dumps(run_training(cfg, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
