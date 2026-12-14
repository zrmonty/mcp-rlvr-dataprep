"""Shared training runtime helpers (graceful wall-time wind-down for 24h Colab limits)."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import inspect
import json
import re
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

_GEN_TAG_RE = re.compile(r"\{%-?\s*generation\b")
_TOOL_RESPONSE_WRAP_RE = re.compile(
    r"^\s*<tool_response>\s*\n?(.*?)\n?\s*</tool_response>\s*$",
    re.DOTALL | re.IGNORECASE,
)
_BLOCK_ASST_RE = re.compile(
    r"(\{\{-?\s*['\"]<\|im_start\|>assistant\\n['\"]\s*\}\})"
    r"((?:(?!\{%-?\s*generation\b).)*?\{\{-?\s*['\"]<\|im_end\|>\\n['\"]\s*\}\})",
    re.DOTALL,
)
_INLINE_ASST_RE = re.compile(
    r"\{\{-?\s*(['\"])<\|im_start\|>assistant\\n\1\s*~\s*(.+?)\s*~\s*(['\"])<\|im_end\|>\\n\3\s*\}\}"
)
_EMPTY_ASST_RE = re.compile(r"\{\{-?\s*(['\"])<\|im_start\|>assistant\\n<\|im_end\|>\\n\1\s*\}\}")


class WallTimeGuard:
    """Gracefully triggers checkpoint save and clean stop before a wall-time ceiling."""

    def __init__(
        self,
        max_wall_time_hours: float | None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_wall_time_hours is not None and max_wall_time_hours <= 0.0:
            raise ValueError("max_wall_time_hours must be positive when provided.")
        self.max_wall_time_hours = max_wall_time_hours
        self._max_seconds: float | None = (
            float(max_wall_time_hours) * 3600.0 if max_wall_time_hours is not None else None
        )
        self._clock = clock
        self._start_time: float = float(clock())
        self.triggered: bool = False
        self.triggered_step: int | None = None

    def elapsed_seconds(self) -> float:
        """Return non-negative wall-clock seconds elapsed since guard initialization."""
        return max(0.0, float(self._clock()) - self._start_time)

    def elapsed_hours(self) -> float:
        """Return wall-clock hours elapsed since guard initialization."""
        return self.elapsed_seconds() / 3600.0

    def remaining_seconds(self) -> float | None:
        """Return remaining seconds before wind-down, or None if unbounded."""
        if self._max_seconds is None:
            return None
        return max(0.0, self._max_seconds - self.elapsed_seconds())

    def should_stop(self) -> bool:
        """Return True once elapsed wall time reaches or exceeds the configured budget."""
        if self._max_seconds is None:
            return False
        return self.elapsed_seconds() >= self._max_seconds

    def on_step_end(self, state: Any, control: Any) -> Any:
        """Save a final checkpoint and halt training cleanly once wall-time budget is reached."""
        if not self.should_stop():
            return control

        step_raw = getattr(state, "global_step", None)
        step_val = int(step_raw) if step_raw is not None else None
        self.triggered = True
        self.triggered_step = step_val
        control.should_save = True
        control.should_training_stop = True
        print(
            json.dumps(
                {
                    "event": "wall_time_wind_down",
                    "elapsed_hours": round(self.elapsed_hours(), 4),
                    "max_wall_time_hours": self.max_wall_time_hours,
                    "global_step": step_val,
                    "action": "save_and_stop",
                }
            ),
            flush=True,
        )
        return control


def build_transformers_wall_time_callback(guard: WallTimeGuard) -> Any:
    """Build a HuggingFace TrainerCallback delegating step-end checks to ``guard``."""
    from transformers import TrainerCallback

    class _WallTimeWindDownCallback(TrainerCallback):
        def on_step_end(
            self,
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> Any:
            del args, kwargs
            return guard.on_step_end(state, control)

    return _WallTimeWindDownCallback()


def normalize_thinking_reply(reply: str) -> str:
    """Restore leading <think> when a chat template prefilled it in add_generation_prompt."""
    lower = reply.lower()
    close_idx = lower.find("</think>")
    if close_idx != -1 and "<think>" not in lower[:close_idx]:
        return f"<think>\n{reply}"
    return reply


_CHATML_FRAME_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|fim_pad|>",
    "<|eot_id|>",
)


def decode_generation_preserving_tags(tokenizer: Any, token_ids: Any) -> str:
    """Decode generated tokens without stripping XML/Granite tags marked as special tokens."""
    if hasattr(token_ids, "tolist"):
        ids = [int(t) for t in token_ids.tolist()]
    else:
        ids = [int(t) for t in token_ids]

    drop_ids: set[int] = set()
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            drop_ids.add(val)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, int):
                    drop_ids.add(item)

    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if isinstance(vocab, dict):
            for tok_str in _CHATML_FRAME_TOKENS:
                tok_id = vocab.get(tok_str)
                if isinstance(tok_id, int):
                    drop_ids.add(tok_id)

    clean_ids = [t for t in ids if t not in drop_ids]
    try:
        decoded = str(tokenizer.decode(clean_ids, skip_special_tokens=False))
    except TypeError:
        decoded = str(tokenizer.decode(clean_ids))

    for tok_str in _CHATML_FRAME_TOKENS:
        if tok_str in decoded:
            decoded = decoded.replace(tok_str, "")
    return normalize_thinking_reply(decoded)


def verify_trl_grpo_rollout_support(trainer_cls: type[Any]) -> None:
    """Fail fast if the installed TRL GRPOTrainer lacks ``rollout_func`` or ``env_mask`` support."""
    try:
        params = inspect.signature(trainer_cls.__init__).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Unable to inspect {trainer_cls.__name__}.__init__ signature.") from exc

    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if "rollout_func" not in params and not has_var_kw:
        raise RuntimeError(
            f"{trainer_cls.__name__} does not accept `rollout_func`. "
            "Upgrade TRL (`uv pip install 'trl>=0.27'`) before running multi-turn GRPO."
        )

    try:
        src = inspect.getsource(trainer_cls)
    except (OSError, TypeError):
        return
    if "env_mask" not in src and "tool_mask" not in src:
        raise RuntimeError(
            f"{trainer_cls.__name__} does not appear to consume `env_mask` from `rollout_func`. "
            "Upgrade TRL (`uv pip install 'trl>=0.27'`) so tool-response tokens are masked out "
            "of the GRPO policy loss."
        )


def prepare_messages_for_tokenizer(
    messages: list[dict[str, str]],
    tokenizer: Any,
) -> list[dict[str, str]]:
    """Strip redundant outer <tool_response> tags when the chat template already adds them."""
    tpl = getattr(tokenizer, "chat_template", None)
    if not isinstance(tpl, str) or "<tool_response>" not in tpl:
        return messages

    prepared: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "tool":
            content = str(msg.get("content", ""))
            match = _TOOL_RESPONSE_WRAP_RE.match(content)
            if match is not None:
                updated = dict(msg)
                updated["content"] = match.group(1)
                prepared.append(updated)
                continue
        prepared.append(msg)
    return prepared


def ensure_assistant_generation_tags(tokenizer: Any) -> bool:
    """Ensure ChatML/Granite 4.2 chat_template wraps assistant turns in {% generation %} blocks.

    Required by TRL ``SFTConfig(assistant_only_loss=True)`` on models whose shipped
    ``chat_template.jinja`` (such as ``ibm-granite/granite-4.2-8b``) omits Jinja generation tags.
    """
    tpl = getattr(tokenizer, "chat_template", None)
    if not isinstance(tpl, str) or not tpl.strip():
        return False
    if _GEN_TAG_RE.search(tpl) is not None:
        return True

    patched = _BLOCK_ASST_RE.sub(
        lambda m: f"{m.group(1)}{{% generation %}}{m.group(2)}{{% endgeneration %}}",
        tpl,
    )
    patched = _INLINE_ASST_RE.sub(
        lambda m: (
            "{{- '<|im_start|>assistant\\n' }}{% generation %}"
            f"{{{{- {m.group(2)} ~ '<|im_end|>\\n' }}}}{{% endgeneration %}}"
        ),
        patched,
    )
    patched = _EMPTY_ASST_RE.sub(
        lambda _m: (
            "{{- '<|im_start|>assistant\\n' }}{% generation %}"
            "{{- '<|im_end|>\\n' }}{% endgeneration %}"
        ),
        patched,
    )

    gen_opens = len(re.findall(r"\{%-?\s*generation\b", patched))
    gen_closes = len(re.findall(r"\{%-?\s*endgeneration\b", patched))
    if patched != tpl and gen_opens > 0 and gen_opens == gen_closes:
        tokenizer.chat_template = patched
        return True
    return False


def configure_tokenizer_for_training(
    tokenizer: Any,
    *,
    padding_side: Literal["left", "right"],
    max_seq_length: int = 8192,
) -> dict[str, Any]:
    """Configure Granite 4.2 tokenizer safely for SFT or batched GRPO/eval.

    - Switches ``pad_token`` from ``<|im_end|>`` to ``<|fim_pad|>`` (100261) when both
      ``pad_token_id == eos_token_id`` and ``<|fim_pad|>`` exists in vocab, preventing
      ``SFTTrainer`` from masking ``<|im_end|>`` EOS tokens to ``-100``.
    - Sets ``padding_side`` (``"right"`` for SFT, ``"left"`` for batched generation).
    - Clamps unbounded ``1e30`` ``model_max_length`` sentinels to ``max(max_seq_length, 131072)``.
    """
    if getattr(tokenizer, "pad_token_id", None) is None and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token

    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is not None and eos_id is not None and pad_id == eos_id:
        get_vocab = getattr(tokenizer, "get_vocab", None)
        vocab = get_vocab() if callable(get_vocab) else {}
        if isinstance(vocab, dict) and "<|fim_pad|>" in vocab:
            tokenizer.pad_token = "<|fim_pad|>"
            if getattr(tokenizer, "pad_token_id", None) == eos_id:
                tokenizer.pad_token_id = int(vocab["<|fim_pad|>"])

    tokenizer.padding_side = padding_side
    mml = getattr(tokenizer, "model_max_length", None)
    if isinstance(mml, (int, float)) and mml > 1_000_000:
        tokenizer.model_max_length = max(int(max_seq_length), 131_072)

    return {
        "pad_token": getattr(tokenizer, "pad_token", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
    }


def apply_chat_template_compat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tokenize: bool = True,
    add_generation_prompt: bool = True,
    return_tensors: str | None = None,
    reasoning_effort: Literal["full", "low"] = "full",
    truncate_history_thinking: bool | None = None,
) -> Any:
    """Apply chat template with double-<tool_response> stripping and Granite 4.2 effort kwargs."""
    prepared = prepare_messages_for_tokenizer(messages, tokenizer)
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": add_generation_prompt,
    }
    if return_tensors is not None:
        kwargs["return_tensors"] = return_tensors

    try:
        params = inspect.signature(tokenizer.apply_chat_template).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if tokenize and "return_dict" in params:
            kwargs["return_dict"] = False
        if "enable_thinking" in params or has_var_kw:
            kwargs["enable_thinking"] = True
        if "low_effort" in params or has_var_kw:
            kwargs["low_effort"] = reasoning_effort == "low"
        if truncate_history_thinking is not None and (
            "truncate_history_thinking" in params or has_var_kw
        ):
            kwargs["truncate_history_thinking"] = truncate_history_thinking
    except (TypeError, ValueError):
        pass

    result = tokenizer.apply_chat_template(prepared, **kwargs)
    if tokenize and isinstance(result, Mapping) and "input_ids" in result:
        result = result["input_ids"]
    return result


def is_peft_adapter_dir(model_name_or_path: str | Path) -> bool:
    """Return True when ``model_name_or_path`` is a local PEFT adapter-only directory."""
    p = Path(model_name_or_path)
    return (
        p.is_dir() and (p / "adapter_config.json").is_file() and not (p / "config.json").is_file()
    )


def read_adapter_base_model(adapter_dir: str | Path) -> str:
    """Read ``base_model_name_or_path`` from ``adapter_config.json`` in ``adapter_dir``."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = data.get("base_model_name_or_path")
    if not isinstance(base, str) or not base.strip():
        raise ValueError(
            f"adapter_config.json in {adapter_dir} is missing base_model_name_or_path."
        )
    return base.strip()


def prepare_model_for_gradient_checkpointing(model: Any, *, is_peft_base: bool = False) -> None:
    """Configure gradient/activation checkpointing safely for full FT or frozen-base PEFT."""
    seen_cfgs: set[int] = set()
    for candidate in (
        getattr(model, "config", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "config", None),
    ):
        if candidate is not None and id(candidate) not in seen_cfgs:
            seen_cfgs.add(id(candidate))
            if hasattr(candidate, "use_cache"):
                candidate.use_cache = False

    ac_enable = getattr(model, "activation_checkpointing_enable", None)
    gc_enable = getattr(model, "gradient_checkpointing_enable", None)
    if callable(ac_enable):
        try:
            ac_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            ac_enable()
    elif callable(gc_enable):
        try:
            gc_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            gc_enable()

    if is_peft_base:
        enable_inputs = getattr(model, "enable_input_require_grads", None)
        if callable(enable_inputs):
            enable_inputs()


@contextlib.contextmanager
def inference_mode_for_generation(model: Any) -> Iterator[None]:
    """Temporarily toggle eval, use_cache=True, and disable checkpointing during generation."""
    was_training: bool | None = getattr(model, "training", None)
    eval_fn = getattr(model, "eval", None)
    train_fn = getattr(model, "train", None)

    saved_cache_cfgs: list[tuple[Any, Any]] = []
    seen_cfgs: set[int] = set()
    for candidate in (
        getattr(model, "config", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "config", None),
    ):
        if (
            candidate is not None
            and id(candidate) not in seen_cfgs
            and hasattr(candidate, "use_cache")
        ):
            seen_cfgs.add(id(candidate))
            saved_cache_cfgs.append((candidate, candidate.use_cache))

    is_unsloth = bool(getattr(model, "_unsloth_patched", False)) or bool(
        getattr(getattr(model, "config", None), "_unsloth_gradient_checkpointing", False)
    )
    restore_ckpt_fn: Callable[[], None] | None = None

    try:
        if callable(eval_fn):
            eval_fn()
        for cfg, _prev in saved_cache_cfgs:
            cfg.use_cache = True

        if not is_unsloth:
            if (
                bool(getattr(model, "is_activation_checkpointing", False))
                and callable(getattr(model, "activation_checkpointing_disable", None))
                and callable(getattr(model, "activation_checkpointing_enable", None))
            ):
                model.activation_checkpointing_disable()

                def _restore_ac() -> None:
                    try:
                        model.activation_checkpointing_enable(
                            activation_checkpointing_kwargs={"use_reentrant": False}
                        )
                    except TypeError:
                        model.activation_checkpointing_enable()

                restore_ckpt_fn = _restore_ac
            elif (
                bool(getattr(model, "is_gradient_checkpointing", False))
                and callable(getattr(model, "gradient_checkpointing_disable", None))
                and callable(getattr(model, "gradient_checkpointing_enable", None))
            ):
                model.gradient_checkpointing_disable()

                def _restore_gc() -> None:
                    try:
                        model.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    except TypeError:
                        model.gradient_checkpointing_enable()

                restore_ckpt_fn = _restore_gc

        yield
    finally:
        if restore_ckpt_fn is not None:
            restore_ckpt_fn()
        for cfg, prev in saved_cache_cfgs:
            cfg.use_cache = prev
        if was_training is not None and callable(train_fn):
            train_fn(bool(was_training))


def resolve_sft_learning_rate(
    requested_lr: float | None,
    *,
    training_mode: Literal["lora", "full"],
) -> float:
    """Resolve mode-aware SFT learning rate (1e-4 for LoRA, 2e-5 for full FT)."""
    if requested_lr is not None:
        return float(requested_lr)
    return 1e-4 if training_mode == "lora" else 2e-5


def resolve_runtime_optimizer(
    requested_optim: str | None,
    *,
    training_mode: Literal["lora", "full"],
    check_available: bool = True,
) -> str:
    """Resolve optimizer safely, guarding missing bitsandbytes in full-FT runs."""
    target = requested_optim or ("adamw_bnb_8bit" if training_mode == "full" else "adamw_torch")
    if not check_available:
        return target
    if "bnb" in target.lower() and importlib.util.find_spec("bitsandbytes") is None:
        if requested_optim is not None:
            raise ImportError(
                f"Requested optimizer '{target}' requires bitsandbytes. "
                "Install it (e.g. `uv pip install bitsandbytes`) or pass `--optim adafactor`."
            )
        print(
            json.dumps(
                {
                    "event": "optimizer_fallback",
                    "requested": target,
                    "fallback": "adafactor",
                    "reason": "bitsandbytes_not_installed",
                }
            ),
            flush=True,
        )
        return "adafactor"
    return target


_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def resolve_latest_checkpoint_dir(
    output_dir: Path,
    resume_from_checkpoint: str | None,
    *,
    must_exist: bool = True,
) -> str | None:
    """Resolve explicit checkpoint path or latest complete ``checkpoint-N`` under ``output_dir``."""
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
            match = _CKPT_DIR_RE.match(entry.name)
            if match is not None:
                candidates.append((int(match.group(1)), entry))
        if not candidates:
            return None
        complete = [item for item in candidates if (item[1] / "trainer_state.json").is_file()]
        chosen = complete if complete else candidates
        chosen.sort(key=lambda item: item[0])
        return str(chosen[-1][1])

    explicit = Path(raw)
    if must_exist and not explicit.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {explicit}")
    return str(explicit)


def sync_model_pad_token_id(model: Any, tokenizer: Any) -> None:
    """Align model config and generation_config pad_token_id with tokenizer.pad_token_id."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        return
    pad_int = int(pad_id)
    model_cfg = getattr(model, "config", None)
    if model_cfg is not None:
        model_cfg.pad_token_id = pad_int
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.pad_token_id = pad_int


def resolve_model_device(model: Any) -> Any:
    """Resolve model device safely across plain, PEFT, and unwrapped Accelerate models."""
    dev = getattr(model, "device", None)
    if dev is not None:
        return dev
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        first_param = next(iter(params_fn()), None)
        if first_param is not None and hasattr(first_param, "device"):
            return first_param.device
    return "cpu"


def from_pretrained_dtype_kwargs(loader: Any, dtype: Any) -> dict[str, Any]:
    """Return ``dtype`` on transformers>=4.56/5.x loaders or ``torch_dtype`` on older loaders."""
    try:
        params = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        return {"torch_dtype": dtype}
    if "dtype" in params:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def build_filtered_hf_config(
    config_cls: type[Any],
    kwargs: dict[str, Any],
    *,
    warmup_ratio: float | None = None,
) -> Any:
    """Instantiate an HF/TRL config across transformers 4.x/5.x and trl 0.24..1.x API changes."""
    accepted: set[str] = set()
    is_dc = dataclasses.is_dataclass(config_cls)
    if is_dc:
        accepted.update(f.name for f in dataclasses.fields(config_cls) if f.init)

    accepts_var_kw = False
    try:
        params = inspect.signature(config_cls.__init__).parameters
        for name, param in params.items():
            if name == "self":
                continue
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                if not is_dc:
                    accepts_var_kw = True
            else:
                accepted.add(name)
    except (TypeError, ValueError):
        pass

    filtered = dict(kwargs)
    if warmup_ratio is not None:
        if accepts_var_kw or "warmup_ratio" in accepted:
            filtered["warmup_ratio"] = warmup_ratio
        elif "warmup_steps" in accepted:
            filtered["warmup_steps"] = warmup_ratio

    if accepted and not accepts_var_kw:
        filtered = {k: v for k, v in filtered.items() if k in accepted}
    return config_cls(**filtered)


def reconstruct_openai_compat_reply(message: dict[str, Any]) -> str:
    """Reassemble Granite 4.2 vLLM/SGLang reasoning_content + tool_calls + content for env."""
    content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning_content") or "").strip()
    tool_calls = message.get("tool_calls")

    parts: list[str] = []
    if content:
        parts.append(content)
    if isinstance(tool_calls, list) and tool_calls and "<tool_call>" not in content.lower():
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args_obj: Any = json.loads(raw_args)
                except json.JSONDecodeError:
                    args_obj = {}
            elif isinstance(raw_args, dict):
                args_obj = raw_args
            else:
                args_obj = {}
            payload = json.dumps({"tool_name": name, "arguments": args_obj}, ensure_ascii=False)
            parts.append(f"<tool_call>\n{payload}\n</tool_call>")

    body = "\n".join(parts).strip()
    if reasoning and "<think>" not in body.lower():
        body = (
            f"<think>\n{reasoning}\n</think>\n{body}" if body else f"<think>\n{reasoning}\n</think>"
        )
    return normalize_thinking_reply(body)
