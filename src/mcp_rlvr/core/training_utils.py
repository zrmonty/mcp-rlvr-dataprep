"""Shared training runtime helpers (graceful wall-time wind-down for 24h Colab limits)."""

from __future__ import annotations

import inspect
import json
import re
import time
from collections.abc import Callable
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
        if "enable_thinking" in params or has_var_kw:
            kwargs["enable_thinking"] = True
        if "low_effort" in params or has_var_kw:
            kwargs["low_effort"] = reasoning_effort == "low"
    except (TypeError, ValueError):
        pass

    return tokenizer.apply_chat_template(prepared, **kwargs)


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
