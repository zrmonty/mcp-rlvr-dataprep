"""Shared training runtime helpers (graceful wall-time wind-down for 24h Colab limits)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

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
