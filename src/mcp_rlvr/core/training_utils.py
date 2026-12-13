"""Shared training runtime helpers (graceful wall-time wind-down for 24h Colab limits)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any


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
