"""Canonical CLI alias entrypoint delegating to scripts.eval_model."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.eval_model import (  # noqa: E402
    evaluate_scenarios,
    main,
    run_gateway_behavioral_eval,
)

__all__ = ["evaluate_scenarios", "main", "run_gateway_behavioral_eval"]

if __name__ == "__main__":
    main()
