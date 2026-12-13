# AGENTS.md — Engineering Standards & Guidelines

All automated coding agents and human contributors working in `mcp-rlvr-dataprep` MUST adhere strictly to these non-negotiable engineering standards before marking any phase complete.

## 1. Runtime & Dependency Management
- **Python 3.12+** managed strictly via `uv` (`uv run`, `uv add`, `uv sync`).
- **NEVER** use `pip install`, global `python`, or system-wide virtual environments.

## 2. Linting & Formatting
- Both `uv run ruff check .` and `uv run ruff format --check .` must pass with **zero warnings** before any phase is complete.
- Follow the configured `[tool.ruff]` rules in `pyproject.toml`.

## 3. Typing & Schemas
- Strict type hints across all modules, functions, methods, and return types.
- Use `pydantic>=2.0` (`BaseModel`, `ConfigDict(extra="forbid")`, `StrEnum`) for all tool I/O, configurations, trajectories, scenarios, and `AuditReport` schemas.

## 4. Financial Math
- **Always** use `decimal.Decimal` for currency, share quantities, percentages, cost basis, market values, wash-sale losses, allocation weights, and tax-lot math.
- **NEVER** use binary `float` for monetary or portfolio accounting calculations.
- Store monetary and percentage values in SQLite as exact `TEXT` Decimal strings (never SQLite `REAL`), with percentages standardized as percentage points (`0.00` to `100.00`, 2 decimal places).

## 5. Determinism
- Every synthetic world generator (`build_world`) and oracle solver (`solve_world`) must accept an explicit `seed: int` using an isolated `random.Random(seed)` instance and explicit `reference_date`.
- **NEVER** call `date.today()`, `datetime.now()`, or the module-level `random` singleton inside environment generation, tools, or oracle logic.
- Every SQLite query must include a deterministic `ORDER BY` clause.

## 6. Zero-PII & Zero-Firm-Leak Mandate
- 100% synthetic data only (e.g., synthetic invalid-area SSNs `9XX-XX-XXXX`, `@example.test` emails, synthetic household/account IDs, generic `GW_*` gateway error codes).
- **NEVER** hardcode real client names, advisor names, firm names, tenant GUIDs, internal filenames, local paths, or vendor credentials.
- All MCP tool outputs must pass through `GatewayMiddleware` Presidio simulation redaction (`<PERSON_N>`, `<ACCT_XXXX>`, `<SSN_N>`, `<EMAIL_N>`), verified by `tests/test_zero_leak_sanitization.py`.

## 7. Scope & Verification Gate
- Do not modify files outside the active phase without explicit approval.
- Every module requires corresponding `pytest` coverage.
- No task or phase is complete until `uv run pytest` and `uv run ruff check .` pass cleanly.
