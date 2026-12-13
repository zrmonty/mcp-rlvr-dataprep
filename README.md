# mcp-rlvr-dataprep

> **Regulated Production Reference Note:**  
> This is a stripped-down, synthetic reference version of the MCP data-prep sub-agent and RLVR training pipeline I built for a regulated wealth-management environment. It pairs with [mcp-gateway-spine](https://github.com/zrmonty/mcp-gateway-spine) and replaces real IdP on-behalf-of (OBO) token exchange, live CRM/custodian credentials, WORM archive sinks, and real client data with a seeded in-memory SQLite world, an offline 7-stage gateway simulator, a deterministic Python `Decimal` oracle, and a 4-stage verifier.

## Why this exists

Regulated industry is my work, so most of what goes into production has to stay locked down, audited, and still fast enough for advisors to actually use. Frontier models get expensive fast when you dump multi-turn CRM notes, tax lots, calendar invites, and meeting summaries straight into their context windows. Input tokens pile up and prefix caching misses when every tool turn shifts the prompt.

I split that data-prep step out to a smaller 4B to 8B model, targeting IBM Granite 4.2 8B with SFT warmup and multi-turn GRPO. Instead of letting the main model chew through raw tool payloads, the data-prep sub-agent sits behind an MCP gateway, pulls only the records required for the task, reconciles figures against `Decimal` database math, respects OPA access rules, PII masking, and human-in-the-loop write gates, and returns a compact `AuditReport` JSON.

## Architecture

```text
Advisor Host / MCP Client (claude, ms_copilot, in_tenant_chat)
                              |
                              v
+--------------------------------------------------------------+
|          GatewayMiddleware (7-Stage Fail-Closed)             |
| 1. OPA RBAC, host exclusions, and forbidden argument keys    |
| 2. Anti-bulk extraction guards and two-key write confirmation|
| 3. Per-household OBO row-level entitlement checks (403/409)  |
| 4. Pydantic v2 strict input validation (400)                 |
| 5. Deterministic PII floor + name placeholders (<PERSON_N>)  |
| 6. Data-plane IPI sanitizer and post-scan OPA hard block     |
| 7. Nonce-bound <untrusted_external_data> envelope            |
+---------------+----------------------------------+-----------+
                |                                  |
                v                                  v
+-------------------------------+  +---------------------------+
|       MCPDataPrepEnv          |  | Synthetic Domain Backends |
| max_turns = 6                 |  | Salesforce FSC (CRM/Tasks)|
| Granite 4.2 8B / 4B-8B SLM    |  | Orion (Decimal portfolio) |
| <tool_call> -> <final_report> |  | MS Graph & Zocks          |
+---------------+---------------+  +---------------------------+
                |
                v
+--------------------------------------------------------------+
|           4-Stage Deterministic RLVR Verifier                |
| Stage 1: Pydantic AuditReport schema + finding consistency   |
| Stage 2: Provenance grounding (+-0.01 tol) + SEC/PII floor   |
| Stage 3: Disposition match (+0.30) + finding F1 (+0.50)      |
| Stage 4: Gated source coverage (+0.20) minus dup penalty       |
+--------------------------------------------------------------+
```

The tool simulator and wire serializers mirror the JSON shapes, numeric types, and error envelopes emitted by [mcp-gateway-spine](https://github.com/zrmonty/mcp-gateway-spine). All monetary amounts, returns, drift percentages, and cash flows are stored in SQLite as `TEXT` `Decimal` strings and serialized over the wire as compact JSON numbers without binary `float` math.

## Reference 8-Tool Catalog and Error Envelopes

The synthetic domain models eight MCP tools matching common wealth-management workflows across Salesforce FSC, Orion, Microsoft Graph, and Zocks.

| Tool Name | System | Mode | Guardrails |
|---|---|---|---|
| `resolve_household_by_name` | `salesforce` | Read | Bounded max 5 ID/name matches, rejects wildcards or short queries under 4 chars |
| `get_household_brief` | `salesforce` | Read | Strips SSN/DOB/PHI, computes SECURE 2.0 RMD eligibility, masks `****<last4>` |
| `get_portfolio_summary` | `orion` | Read | Pre-computed `Decimal` AUM, YTD return, benchmark bps, drift, cash flows, masked account |
| `get_upcoming_client_meetings` | `msgraph` | Read | Strips raw HTML bodies and dial-in PINs, excluded for `ms_copilot` |
| `get_zocks_meeting_prep` | `zocks` | Read | Pre-scrubbed meeting topics and follow-ups, strips verbatim audio transcripts |
| `prepare_client_review_packet` | `composite` | Read | Parallel Salesforce, Orion, and Zocks fan-out with partial degradation and ID remapping |
| `get_fap_planning_snapshot` | `composite` | Read | Financial Action Plan (FAP) snapshot combining RMD state, portfolio drift, and follow-ups |
| `create_salesforce_task` | `salesforce` | Write | Requires `confirmed_by_advisor=true` plus `mcp.tools.write`, blocks IPI and money movement |

When a request fails validation, policy, or downstream lookup, `GatewayMiddleware` returns compact client error JSON with `error_code`, `stage`, `message`, `retryable`, and `request_id` (plus `retry_after_seconds` or `invalid_fields` when relevant).

| Error Code | Stage | Trigger |
|---|---|---|
| `GW_OPA_POLICY_DENIED` | `opa_pre` / handler | Denied role/tool, host exclusion, forbidden keys, unconfirmed write, blocked write content |
| `GW_OPA_DENY_BULK_SHAPE` | `opa_pre` | Bulk or wildcard extraction parameters (`soql`, `limit`, `<4` char lookup, `*`) |
| `GW_AUTH_BAD_SCOPE` | `jwt_verify` | Token missing `mcp.tools.read` or `mcp.tools.write` |
| `GW_IPI_HARD_BLOCK` | `opa_post` | Hard-blocked indirect prompt injection in an external payload |
| `GW_CONN_RLS_DENIED` | `connector_call` | Valid `household_id` outside caller OBO sharing scope |
| `GW_CONN_HOUSEHOLD_MISMATCH` | `connector_call` | `expected_household_name` does not match `household_id` on task creation |
| `GW_INPUT_INVALID` | `input_validate` | Schema validation error or out-of-window `due_date` |
| `GW_RECORD_NOT_FOUND` | `connector_call` | Missing record (degrades cleanly on optional Orion or Zocks branches) |
| `GW_CONN_UNAVAILABLE` | `connector_call` | Downstream connector outage (retryable with 30s delay) |
| `GW_RATE_LIMIT_SF_HOUSEHOLDS` | `rate_limit` | Distinct household budget exceeded per session or window (retryable after 300s) |
| `GW_CONN_PAYLOAD_TOO_LARGE` | `connector_call` | Response payload exceeded byte cap (fail-closed) |

## 4-Stage Deterministic Verifier

Episode reward spans `-0.50` to `+1.00`. Every trajectory must pass formatting and grounding gates before any classification credit counts.

| Stage | Module | Reward | Checks |
|---|---|---|---|
| 1. Schema Gate | `schema_gate.py` | `0.0` on fail | Validates `<think>...</think>` followed by `<final_report>{...}</final_report>` against `AuditReport` and enforces `{f.code for f in findings} == set(finding_codes)` |
| 2. Grounding and Compliance | `grounding.py`, `compliance.py` | `-0.50` on fail | Checks every figure, date, ticker, age, day count, and `GW_*` error code against trajectory provenance (`+-0.01` tol), then runs SEC Marketing Rule and PII floor linters |
| 3. Objective Outcome | `rubric.py` | `0.0` to `+0.80` | Exact status match (`PASS`, `FLAG`, or `ESCALATE` for `+0.30`) plus macro `finding_codes` F1 against the deterministic Python oracle (`+0.50`) |
| 4. Narrow Process | `rubric.py` | `-0.15` to `+0.20` | Gated on Stage 3 `> 0.0`. Awards `+0.20` for required source coverage (accepting composite or atomic equivalents) minus `0.05` per duplicate identical tool call |

## Quickstart

This project uses Python 3.12+ and `uv`. Each step below is one command.

```powershell
# 1. Create the virtual environment and install dependencies
uv sync

# 2. Run ruff lint, format verification, and the full test suite
uv run ruff check .
uv run ruff format --check .
uv run pytest -v

# 3. Generate the offline training (3,000) and held-out eval (300) datasets
uv run python scripts/generate_dataset.py

# 4. Run the deterministic oracle and baseline checks on the eval set
uv run python scripts/eval_model.py --eval-jsonl data/eval_scenarios.jsonl --backend oracle
uv run python scripts/eval_model.py --eval-jsonl data/eval_scenarios.jsonl --backend always-escalate --skip-gateway-matrix

# 5. Validate SFT warmup and multi-turn GRPO rollout wiring on CPU
uv run python scripts/train_sft.py --dry-run
uv run python scripts/train_grpo.py --dry-run
```

For GPU training with the optional `train` extra (`uv sync --extra train`), `scripts/train_sft.py` runs `SFTTrainer` with `assistant_only_loss=True` so tool observation tokens stay masked from loss, and `scripts/train_grpo.py` connects `GRPOTrainer` to batched `MultiTurnRolloutRunner` episodes (`max_turns=6`) with captured per-token logprobs and `verify_trajectory()`. Both training scripts save step checkpoints every 50 optimizer steps by default (`--save-steps 50`, configurable from 50 to 100 steps with `--save-total-limit 4`), and `--resume-from-checkpoint latest` picks up from the newest `checkpoint-*` directory if a Colab run resets.

For larger training runs, the repo supports `--domain-pack ria_extended` (adding five read-only specialist tools covering wash-sale audits, IPS concentration caps, beneficiary checks, fee billing reconciliation, and Reg BI or Form ADV compliance across 19 finding codes), `--compound-traps` with `--skinner advisor_diverse` and `--ood-count` for multi-trap and out-of-distribution splits, `--training-mode full` for full-parameter fine-tuning alongside LoRA, and `--backend hf-local` failure diagnostics in `scripts/eval_model.py`. See [docs/H100_TRAINING_PLAYBOOK.md](docs/H100_TRAINING_PLAYBOOK.md) for the four-stage 200 H100-hour runbook.

## Repository Layout

```text
mcp-rlvr-dataprep/
├── .github/workflows/ci.yml              # CI running ruff check, ruff format --check, pytest
├── AGENTS.md                             # Project standards for Decimal math, determinism, and zero leaks
├── LICENSE                               # MIT License
├── Makefile                              # sync, lint, format, test, generate, eval, eval-bench
├── pyproject.toml                        # uv / hatchling config targeting Python 3.12+
├── docs/
│   ├── SPEC.md                           # Architecture, scenario distribution, and verifier spec
│   └── H100_TRAINING_PLAYBOOK.md         # 4-stage 200 H100-hour scaling and model comparison runbook
├── scripts/
│   ├── generate_dataset.py               # Two-pass generator (core_8 or ria_extended, compound, OOD)
│   ├── train_sft.py                      # LoRA or full-FT SFTTrainer warmup with step checkpoints
│   ├── train_grpo.py                     # Batched multi-turn GRPOTrainer with real token logprobs
│   └── eval_model.py                     # RLVR eval, failure diagnostics, and 12-case gateway matrix
├── src/mcp_rlvr/
│   ├── core/                             # schemas.py, opa_policy.py, gateway_sim.py, env.py, prompts.py
│   ├── domains/wealthtech/
│   │   ├── db_schema.py                  # SQLite DDL storing monetary/pct columns as exact TEXT Decimals
│   │   ├── world.py                      # Seeded SQLite :memory: generator + compound & OOD worlds
│   │   ├── skinner.py                    # Deterministic advisor shorthand/typo/OOD & LLM skinners
│   │   ├── oracle.py                     # Deterministic Python Decimal solver
│   │   ├── tools/                        # core 8 TOOL_CATALOG + opt-in 5 ria_extended tools
│   │   └── adapters/                     # DataBackend Protocol + SQLite backend + integration stubs
│   └── verifier/                         # schema_gate.py, grounding.py, compliance.py, rubric.py
└── tests/
    ├── test_world_determinism.py         # Seed determinism and database isolation
    ├── test_oracle_solvability.py        # 100-seed oracle checks (core_8 and ria_extended)
    ├── test_ria_scale_and_roadmap.py     # Extended RIA modules, compound/OOD split, batched GRPO, full FT
    ├── test_gateway_sim.py               # OPA RBAC, anti-bulk, PII masking, IPI blocks, HITL writes, wire parity
    ├── test_edge_cases.py                # Shuffled GRPO routing, Unicode SEC bypasses, budgets, RMD boundaries
    ├── test_reward_hacks.py              # Adversarial checks against verifier loopholes
    ├── test_calc_and_scaffolds.py        # Decimal math, SECURE 2.0 RMD age rules, env turn caps, scaffolds
    └── test_zero_leak_sanitization.py    # Repo-wide scan blocking firm leaks, internal refs, and secret literals
```

## Synthetic Data and Leak Gate

All data inside this repo is generated from seeds using invalid-area synthetic SSNs (`9XX-XX-XXXX`), `@example.test` emails, synthetic household IDs, and `GW_*` error codes. The automated test in [tests/test_zero_leak_sanitization.py](tests/test_zero_leak_sanitization.py) scans the repository on every `pytest` and CI run to make sure no proprietary names, real GUIDs, local developer paths, or secret literals slip into tracked files. You can swap out the SQLite adapters for your own downstream systems while keeping the gateway contract tests intact.
