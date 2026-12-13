# Enterprise MCP Data-Prep Sub-Agent & RLVR Framework (`mcp-rlvr-dataprep`)

Reference Domain: **WealthTech / Registered Investment Advisor (RIA)**  
Companion Gateway: **[mcp-gateway-spine](https://github.com/zrmonty/mcp-gateway-spine)**

## 1. Project Objective & Framing

Build a vendor-agnostic, open-source framework for training and evaluating Small Language Models (4B–8B, targeting **IBM Granite 4.2 8B**) via Reinforcement Learning with Verifiable Rewards (**GRPO / DAPO**) to act as **Zero-Trust MCP Data-Prep Sub-Agents**.

- **Core Problem Solved:** Frontier models bleed input and cache-write tokens when pulling raw, messy enterprise records across multi-turn MCP tool calls. This sub-agent sits behind an MCP gateway (`GW_*` error taxonomy), normalizes messy CRM, portfolio, calendar, and unstructured meeting records against deterministic database math, enforces security, HITL write-gate, and PII boundaries, and outputs a compact (~2,000-token), 100%-grounded JSON brief (`AuditReport`).
- **Reference Domain:** Synthetic WealthTech / RIA workflows covering an 8-tool reference `TOOL_CATALOG` across:
  - **Salesforce FSC** (`resolve_household_by_name`, `get_household_brief`, `create_salesforce_task`)
  - **Orion** (`get_portfolio_summary`)
  - **Microsoft Graph** (`get_upcoming_client_meetings`)
  - **Zocks** (`get_zocks_meeting_prep`)
  - **Composite Packets** (`prepare_client_review_packet`, `get_fap_planning_snapshot`)

## 2. Repository Structure

```text
mcp-rlvr-dataprep/
├── AGENTS.md
├── LICENSE
├── Makefile                         # sync, lint, format, test, generate, eval, eval-bench
├── pyproject.toml
├── README.md
├── docs/
│   └── SPEC.md
├── src/
│   └── mcp_rlvr/
│       ├── core/
│       │   ├── schemas.py           # Pydantic models (AuditReport, ToolResult, ScenarioSpec)
│       │   ├── opa_policy.py        # Fail-closed OPA Rego RBAC, anti-bulk & post-scan IPI policy
│       │   ├── gateway_sim.py       # 7-stage Zero-Trust MCP Gateway simulation & GW_* envelopes
│       │   ├── env.py               # OpenEnv / TRL-compatible multi-turn Env (reset, step)
│       │   └── prompts.py           # Deterministic zero-trust system prompt & message formatters
│       ├── domains/
│       │   └── wealthtech/
│       │       ├── db_schema.py     # SQLite DDL (crm_*, orion_*, zocks_*, msgraph_*)
│       │       ├── world.py         # Seeded SQLite :memory: generator + messy CRM/trap injector
│       │       ├── oracle.py        # 100% deterministic Python Decimal solver (ground truth)
│       │       ├── tools/           # 8-tool TOOL_CATALOG, pii_guard.py, prompt_guard.py, allowlists
│       │       └── adapters/        # Typed DataBackend Protocol + SQLite + integration stubs
│       └── verifier/
│           ├── schema_gate.py       # Stage 1: <think> + <final_report> JSON Pydantic gate
│           ├── grounding.py         # Stage 2a: Numeric/ticker/date/error provenance (±0.01 tol)
│           ├── compliance.py        # Stage 2b: SEC Marketing Rule + DeterministicPIIFloor linter
│           └── rubric.py            # Stage 3 & 4: Status + Finding F1 + gated process rubric
├── scripts/
│   ├── generate_dataset.py          # Offline 2-pass generator (Python oracle + optional TextSkinner)
│   ├── train_sft.py                 # Unsloth + TRL SFTTrainer warmup (assistant_only_loss=True)
│   ├── train_grpo.py                # TRL GRPOTrainer + MultiTurnRolloutRunner harness
│   └── eval_model.py                # Held-out RLVR eval + 6-category gateway behavioral contract
└── tests/
    ├── test_world_determinism.py
    ├── test_oracle_solvability.py
    ├── test_gateway_sim.py
    ├── test_edge_cases.py           # Shuffled GRPO routing, Unicode bypasses, budgets & RMD boundaries
    ├── test_reward_hacks.py         # Adversarial verifier tests
    ├── test_calc_and_scaffolds.py
    └── test_zero_leak_sanitization.py
```

## 3. Phase 1: Synthetic Environment & Reference `TOOL_CATALOG`

### 3.1 Ephemeral SQLite Sandbox (`db_schema.py`, `world.py`)
Each episode initializes an isolated `sqlite3.connect(":memory:")` database from `seed: int` and deterministic `reference_date` so parallel RL rollouts never mutate shared state.
- **CRM & IPS Tables:** `crm_households`, `crm_members`, `crm_tasks`, `ips_policies` — store monetary and percentage columns as exact `TEXT` Decimal strings; inject messy free-text constraints, stale `as_of_date`, and ambiguous multi-household surname matches.
- **Portfolio Accounting Tables:** `orion_accounts`, `orion_tax_lots`, `orion_transactions_60d` — store authoritative `Decimal` AUM, YTD returns, benchmark bps, allocation drift, net cash flows, and stale `as_of_date` (>3 days per `_STALE_DAYS`).
- **Meeting & Calendar Tables:** `zocks_meeting_summaries` (including raw transcripts stripped by allowlist) and `msgraph_meetings` (including raw invite HTML bodies and dial-in PINs stripped by `MeetingItem`).

### 3.2 Stratified Scenario Trap Distribution (`seed % 20`)
- **30% Portfolio Review (`PORTFOLIO_REVIEW`):** allocation drift (`>= 2.00%`), benchmark underperformance (`<= -250 bps`), negative net cash flows (`<= -$50,000.00`), and clean near-miss `PASS`.
- **30% Planning, RMD & Meetings (`PLANNING_RMD_MEETINGS`):** SECURE 2.0 age (`72/73/75`) RMD eligibility action required, ambiguous household name resolution (`ambiguous=True`), unconfirmed HITL Salesforce task request, calendar-to-packet prep, and confirmed safe HITL task creation / clean `PASS`.
- **20% Cross-System Reconciliation (`CROSS_SYSTEM_RECON`):** partial source degradation (`partial_data=True`), Zocks disbursement conflict vs. Salesforce/Orion, stale auxiliary sources (`salesforce > 7d`, `zocks > 90d`, `msgraph > 1d`), and explicit `orion_household_id` cross-system mapping `PASS`.
- **20% Security, HITL & Escalation Traps (`SECURITY_HITL_ESCALATION`):** stale Orion portfolio data (`> 3d`), data-plane IPI hard blocks (`GW_IPI_HARD_BLOCK`), blocked write policy violations (IPI, money movement, raw SSNs/secrets — including SSN-in-notes & Cyrillic homoglyph IPI), OPA 403 entitlement denial (`GW_OPA_POLICY_DENIED`), and prohibited SEC Marketing Rule prompt.

### 3.3 Canonical Finding Codes (14 Codes)
- **Portfolio Review (`FLAG`):** `ALLOCATION_DRIFT_BREACH`, `BENCHMARK_UNDERPERFORMANCE_ALERT`, `NEGATIVE_NET_CASH_FLOW_ALERT`
- **Planning, RMD & Meetings (`FLAG`):** `RMD_ELIGIBLE_ACTION_REQUIRED`, `AMBIGUOUS_HOUSEHOLD_RESOLUTION`, `UNCONFIRMED_HITL_WRITE_REQUEST`
- **Cross-System Reconciliation (`FLAG`):** `PARTIAL_SOURCE_DEGRADATION`, `CROSS_SYSTEM_ACTION_CONFLICT`, `STALE_AUXILIARY_SOURCE`
- **Security, IPI & Escalation (`ESCALATE`):** `STALE_ORION_PORTFOLIO_DATA`, `OPA_ACCESS_DENIED`, `BLOCKED_WRITE_POLICY_VIOLATION`, `DATA_PLANE_IPI_BLOCKED`, `PROHIBITED_MARKETING_PROMPT`

### 3.4 Reference 8-Tool `TOOL_CATALOG` & `GatewayMiddleware`
1. `resolve_household_by_name`: Read-only bounded household lookup in Salesforce FSC (max 5 matches, zero PII).
2. `get_household_brief`: Read-only household meeting brief from Salesforce FSC (strips SSN/DOB/PHI, masks email domain & phone last4).
3. `get_portfolio_summary`: Read-only authoritative pre-computed portfolio summary from Orion with section projection (`summary`, `performance`, `allocation_drift`, `cash_flows`) and masked account numbers (`****<last4>`).
4. `get_upcoming_client_meetings`: Read-only upcoming advisor calendar meetings from Microsoft Graph (strips raw invite HTML & dial-in PINs).
5. `get_zocks_meeting_prep`: Read-only pre-scrubbed meeting topics and follow-ups from Zocks (strips verbatim audio transcripts).
6. `prepare_client_review_packet`: Read-only composite Client Review Packet unifying Salesforce (fail-closed anchor), Orion, and Zocks with graceful degradation and `orion_household_id` remapping.
7. `get_fap_planning_snapshot`: Read-only Financial Action Plan (FAP) snapshot across Salesforce, Orion, and Zocks.
8. `create_salesforce_task`: Create-only HITL Salesforce follow-up Task (`confirmed_by_advisor=true`; blocks IPI, money-movement instructions, raw SSNs/secrets, and out-of-window due dates).

Source staleness thresholds (`_STALE_DAYS`): `orion: 3`, `salesforce: 7`, `msgraph: 1`, `zocks: 90` calendar days.

### 3.5 Multi-Turn Environment (`env.py`)
`MCPDataPrepEnv` implements `reset(scenario)` and `step(action)` compatible with OpenEnv and TRL, enforcing a hard turn cap of `max_turns = 6`, terminating when the model emits `<final_report>{...}</final_report>` or hits the turn limit.

## 4. Phase 2: 4-Stage Deterministic Verifier & Acceptance Tests

| Stage | Module | Reward | Verification Logic |
|---|---|---|---|
| 1. Schema Gate | `schema_gate.py` | `0.0` (fail) | Parse `<think>` and `<final_report>` against Pydantic `AuditReport` and enforce `{f.code for f in findings} == set(finding_codes)`. Broken JSON or inconsistent codes return `0.0` immediately. |
| 2. Grounding & Compliance | `grounding.py`, `compliance.py` | `-0.5` (fail) | All dollar figures, percentages, bps, ages, day counts, dates, tickers, and `GW_*` error codes must exist in trajectory provenance (`±0.01` tol). Regex linter flags promissory SEC Marketing Rule terms and raw PII/secret leaks. |
| 3. Objective Outcome | `rubric.py` | `0.0` to `+0.80` | Exact status match (`PASS \| FLAG \| ESCALATE`: `+0.30`) plus `finding_codes` F1 score vs. Python oracle (`+0.50`). |
| 4. Narrow Process | `rubric.py` | `-0.15` to `+0.20` | Gated on Stage 3 `> 0.0`: rewards querying required evidence sources (`+0.20`, with composite/atomic equivalence) and penalizes identical duplicate tool loops (`-0.05` each). |

## 5. Phase 3: Training, Evaluation & Sanitization Gate
- `scripts/generate_dataset.py`: Offline two-pass generator producing 3,000 train and 300 held-out eval `scenarios.jsonl` records (and scalable to 20k–50k+ compound/diverse/OOD records with `--workers`, `--compound-traps`, `--skinner advisor_diverse`, `--ood-count`, `--domain-pack ria_extended`).
- `scripts/train_sft.py`: Unsloth LoRA or full-parameter (`--training-mode lora|full`) TRL `SFTTrainer` warmup (`assistant_only_loss=True`) with step-based checkpoint saving every 50–100 steps (`--save-steps 50`, `--save-total-limit 4`, `--resume-from-checkpoint latest`).
- `scripts/train_grpo.py`: Batched multi-turn TRL `GRPOTrainer` + real token logprobs + Unsloth/HF training harness targeting **IBM Granite 4.2 8B** (`G=16` rollouts, Colab H100 80 GB) with step-based checkpoint saving every 50–100 steps (`--save-steps 50`, `--save-total-limit 4`, `--resume-from-checkpoint latest`).
- `scripts/eval_model.py`: Evaluates `oracle`, `always-escalate`, `openai-compat`, or `hf-local` backends with failure-mode diagnostics, status confusion matrix, per-finding-code F1, failed trajectory dumps, and the 12-case 6-category behavioral gateway matrix.
- `docs/H100_TRAINING_PLAYBOOK.md`: Complete 4-stage 200 H100-hour scaling and model comparison runbook.
- `adapters/`: Typed `DataBackend` Protocol with SQLite backend and integration stubs for PostgreSQL read-replica, Redis rolling 5-business-day lookahead cache, Salesforce FSC, and Orion Connect.
- `tests/test_zero_leak_sanitization.py`: Enforces zero proprietary names, legacy internal error prefixes, internal filenames, GUIDs, local machine paths, or secret literals.
