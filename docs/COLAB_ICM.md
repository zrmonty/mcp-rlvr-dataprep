# Colab ICM — Instruction, Context & Cost-Management Runbook

Operational Instruction & Context Module (ICM) governing all Google Colab GPU/CPU sessions for `mcp-rlvr-dataprep`. Every agent and human operator MUST follow this runbook whenever provisioning or operating a Colab runtime.

---

## 1. Hard Cost-Safety Invariants

1. **Zero idle VMs:** A Colab session is a billable VM for as long as its kernel stays alive. **Immediately stop the VM** (`colab stop -s <name>`) the moment active GPU execution finishes, fails, pauses for local code edits, or waits on a user decision.
2. **Explicit session names only:** Always pass `-s <name>` (e.g., `colab new -s ria-h100 --gpu H100`). Never rely on auto-generated hex session IDs.
3. **Prefer ephemeral execution for short jobs:** For bounded one-shot smoke tests or evaluations, use `colab run --gpu <GPU> -s <name> <script.py>` (without `--keep`), which provisions, executes, and automatically tears down the VM even if the script errors.
4. **Verify teardown every time:** Always run `colab sessions` after `colab stop -s <name>` and confirm zero unexpected active runtimes remain before finishing a turn.
5. **Never rely on ephemeral `/content` for checkpoints:** Colab `/content` storage is destroyed when a VM is stopped or pruned. Always write training outputs and eval reports to durable storage (mounted Google Drive `/content/drive/MyDrive/...`, GCS, or HuggingFace Hub) and confirm files are saved before teardown.

---

## 2. Pre-Flight Checklist (Before Provisioning an H100)

1. **Verify CLI auth:** Check `colab whoami` (or `colab --auth=adc sessions` when using Application Default Credentials).
2. **Confirm local code & tests are green first:** Never debug local syntax, schema, or pytest failures while an H100 VM is running. Run `uv run ruff check .` and `uv run pytest` locally first.
3. **Prepare durable storage:** For long runs, mount Drive interactively (`colab drivemount -s <name>` from a human terminal) or configure GCS/HF Hub upload targets before launching training.
4. **Run a 5–10 minute smoke test first:** Before launching a multi-hour Stage 1–4 run:
   - Verify HuggingFace model access and GPU deps (`uv sync --extra train`, `unsloth`, `bitsandbytes`).
   - Run zero-shot baseline eval on `data/eval_scenarios.jsonl` (`scripts/eval.py --backend hf-local ...`).
   - Run a tiny 20-row SFT + GRPO smoke pass to confirm live `trl` / `unsloth` / chat-template compatibility.

---

## 3. Active Run Monitoring & Checkpoint Handoff

- **Rolling checkpoints:** Always keep `--save-steps 50` (bounded `50..100`) and `--save-total-limit 4` pointed at durable storage.
- **Resume after preemption:** Re-provision a named session, re-mount durable storage, and pass `--resume-from-checkpoint latest` to `scripts/train_sft.py` or `scripts/train_grpo.py`.
- **Artifact extraction before stop:** Pull or confirm durable copies of:
  - Latest `checkpoint-*` directory / adapter weights
  - `eval.json` telemetry (`stage1_schema_fail_pct`, `stage2a_grounding_fail_pct`, `stage2b_compliance_fail_pct`, `macro_f1`, `stage4_duplicate_loop_rate`)
  - `eval_failures.jsonl` (lowest-reward diagnostic dump)

---

## 3a. 24-Hour Runtime Limit & Graceful Wind-Down Relay

Google Colab enforces a hard **24-hour** maximum runtime per VM session. Never let a training job get hard-killed mid-step at hour 24:

1. Always pass `--max-wall-time-hours 22.0` (leaving a 2-hour safety buffer before the 24-hour cutoff) alongside `--save-steps 50` and `--output-dir /content/drive/MyDrive/mcp-rlvr/outputs/<run>`:
   ```bash
   uv run python scripts/train_grpo.py \
     --model-name /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-sft \
     --output-dir /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-grpo \
     --save-steps 50 \
     --max-wall-time-hours 22.0 \
     --resume-from-checkpoint latest
   ```
2. At hour 22, `WallTimeGuard` sets `control.should_save = True` and `control.should_training_stop = True`, writes a clean `checkpoint-<step>` (weights + optimizer + scheduler + RNG state) to Google Drive, logs `{"event": "wall_time_wind_down", ...}`, and exits cleanly.
3. Immediately stop the VM (`colab stop -s <name>`) and verify `colab sessions` is empty.
4. Start the next Colab session, re-mount Drive, and re-run the exact same command with `--resume-from-checkpoint latest` to continue from the exact saved optimizer step.

---

## 3b. Google Drive Storage Layout

When Google Drive is mounted inside a Colab VM (`colab drivemount -s <name>` or `drive.mount('/content/drive')`), your Drive root maps directly as:

- **Inside Colab VM:** `/content/drive/MyDrive/mcp-rlvr/`
- **In Google Drive Web UI:** `My Drive > mcp-rlvr`

Recommended directory layout:
- `/content/drive/MyDrive/mcp-rlvr/data/` — datasets (`train_scenarios.jsonl`, `eval_scenarios.jsonl`, `eval_ood_scenarios.jsonl`)
- `/content/drive/MyDrive/mcp-rlvr/outputs/<run>/` — rolling `checkpoint-*` folders and final adapter/model weights
- `/content/drive/MyDrive/mcp-rlvr/evals/` — `s0_base_eval.json`, `s1_eval.json`, `s1_failures.jsonl`

Storage budget guidance:
- **LoRA runs** (`--training-mode lora`, `--save-total-limit 4`): ~`150–350 MB` per checkpoint (~`1–1.5 GB` total).
- **Full-parameter runs** (`--training-mode full`, 8B weights + 8-bit AdamW state): ~`25–32 GB` per checkpoint — set `--save-total-limit 2` (~`50–65 GB` total) and confirm `100 GB+` free Drive quota first.

---

## 4. Incident & Recovery Playbook

| Symptom | Likely Cause | Action |
| :--- | :--- | :--- |
| `401` / `403` on `colab` CLI | Expired token or missing OAuth/ADC scopes | Re-authenticate (`colab whoami` to inspect; for ADC, re-mint with `openid`, `cloud-platform`, `userinfo.email`, and `colaboratory` scopes). Do not run `colab auth` to fix CLI auth. |
| `400` on `colab new --gpu H100` | Account tier or temporary H100 quota unavailable | Fall back to `--gpu A100` / `--gpu L4` / `--gpu T4` or retry later. Never pass an unrecognized GPU label. |
| `404` / "Session not found" | Colab backend pruned the VM (or idle-reaped after ~30–40 min because long jobs ran via detached SSH/`nohup` while the Jupyter kernel sat `IDLE`) | Run `colab sessions` to clear stale state, provision a fresh named session, re-mount Drive, launch via **`colab exec --timeout 0 -f <runner.py>`** (keeping the Jupyter kernel `BUSY`), and resume with `--resume-from-checkpoint latest`. |
| Wedged kernel or OOM hang | GPU OOM or stuck subprocess | Run `colab restart-kernel -s <name>` (or `colab stop -s <name>` if not resuming immediately). |
| Local edit needed mid-workflow | Code fix required before next run | **Stop the VM first** (`colab stop -s <name>`), edit and test locally, then re-provision. |
| `PermissionError: [WinError 5]` on `settings.json.lock` / `sessions.json.lock` | Earlier elevated (Administrator) `colab` run created owner-only `0o600` lock files under `~/.config/colab-cli` | From an elevated PowerShell prompt, run `Remove-Item -Force "$HOME\.config\colab-cli\*.lock"`, then re-verify `colab sessions` and `colab usage` from your normal shell. |

---

## 5. Mandatory Teardown Gate

Run these two commands at the end of every Colab workflow (and whenever pausing for user input):

```bash
colab stop -s <name>
colab sessions
```

Only report completion once `colab sessions` confirms the runtime is stopped and all required checkpoints/eval files are persisted off `/content`.

---

## 6. Granite 4.2 8B Compatibility Notes

- **Minimum `transformers` version:** `transformers>=4.57.1` (`ibm-granite/granite-4.2-8b` uses `GraniteForCausalLM` with `rope_parameters` and `attention_multiplier=0.0078125`).
- **EOS-loss protection:** Granite 4.2 ships with `pad_token == eos_token == "<|im_end|>"` (`100257`). `configure_tokenizer_for_training()` automatically switches `pad_token` to `<|fim_pad|>` (`100261`) so `SFTTrainer` computes real loss on `<|im_end|>` without resizing embeddings, sets `padding_side="right"` for SFT / `"left"` for GRPO/eval, and clamps `model_max_length=1e30`.
- **Official decoding recipe:** IBM recommends `temperature=1.0`, `top_p=0.95`, `do_sample=True` across all tasks (avoiding greedy `<think>` loops). Use `--reasoning-effort low` if multi-turn thoughts approach `--rollout-max-new-tokens`.
- **Unsloth escape hatch:** Pass `--no-unsloth` to `scripts/train_sft.py` or `scripts/train_grpo.py` to force native HuggingFace `GraniteForCausalLM` + `peft.LoraConfig` if Unsloth conflicts with Granite 4.2's muP attention scaling.
- **vLLM / SGLang serving:** Use `--reasoning-parser granite_thinking_parser --tool-call-parser qwen3_coder`; `scripts/eval.py --backend openai-compat` automatically reconstructs `reasoning_content` + `tool_calls`.

---

## 7. H100 Smoke Test & Stage 1 Execution Plan

**Pre-flight verification & Phase B smoke status (verified on Colab `G4`, `NVIDIA RTX PRO 6000 Blackwell`, `94.97 GB` VRAM):**
- **Pre-flight fixes verified:** schema/enum-complete system prompt, exact on-policy multi-turn GRPO token prefixes, chunked no-grad forward-pass logprobs (no ~13 GB fp32 `scores` VRAM spike), tag-preserving decode, `trl>=0.27` + `env_mask` startup guard, automatic `beta=0.0` KL guard on unmerged PEFT SFT adapters (preventing TRL `disable_adapter()` from pulling back toward the pre-SFT base model), GRPO `domain_pack` mismatch guard, monotonic Stage 1 (`-1.0`) < Stage 2 (`-0.5`) rewards, expanded RIA acronym allowlist, core-sentence paraphrasing in `AdvisorLinguisticSkinner`, part-file multi-worker dataset generation, eval stderr progress telemetry, and SFT `--tool-call-format` re-rendering.
- **Phase B live GPU smoke verified:** `uv sync --extra train` (`torch 2.15.0+cu132`, `transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`), live Granite 4.2 `<|fim_pad|>` + `ensure_assistant_generation_tags=True` (`20/20` assistant-only SFT labels), 20-row SFT (`28.3s`), 2×4 GRPO (`87.8s`, `frac_reward_zero_std=0`), and 3-row low-effort `s0` eval (`18.3s/row`). **Kernel-keepalive rule:** Always launch multi-hour runs inside the Jupyter kernel via `colab exec -s <name> --timeout 0 -f <runner.py>` (with periodic heartbeats) — never detach long jobs solely via SSH `nohup`/`setsid` while leaving the Jupyter kernel `IDLE`, or Colab's idle reaper will terminate the VM after ~35 min even at high GPU utilization.
- **Recommended Stage 1 datasets:** `data/train_scenarios.jsonl` (`3,000` rows, seeds `10000..12999`), `data/eval_scenarios.jsonl` (`300` rows, seeds `1000..1299`), and `data/eval_ood_scenarios.jsonl` (`300` rows, seeds `3000..3299`, 2027 OOD dates/styles) — `core_8`, `--compound-traps --skinner advisor_diverse`, zero seed overlap, zero PII hits, Granite `<function=...>` + intermediate `<think>`.

### Phase A — Pre-Flight & Repo Packaging (Local, 0 CU)
1. Confirm CLI auth, balance, and zero lingering runtimes:
   ```powershell
   colab whoami
   colab sessions
   colab usage
   ```
2. Package code cleanly for Colab (either `git clone` from GitHub, or bundle offline):
   ```powershell
   git bundle create repo.bundle --all
   ```

### Phase B — 5–10 Minute H100 Smoke Test (No Drive Mount Needed)
Goal: validate live `ibm-granite/granite-4.2-8b` download, `trl>=0.27` `env_mask` check, real `chat_template.jinja` patching, VRAM headroom, and live H100 `CU/hr` + tokens/sec before committing to Stage 1.

1. Provision named session and record exact live burn rate:
   ```powershell
   colab new -s ria-h100-smoke --gpu H100
   colab usage
   colab ssh -s ria-h100-smoke -- "nvidia-smi"
   ```
2. Clone or upload `repo.bundle` into `/content/mcp-rlvr`, install GPU deps (`uv sync --extra train` + optional `unsloth` / `bitsandbytes`), verify `uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"`, and upload small 20-row smoke subsets (`/content/smoke_train.jsonl` & `/content/smoke_eval.jsonl`) since `data/*.jsonl` is gitignored.
3. Run bounded smoke checks inside `/content/mcp-rlvr`:
   - 10-row zero-shot baseline eval (`scripts/eval.py --backend hf-local --model ibm-granite/granite-4.2-8b --eval-jsonl /content/smoke_eval.jsonl --limit 10 --out-json /content/s0_smoke_eval.json`) — record wall time to estimate 300-row sequential eval cost
   - 20-row SFT smoke (`scripts/train_sft.py --train-jsonl /content/smoke_train.jsonl --num-train-epochs 1 --save-steps 50 --output-dir /content/smoke-sft`)
   - Tiny GRPO smoke (`scripts/train_grpo.py --model-name /content/smoke-sft --train-jsonl /content/smoke_train.jsonl --beta 0.0 --num-generations 4 --per-device-train-batch-size 2 --gradient-accumulation-steps 2 --rollout-batch-size 4 --output-dir /content/smoke-grpo`) — verify live `verify_trl_grpo_rollout_support`, exact prefix alignment, peak VRAM, and throughput (tok/s) to choose `--rollout-batch-size` (`4`/`8`), `--num-generations` (`8`/`16`), and `--reasoning-effort` (`full` vs `low`) for Stage 1.
4. Download `/content/s0_smoke_eval.json` locally and **immediately tear down** before analyzing:
   ```powershell
   colab download -s ria-h100-smoke /content/s0_smoke_eval.json ./outputs/s0_smoke_eval.json
   colab stop -s ria-h100-smoke
   colab sessions
   ```

### Phase C — Stage 1 Full Baseline (`core_8`, 3,000 Train / 300 ID Eval / 300 OOD Eval, ~38–48 `G4` hrs)
Launch on `--gpu G4` (96 GB Blackwell) or `--gpu H100` (80 GB) **inside the Jupyter kernel via `colab exec -s ria-g4-s1 --timeout 0 -f <relay.py>`** (so the kernel stays `BUSY` and Colab's idle reaper never terminates the VM):

1. Provision named session and mount durable Google Drive (human terminal step, ~5s):
   ```powershell
   colab new -s ria-g4-s1 --gpu G4
   colab drivemount -s ria-g4-s1
   ```
2. Clone code into fast local `/content/mcp-rlvr`, copy `/content/drive/MyDrive/mcp-rlvr/data/*.jsonl` to fast local `/content/data/`, and stamp commit SHA into Drive output directories:
   ```bash
   mkdir -p /content/drive/MyDrive/mcp-rlvr/{data,evals,logs,outputs/s1-granite-sft,outputs/s1-granite-grpo}
   git -C /content/mcp-rlvr rev-parse HEAD > /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-sft/commit.txt
   git -C /content/mcp-rlvr rev-parse HEAD > /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-grpo/commit.txt
   ```
3. **SFT warmup first (2 epochs, LoRA `r=32`, LR `1e-4`, cosine, 50-step Drive checkpoints, ~1.7 hrs):** land durable SFT checkpoints onto Drive within ~15 min of starting:
   ```bash
   uv run python scripts/train_sft.py \
     --model-name ibm-granite/granite-4.2-8b \
     --training-mode lora \
     --domain-pack core_8 \
     --tool-call-format granite \
     --train-jsonl /content/data/train_scenarios.jsonl \
     --output-dir /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-sft \
     --save-steps 50 \
     --max-wall-time-hours 21.5 \
     --resume-from-checkpoint latest
   ```
4. **Post-SFT checkpoint eval (`s1_sft_eval.json`, ~1.5 hrs):** run `eval.py --model /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-sft --reasoning-effort low --max-new-tokens 1024` to verify SFT lifted Stage 1/Stage 2 rates before starting GRPO.
5. **Multi-turn GRPO RLVR (`G=8`, DAPO clip-higher + `--beta 0.0`, `--reasoning-effort low --rollout-max-new-tokens 1024`, 50-step Drive checkpoints, 21.5h total VM wind-down relay, ~35–45 hrs):**
   ```bash
   uv run python scripts/train_grpo.py \
     --model-name /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-sft \
     --training-mode lora \
     --domain-pack core_8 \
     --tool-call-format granite \
     --beta 0.0 \
     --reasoning-effort low \
     --rollout-max-new-tokens 1024 \
     --num-generations 8 \
     --per-device-train-batch-size 2 \
     --gradient-accumulation-steps 4 \
     --rollout-batch-size 8 \
     --train-jsonl /content/data/train_scenarios.jsonl \
     --output-dir /content/drive/MyDrive/mcp-rlvr/outputs/s1-granite-grpo \
     --save-steps 50 \
     --max-wall-time-hours <remaining_hours> \
     --resume-from-checkpoint latest
   ```
   *(On 96 GB `G4`, `G=8, bs=2, ga=4, rollout_batch_size=8` completes 1 full epoch in ~2 × 21.5h Drive relays with `frac_reward_zero_std=0` verified in Phase B; resume Relay 2 with the exact same command.)*
6. **Baseline `s0` + Post-GRPO diagnostic evals (ID + 2027 OOD):** run `eval.py --reasoning-effort low --max-new-tokens 1024` for `s0_base_eval.json`, `s1_grpo_eval.json`, and `s1_grpo_ood_eval.json` into `/content/drive/MyDrive/mcp-rlvr/evals/`.
7. **Mandatory Teardown Gate:** Confirm all checkpoints & eval JSONs are flushed on Drive, then stop and verify:
   ```powershell
   colab stop -s ria-g4-s1
   colab sessions
   colab usage
   ```

### Go / No-Go Gate Before Stage 2 (30k Compound + Diverse + OOD)
- Only proceed to Stage 2 after reviewing `s1_grpo_eval.json` & `s1_grpo_failures.jsonl` offline (with 0 active VMs) and confirming:
  - Stage 1 schema fail `< 1%`, Stage 2a/2b fail `< 2%`, and clear reward/F1 gain from `s0 → s1-sft → s1-grpo`.
  - Measured rollout throughput fits the remaining compute-unit budget (or switch to `G=8` / `--reasoning-effort low` / vLLM-backed rollouts before scaling to 30,000 seeds).
