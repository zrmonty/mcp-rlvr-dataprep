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
| `404` / "Session not found" | Colab backend pruned the VM | Run `colab sessions` to clear stale state, provision a fresh named session, re-mount durable storage, and resume with `--resume-from-checkpoint latest`. |
| Wedged kernel or OOM hang | GPU OOM or stuck subprocess | Run `colab restart-kernel -s <name>` (or `colab stop -s <name>` if not resuming immediately). |
| Local edit needed mid-workflow | Code fix required before next run | **Stop the VM first** (`colab stop -s <name>`), edit and test locally, then re-provision. |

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
