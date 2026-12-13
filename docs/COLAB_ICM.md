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
