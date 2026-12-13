---
description: Mandatory Google Colab GPU lifecycle, idle-shutdown, and checkpoint persistence rules.
trigger: always_on
---

# Colab GPU Lifecycle & Cost Guard

Every agent session using the `colab` CLI in this project MUST enforce these rules:

1. **Always name sessions explicitly:** `colab new -s <name> --gpu <GPU>` (never leave `-s` omitted).
2. **Stop immediately when idle:** Before pausing for user input, switching to local edits, or ending a turn after a GPU job finishes or fails, run:
   ```bash
   colab stop -s <name>
   colab sessions
   ```
   Confirm zero lingering active VMs remain.
3. **Prefer ephemeral `colab run`:** Use `colab run` (without `--keep`) for bounded one-shot smoke tests and eval runs so the VM tears down automatically even on failure.
4. **Never lose checkpoints to `/content`:** Persist `--output-dir` checkpoints (`--save-steps 50..100`) and eval reports to durable storage (`/content/drive/MyDrive/...`, GCS, or HuggingFace Hub) and verify sync before calling `colab stop`.
5. **Follow the full runbook:** See `docs/COLAB_ICM.md` for pre-flight, monitoring, and incident recovery procedures.
