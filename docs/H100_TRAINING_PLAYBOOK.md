# 200 H100-Hour RIA Powerhouse Training Playbook

Operational runbook mapping the 200 H100-hour compute budget cleanly to commands implemented in `scripts/generate_dataset.py`, `scripts/train_sft.py`, `scripts/train_grpo.py`, and `scripts/eval_model.py`.

Every long GPU run defaults to saving rolling step checkpoints every 50 optimizer steps (`--save-steps 50 --save-total-limit 4`) and supports instant resumption via `--resume-from-checkpoint latest`.

## Colab Lifecycle & Idle-Shutdown Policy

Follow [COLAB_ICM.md](COLAB_ICM.md) on every Colab session:
- Always name sessions (`colab new -s <name> --gpu G4` or `--gpu H100`), write checkpoints to durable Google Drive storage (`/content/drive/MyDrive/mcp-rlvr/outputs/...`), and pass `--max-wall-time-hours 22.0` so training saves a final checkpoint and winds down cleanly 2 hours before Colab's 24-hour runtime cutoff.
- **Always stop the VM immediately** when a stage finishes, fails, winds down, or pauses (`colab stop -s <name>`) and verify zero lingering runtimes with `colab sessions`.
- **Granite 4.2 8B defaults:** `transformers>=4.57.1`, `temperature=1.0`, `top_p=0.95`, `--reasoning-effort low --rollout-max-new-tokens 1024` (verified in Phase B on 96 GB Blackwell `G4` for fast rollouts with `0%` clipping), automatic `<|fim_pad|>` EOS-loss protection, and `--no-unsloth` fallback to native `GraniteForCausalLM` + PEFT.

---

## Stage 1: Baseline & Failure-Mode Error Analysis (~15–25 H100 hrs)

Train a fast SFT warmup + GRPO LoRA baseline on the current `3,000` core enterprise-aligned scenarios and diagnose concrete failure modes before scaling compute.

```powershell
# 1. Generate the 3,000-train / 300-eval core_8 baseline
uv run python scripts/generate_dataset.py --train-count 3000 --eval-count 300 --domain-pack core_8

# 2. SFT warmup on Granite 4.2 8B (~187 steps/epoch, saves checkpoints every 50 steps)
uv run python scripts/train_sft.py `
  --model-name ibm-granite/granite-4.2-8b `
  --training-mode lora `
  --domain-pack core_8 `
  --train-jsonl data/train_scenarios.jsonl `
  --output-dir outputs/s1-granite-sft `
  --save-steps 50

# 3. Multi-turn batched GRPO RLVR (G=8, rollout_batch_size=8, DAPO beta=0.0, low-effort 1024 tok cap)
uv run python scripts/train_grpo.py `
  --model-name outputs/s1-granite-sft `
  --training-mode lora `
  --domain-pack core_8 `
  --beta 0.0 `
  --reasoning-effort low `
  --rollout-max-new-tokens 1024 `
  --num-generations 8 `
  --per-device-train-batch-size 2 `
  --gradient-accumulation-steps 4 `
  --rollout-batch-size 8 `
  --train-jsonl data/train_scenarios.jsonl `
  --output-dir outputs/s1-granite-grpo `
  --save-steps 50

# 4. Run full diagnostic error analysis (confusion matrix, per-code F1, failure dump JSONL)
uv run python scripts/eval_model.py `
  --backend hf-local `
  --model ibm-granite/granite-4.2-8b `
  --adapter-path outputs/s1-granite-grpo `
  --eval-jsonl data/eval_scenarios.jsonl `
  --domain-pack core_8 `
  --reasoning-effort low `
  --max-new-tokens 1024 `
  --failure-dump-jsonl outputs/s1_failures.jsonl `
  --out-json outputs/s1_eval.json
```

Inspect `outputs/s1_eval.json` (`failure_mode_counts`, `per_finding_code_metrics`, `by_trap_tag_mean_reward`, `turn_limit_exceeded_rate`) and `outputs/s1_failures.jsonl` to identify weak trap families, grounding misses, or multi-turn duplicate loops.

---

## Stage 2: Scale Scenario Diversity, Compound Traps & Strict OOD Eval (~60–80 H100 hrs)

Scale unique seeded scenarios to `30,000+` rather than overfitting multiple epochs on `3,000` seeds, with `2–4` simultaneous findings per household (`--compound-traps`), realistic messy advisor shorthand/email/Slack/typo variations (`--skinner advisor_diverse`), and a strictly disjoint 2027 OOD eval split (`--ood-count 600`).

```powershell
uv run python scripts/generate_dataset.py `
  --output-dir data/v2_compound_core8 `
  --train-count 30000 `
  --eval-count 600 `
  --ood-count 600 `
  --domain-pack core_8 `
  --compound-traps `
  --skinner advisor_diverse `
  --workers 8

# Train Granite 4.2 8B on diverse 30k set with 50-step rolling checkpoints
uv run python scripts/train_sft.py `
  --model-name ibm-granite/granite-4.2-8b `
  --domain-pack core_8 `
  --train-jsonl data/v2_compound_core8/train_scenarios.jsonl `
  --output-dir outputs/s2-granite-sft `
  --save-steps 100

uv run python scripts/train_grpo.py `
  --model-name outputs/s2-granite-sft `
  --domain-pack core_8 `
  --beta 0.0 `
  --num-generations 16 `
  --rollout-batch-size 8 `
  --train-jsonl data/v2_compound_core8/train_scenarios.jsonl `
  --output-dir outputs/s2-granite-grpo `
  --save-steps 75 `
  --resume-from-checkpoint latest
```

---

## Stage 3: Broaden RIA Domain Coverage with `ria_extended` (~60–80 H100 hrs)

Enable the opt-in 13-tool / 19-finding-code specialist domain pack (`--domain-pack ria_extended`), adding:
1. Tax-loss harvesting & 30-day IRS Section 1091 cross-account wash-sale checks (`WASH_SALE_RISK_DETECTED`)
2. Investment Policy Statement (IPS) single-stock, sector cap, cash floor & restricted ticker audits (`IPS_CONCENTRATION_OR_RESTRICTION_BREACH`)
3. CRM beneficiary & estate readiness checks (`BENEFICIARY_OR_ESTATE_GAP`)
4. Orion advisory fee billing `Decimal` bps reconciliation (`FEE_BILLING_RECONCILIATION_DISCREPANCY`)
5. Form ADV Part 2A, Form CRS & Reg BI rollover compliance (`REG_BI_ADV_DISCLOSURE_GAP`)

```powershell
uv run python scripts/generate_dataset.py `
  --output-dir data/v3_ria_extended `
  --train-count 35000 `
  --eval-count 600 `
  --ood-count 600 `
  --domain-pack ria_extended `
  --compound-traps `
  --skinner advisor_diverse `
  --workers 8

uv run python scripts/train_sft.py `
  --model-name ibm-granite/granite-4.2-8b `
  --domain-pack ria_extended `
  --train-jsonl data/v3_ria_extended/train_scenarios.jsonl `
  --output-dir outputs/s3-granite-ria-sft `
  --save-steps 100

uv run python scripts/train_grpo.py `
  --model-name outputs/s3-granite-ria-sft `
  --domain-pack ria_extended `
  --beta 0.0 `
  --num-generations 16 `
  --rollout-batch-size 8 `
  --train-jsonl data/v3_ria_extended/train_scenarios.jsonl `
  --output-dir outputs/s3-granite-ria-grpo `
  --save-steps 75 `
  --resume-from-checkpoint latest
```

---

## Stage 4: LoRA vs. Full-Parameter Fine-Tuning & Multi-Base OOD Comparison (~25–40 H100 hrs)

Compare LoRA against full-parameter optimization (`--training-mode full` with gradient checkpointing + 8-bit AdamW) and benchmark **IBM Granite 4.2 8B** against peer 4B–8B models strictly on the held-out 2027 OOD set (`eval_ood_scenarios.jsonl`).

```powershell
# Full-parameter fine-tuning run on Granite 4.2 8B
uv run python scripts/train_sft.py `
  --model-name ibm-granite/granite-4.2-8b `
  --training-mode full `
  --domain-pack ria_extended `
  --learning-rate 1e-5 `
  --train-jsonl data/v3_ria_extended/train_scenarios.jsonl `
  --output-dir outputs/s4-granite-full-sft `
  --save-steps 100

uv run python scripts/train_grpo.py `
  --model-name outputs/s4-granite-full-sft `
  --training-mode full `
  --domain-pack ria_extended `
  --learning-rate 2e-6 `
  --num-generations 16 `
  --rollout-batch-size 16 `
  --train-jsonl data/v3_ria_extended/train_scenarios.jsonl `
  --output-dir outputs/s4-granite-full-grpo `
  --save-steps 75

# Peer base comparison (e.g., Qwen3-8B / Llama-3.1-8B-Instruct) with XML tool calls
uv run python scripts/train_sft.py `
  --model-name Qwen/Qwen3-8B `
  --training-mode lora `
  --domain-pack ria_extended `
  --tool-call-format xml `
  --train-jsonl data/v3_ria_extended/train_scenarios.jsonl `
  --output-dir outputs/s4-qwen3-sft `
  --save-steps 100

# Compare every candidate strictly on the 2027 OOD eval set
uv run python scripts/eval_model.py `
  --backend hf-local `
  --model outputs/s4-granite-full-grpo `
  --eval-jsonl data/v3_ria_extended/eval_ood_scenarios.jsonl `
  --domain-pack ria_extended `
  --out-json outputs/s4_ood_granite_full.json
```
