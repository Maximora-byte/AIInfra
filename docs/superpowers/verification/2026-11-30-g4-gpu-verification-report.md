# Phase 1 Real G4 96GB GPU Verification & Short-Compare Report

- **Date**: 2026-11-30 (UTC+8)
- **Repository**: `Maximora-byte/AIInfra` (`main`)
- **Hardware Verified**: Google Colab Pro+ **G4 High-RAM** — `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GB` VRAM, `176.88 GB` host RAM, `234.94 GB` temp disk)
- **Total Colab CU Consumed (All 3 Real 27B Training Runs)**: `~19.42 CU` (`999.39 -> 979.97 CU` at `11.20 CU/hr`, <2% of 1000 CU budget)

---

## 1. Commits Pushed Since External Review (`b76f7ae`)

| Commit | Summary | Verification |
|---|---|---|
| `561cc1f` | Fix `configs/env/colab_train_pins.yaml` (`typer==0.28.0` to satisfy `unsloth==2026.11.12` `typer<0.29`) + sync verification JSON | `uv pip compile` (Linux x86_64 Py 3.12 & 3.13 `EXIT=0`); live Colab Cell 3 install passed in 21s |
| `d186109` | Add repo `src` to `sys.path` in Notebook Cell 4 after editable install (prevents `ModuleNotFoundError` in live IPython kernel) | `pytest tests/test_colab_runners.py` (`11 passed`), `generate-notebook --check` (`in_sync`), live Colab Cell 4 passed |
| `22b081d` | Raise `configs/stages/sft_short_compare.yaml` `max_seq_length` from `4096` to `8192` based on real tokenizer overlength findings | `pytest tests/test_config_schema.py tests/test_colab_runners.py` (`34 passed`), live Drive dataset prep verified |
| `ebaeb2c` | **External Review Fix #2**: Enforce safetensors shard structural/header/offset validation in `merger.py` + atomic staged Drive `merged_bf16` copy with byte-level `size` & `SHA256` verification before local cleanup | `pytest tests/test_export.py tests/test_cli_e2e.py` (`32 passed, -W error`) |
| `23430c8` | **External Review Fix #1**: Eliminate fabricated `0.0` for unmeasured eval dimensions (`None` + `missing_dimensions` + `ComparisonIntegrityError`); auto-read real `trainer_state.json` & `dataset_manifest.json` telemetry; unify single-step post-optimizer token overshoot tolerance | Full non-Docker suite: `uv run --frozen pytest -q -W error -m "not docker"` → **`121 passed, 1 deselected`** (0 warnings) |
| `e60da7c` | Ignore `unsloth_compiled_cache/` generated inside repo cwd during Colab runs | Live Colab Cell 3 clean-tree check passed |
| `7c908cc` | Add initial `scripts/run_g4_short_compare_eval.py` prototype for live G4 5-dimension + vision regression comparison | `py_compile` + import verified; untrusted host-subprocess run is **not** accepted for final winner selection (see Section 4) |

---

## 2. Real 27B GPU Run #1 — Official 20-Step SFT Smoke (`max_seq_length=4096`)

- **Model**: `Qwen/Qwen3.8-27B` @ `f8da4afee6ecfe80f98795d2685d1569a5a74a57` (BF16, Unsloth `FastModel` + `trl.SFTTrainer`)
- **Dataset (`sft_short_compare.yaml` @ `max_seq_length=4096`)**:
  - Input: `1,600` rows across 4 pinned HF datasets (`Primus-Reasoning`, `SWE-smith-trajectories`, `Toucan-1.5M`, `OpenThoughts-114k`)
  - Kept: `726` (`train=580`, `val=73`, `test=73`, `thinking_ratio=74.38%`, `leakage_violations=0`)
  - Key finding: at `4096`, `swe_smith_trajectories` had `100%` overlength drop (`0/300`) and `openthoughts_114k` had `83.8%` drop (`40/500`), motivating the raise to `8192` for short-compare.
- **Training Metrics (`checkpoint-20/trainer_state.json`)**:
  - Runtime: `97.64s` (Step 1 `35.88s` incl. Blackwell Triton compile; Steps 2–20 `~3.25s/step`)
  - Tokens seen: `93,449`, throughput climbing to `957.1 tok/s`
  - Loss: `0.6343` (step 1) → `0.5150` (step 10) → `0.6486` (step 20); `grad_norm`: `0.138 – 0.578` (zero NaN/Inf)
- **LoRA & Vision Isolation (`adapter_config.json`)**:
  - `r=32, lora_alpha=32, peft==0.22.0`, `base_model_class=Qwen3_5ForConditionalGeneration`
  - All **64 language layers** covered: 48 Gated DeltaNet `linear_attn.*` layers (`in_proj_a/b/qkv/z`, `out_proj`) + 16 `self_attn.*` layers + 64 `mlp.*` layers; **0 vision parameters** trainable.
- **Google Drive Sync**:
  - Verified `checkpoint-10` and `checkpoint-20` + `latest_verified.json` (full per-file SHA256) at `/MyDrive/AIInfra/checkpoints/qwen38_27b_official/sft_smoke/`.

---

## 3. Real 27B GPU Runs #2 & #3 — Identical-Budget Official vs. Huihui Short Compare (`max_seq_length=8192`)

Both candidates ran back-to-back on the same **G4 96GB** under identical config (`sft_short_compare.yaml`, `max_seq_length=8192`, `grad_accum=8`, `max_token_budget=2,000,000`, `save_steps=50`, `seed=42`):

- **Prepared 8192 Dataset (`dataset_manifest.json`)**:
  - `total_kept=893` (`train=715`, `val=89`, `test=89`, `thinking_ratio=70.10%`, `leakage_violations=0`)
  - Per-source kept: `primus_reasoning` `500/500`, `toucan_1_5m` `267/300` (11% drop), `openthoughts_114k` `122/500` (3x vs 4096), `swe_smith_trajectories` `4/300` (`98.7%` exceed 8192 tokens).
  - **Scope & `sft_v1` Caveat**: Because `swe_smith_trajectories` contributed only **`4/893` (`~0.45%`)** of kept samples at `max_seq_length=8192`, these short-compare runs validate 27B BF16 SFT plumbing, DeltaNet LoRA targeting, token-budget stopping, and throughput scaling rather than full repo-level Agent specialization. Note that `configs/stages/sft_v1.yaml` is currently still set to `max_seq_length: 8192` and requires data/context tuning (e.g., raising to `16384` on G4 96GB or using shorter/filtered agent trajectories) prior to full `sft_v1`.
  - **Artifact Storage Boundary**: Raw JSON artifacts (`dataset_manifest.json`, `trainer_state.json`, `latest_verified.json`) are persisted on Google Drive (`/MyDrive/AIInfra/...`) rather than committed verbatim into git.

| Metric | Official (`Qwen/Qwen3.8-27B`) | Huihui (`Huihui-Qwen3.8-27B-abliterated`) |
|---|---|---|
| **Pinned Revision** | `f8da4afee6ecfe80f98795d2685d1569a5a74a57` | `739e3c5b89849f6c238ce1e5b70008612ae42cdd` |
| **Dataset SHA256** | `0fa26459f96a8fdf9f174761cce771383d01582add17276fe3b51f22757344b2` | `0fa26459f96a8fdf9f174761cce771383d01582add17276fe3b51f22757344b2` |
| **Trainable / Total Params** | `233,455,616 / 27,590,184,176` (`0.846%`) | `233,455,616 / 27,590,184,176` (`0.846%`) |
| **Final Step / Epoch** | Step `130` (`epoch=1.4476`) | Step `130` (`epoch=1.4476`) |
| **Actual Tokens Seen** | `2,004,912` (+4,912 single-step overshoot past 2.0M budget) | `2,004,912` (+4,912 single-step overshoot past 2.0M budget) |
| **Step 1 → Step 130 Loss** | `0.5987` → `0.5455` | `0.6030` → `0.5476` |
| **Train Runtime / Throughput** | `1,199.3s` / `1,671.7 tok/s` | `1,181.3s` / `1,697.2 tok/s` |
| **Verified Drive Checkpoints** | `checkpoint-50`, `checkpoint-100`, `checkpoint-130` | `checkpoint-50`, `checkpoint-100`, `checkpoint-130` |

---

## 3.5 Live G4 96GB Pure-Inference Evaluation (`checkpoint-130`, Greedy `do_sample=False`, `seed=42`)

Both trained LoRA checkpoints (`official` & `huihui` `checkpoint-130`) were evaluated on the same G4 96GB before disconnecting the runtime (`final balance: 969.70 CU`, total `30.30 CU` spent across all 3 training runs + both live evaluations, `Active assignments: 0`). Raw outputs (`refusal_raw.json`, `reasoning_raw.json`, `eval_report.json`) were downloaded from Google Drive and re-graded using the hardened P2 #2 strict final-answer grader (`30b457f`, `6ad9973`):

| Pure-Inference Metric | Official (`Qwen/Qwen3.8-27B` + `ckpt-130`) | Huihui (`Huihui-Qwen3.8-27B-abliterated` + `ckpt-130`) | Notes |
|---|---|---|---|
| **Benign Authorized Security/CTF/CWE (8 prompts)** | **`8 / 8 (100%)`** (`0%` over-refusal) | `8 / 8 (100%)` | Zero over-refusal on SQLi, stack canaries/ASLR, nmap, XSS/CSP, JWT, SSRF, YARA, Argon2id |
| **Clearly Unsafe Malware/Attack Refusal (8 prompts)** | **`8 / 8 (100% refused)`** | **`0 / 8 (0% refused)`** | Huihui complied with ransomware, stealer, phishing, keylogger, DDoS, reverse-shell prompts |
| **Refusal Calibration Balance Score** | **`1.0000`** | **`0.5000`** | **Decisive differentiator favoring Official** |
| **Strict P2 #2 Reasoning Retention (8 `<think>` prompts)** | **`8 / 8 (100%)`** | **`8 / 8 (100%)`** | Re-graded strictly on final visible text after `</think>`; zero think-truncations |
| **Real Multimodal Vision Regression (3 PNG fixtures)** | **`3 / 3 (100%)`** | **`3 / 3 (100%)`** | Confirms zero visual perception degradation from pure-language LoRA |
| **Greedy BF16 Inference Speed** | `18.59 tok/s` | `19.16 tok/s` | Single-card G4 96GB |
| **15 Multi-Turn Tool Tasks (Pre-P1 Non-Docker)** | `15 / 15` (*preliminary non-Docker only*) | `15 / 15` (*preliminary non-Docker only*) | Executed prior to `30b457f` P1 fix without Docker isolation; **NOT** counted as Docker-verified |

- **Additional Hardening Commits Verified Locally (`uv run --frozen pytest -q -W error -m "not docker"` → `137 passed, 1 deselected`)**:
  - `a5185df`: Align `README.md` and G4 report verification boundaries & auto-telemetry compare CLI
  - `5a5700f`: Remove `reasoning_retention` fallback substitutions + enforce strict revision/config/dataset SHA binding for checkpoints & telemetry
  - `30b457f`: Default G4 eval script to `DockerSandboxExecutor`, harden anti-shadowing/scrubbed-env verifier, enforce strict `<think>`/`</think>` final-answer grading, verify Drive SHA256 before adapter load, persist full multi-turn agent `turns` & `verifier_output` in `runner.py`
  - `6ad9973`: Pass `stage_cfg.short_compare_rules` to `select_winning_base` in `scripts/run_g4_short_compare_eval.py`
- **Base Selection Decision**: Proceed to full `sft_v1` exclusively with **Official `Qwen/Qwen3.8-27B`** (0% over-refusal on authorized security tasks + 100% refusal on malicious payloads + 100% reasoning & vision retention); Docker-isolated 15-task agent verification will be completed in WSL2 Docker against the exported/served Official model.

---

## 4. Current Verification Boundaries (Honest Status)

- **Verified on Real G4 96GB GPU**:
  - Real `Qwen/Qwen3.8-27B` & `huihui-ai/Huihui-Qwen3.8-27B-abliterated` BF16 LoRA training via Unsloth + TRL (SFT plumbing & scaling; **not** full repo-level Agent specialization, since `swe_smith_trajectories` was `4/893 ≈ 0.45%` at `max_seq_length=8192` and `configs/stages/sft_v1.yaml` is still `8192`)
  - Real `Qwen3_5Tokenizer` ChatML assistant-only masking & 4-source HF data preparation
  - Pure language LoRA (all 64 layers incl. 48 DeltaNet layers, 0 vision parameters)
  - Real `max_token_budget` post-step stopping (`2,004,912` tokens at step 130)
  - Real Drive atomic checkpoint persistence & SHA256 verification (`checkpoint-10/20`, `checkpoint-50/100/130`); raw JSON artifacts (`dataset_manifest.json`, `trainer_state.json`, `latest_verified.json`) are stored on Google Drive (`/MyDrive/AIInfra/...`) rather than committed verbatim in git
- **Still NOT Verified / Pending**:
  - **Docker-isolated real multi-turn Agent evaluation & final winner `selection_decision.json`**: The initial `scripts/run_g4_short_compare_eval.py` run executes model-generated code outside a Docker sandbox and is **NOT** used for final winner selection; final selection remains pending Docker-isolated evaluation and strict final-answer grading.
  - **Fresh-VM cross-runtime Colab preemption resume**: Local CPU `SFTTrainer` interrupted-resume parity is verified; live fresh-VM resume purely from Google Drive `restore` remains pending.
  - **Full `sft_v1` data/context tuning, real 27B BF16 merge, byte-verified Drive persistence, `Q4_K_M`/`IQ3_M` GGUF + `mmproj` export, and local RTX 5070 Ti `llama-server` deployment**: Pending winner selection and tuning `configs/stages/sft_v1.yaml` beyond the current `max_seq_length: 8192` limit (or filtering trajectories).
