# AIInfra — Qwen3.8-27B Training, Evaluation & Multimodal Export Infrastructure

Reproducible infrastructure for fine-tuning, checkpoint-resuming, sandbox-evaluating, and exporting **`Qwen/Qwen3.8-27B`** and **`huihui-ai/Huihui-Qwen3.8-27B-abliterated`** using Google Colab (G4/H100/A100), primary Google Drive checkpoint storage (`/content/drive/MyDrive/AIInfra`), and local RTX 5070 Ti `llama.cpp` GGUF inference.

> **Verification Honesty Notice**
> Local offline unit tests, mock evaluation checks, and CPU micro-training tests verify code contracts, schemas, Qwen3.8 XML formatting, DeltaNet LoRA targeting, Drive snapshot verification logic, and resource preflight math. **Green offline/mock suites do NOT verify real 27B GPU training, real Colab preemption resume, real HF Hub dataset fetches, or real 27B GGUF/mmproj export.** Those remain pending live Colab GPU and local RTX 5070 Ti runs (see Section 3 below).

---

## Architecture & Key Safeguards

- **Locked Local Environment vs. Pinned Colab Stack**:
  - Local development/testing uses `uv.lock` (`uv sync --locked --extra dev`): CPU PyTorch (`pytorch-cpu` index with `explicit = true`) is strictly isolated to `extra = "dev"` via `[tool.uv] conflicts = [[{ extra = "dev" }, { extra = "train" }]]`, alongside Pydantic v2, PyYAML, Typer, Pillow, pytest, and `transformers`/`trl`/`peft`/`accelerate`/`datasets`/`safetensors` for real `SFTTrainer` CPU integration testing.
  - Colab CUDA dependencies (`torch==2.14.1`, `unsloth`, `unsloth_zoo`, `transformers`, `trl`, `peft`, `accelerate`, `datasets`, plus CLI runtime pins `typer`, `pydantic`, `pyyaml`, `pillow`) are pinned separately in `configs/env/colab_train_pins.yaml` and consumed verbatim by both `notebooks/colab_runner.ipynb` and `aiinfra colab-launch` (`colab install`, with zero `pytorch-cpu` or `--extra dev` references).
- **Immutable Pins, Live-Run Blocking Gates & Verified SHAs (`src/aiinfra/config_schema.py`)**:
  - Model and dataset `revision` values must match `^[0-9a-f]{7,40}$` at schema parse time (rejecting mutable refs such as `main`, `master`, `HEAD`, `latest`).
  - Live execution entry points (`colab-launch`, `train` without `--cpu-micro-smoke`, `prepare-data` without `--fixture-dir`, `export` without `--dry-run-preflight`, and HF `load_dataset`) call `assert_verified_for_live_run` / `assert_source_verified_for_live_download` **before** GPU allocation or downloads, requiring full 40-char SHAs (`^[0-9a-f]{40}$`), rejecting repeated-character placeholder digests, and requiring `revision_verified: true` (plus `template_sha256_verified: true` on models). Offline fixture modes (`--cpu-micro-smoke`, `--fixture-dir`, `local/*`) are explicitly tagged `execution_mode: "offline_fixture"`.
  - Online-verified 40-char HF commit SHAs, raw `chat_template.jinja` SHA-256 (`c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`, `8952` bytes), and PyPI package pins are backfilled in `configs/models/*.yaml`, `configs/data/sft_v1_mix.yaml`, and `configs/data/sft_short_compare.yaml`, and recorded in `docs/superpowers/verification/2026-11-30-hf-revisions-verified.json` (with `trendmicro-ailab/Primus-Reasoning` marked `gated: "auto"`, requiring a read-only HF token).
- **Data Pipeline (`src/aiinfra/data_pipeline/`)**:
  - Canonical `CanonicalSample` schema with `group_id` isolation, whitespace-only exact deduplication (preserving numeric/CWE/version variants), active cross-split leakage detection, over-length drop accounting (`> 30%` warning threshold, never silent truncation), and `thinking_ratio >= 0.70` gating.
- **Real Qwen3.8 Wire Format (`src/aiinfra/templates/`)**:
  - Maps `ChatMessage.thinking` -> `reasoning_content` and tool calls to official Qwen3.8 XML `<tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>`, with assistant-only loss masking and a single pre-tokenized handoff path (`TokenizedExample` -> `PreTokenizedSFTCollator`).
- **Language-Only LoRA & DeltaNet Coverage (`src/aiinfra/training/`)**:
  - Never passes `target_modules="all-linear"` to Unsloth. Discovers explicit language-subtree linear projections (Gated DeltaNet `in_proj_qkv`/`in_proj_z`/`in_proj_a`/`in_proj_b`/`ba_proj`/`out_proj`, attention, MLP), excluding `visual`/`vision`/`merger`/`mm_projector`, `embed_tokens`, `lm_head`, and `conv1d`, and verifies actual `model.named_parameters()` with `requires_grad=True`.
  - Optional `dpo` and `grpo` stages are explicit skeletons reporting `status="disabled"` / `"not_implemented"`.
- **Primary Google Drive Checkpointing & Hardware Guards (`src/aiinfra/colab_runners/`)**:
  - Dynamically probes GPU VRAM, host RAM, temp disk, and actual mounted Drive free space (`HardwareMismatchError` without silent BF16->4-bit downgrade).
  - Saves LoRA adapter weights + full Trainer state (`optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`, `save_only_model=false`), rejects full base-model files by filename identity, writes immutable `checkpoint-<step>/` snapshots with SHA-256 verification and automatic fallback across snapshots if `latest_verified.json` or newer snapshots are corrupt.
- **3-Tier Evaluation & Isolated Docker Sandbox (`src/aiinfra/evaluation/`)**:
  - Real coding/CWE/recovery tasks execute inside `docker/eval-sandbox/Dockerfile` (`--network=none`, `--user 1000:1000`, `--read-only`, `--cap-drop=ALL`, credential stripping, no Drive mount).
  - `EvalReport` (`eval_report.json` / `eval_report.md`) strictly separates `mock_format_checks`, `real_tool_tasks`, `formal_benchmarks`, `refusal_metrics`, `vision_regression`, and `local_latency`, marking unexecuted tiers `"not_run"`.
  - External LLM-as-a-Judge defaults `enabled: false`, never auto-enables from environment API keys, and enforces explicit `provider`, `model`, and `max_budget_usd > 0`.
  - Fair short-SFT comparator (`select_winning_base`) enforces identical eval suite, sample count, token budget, `max_eval_new_tokens`, and seed with no preset winner.
- **Stage-Aware Multimodal Export (`src/aiinfra/export/`)**:
  - Checks stage-by-stage host RAM, GPU VRAM, temp disk, and Drive free space (`cleanup_intermediates=true`: 120 GB peak temp disk, 96 GB host RAM, 88 GB Drive; `false`: 206 GB peak temp disk).
  - Verifies merged BF16 directories preserve both language and visual/projector tensor keys, shards, `preprocessor_config.json`, and chat template; records `unsupported_limitations` explicitly; keeps `ExportReport.verified=false` unless real artifact loading passes text+`<think>`, XML `<tool_call>`, and vision regression checks.

---

## Unified CLI (`aiinfra`)

Install and inspect all 9 subcommands locally:

```bash
uv sync --locked --extra dev
uv run --frozen aiinfra --help
uv run --frozen python -m aiinfra --help
```

| Subcommand | Purpose |
| :--- | :--- |
| `preflight` | Zero-cost offline validation of YAML configs, `uv.lock`, local smoke data build, Qwen3.8 XML template & mask checks, `PreTokenizedSFTCollator` batch check, and `notebooks/colab_runner.ipynb` sync parity. |
| `prepare-data` | Load configured sources (or `--fixture-dir`), deduplicate, enforce thinking ratio & group isolation, count lengths with real HF `AutoTokenizer` in formal mode (or `--offline-tokenizer`), and write `train.jsonl`/`val.jsonl`/`test.jsonl` + `dataset_manifest.json`. |
| `train` | Load `RunConfig`, run hardware guard (unless `--cpu-micro-smoke`), dispatch `sft` (`--resume`, `--sync-to-drive`) or report honest `disabled`/`not_implemented` for `dpo`/`grpo`. |
| `sync` | Verify adapter-only identity & SHA-256 and atomically publish immutable `checkpoint-<step>` + `latest_verified.json` to Google Drive. |
| `restore` | Resolve and re-verify the latest compatible Drive checkpoint (with fallback to earlier valid snapshots; exits non-zero on missing/mismatch when `--require` is set). |
| `eval` | Run 3-tier evaluation writing `eval_report.json` / `eval_report.md` (with `not_run` isolation), execute real 15-task Docker sandbox loops (`--api-base` + `--run-real-tasks`) with `--write-compare-snapshot`, or run fair short-compare selection (`--compare-official` + `--compare-huihui`). |
| `export` | Run `check_export_resources` first (detecting same-filesystem temp/Drive usage), merge multimodal BF16 LoRA, sync & re-verify `merged_bf16` on Drive, export GGUF/`mmproj`, and clean staged local intermediates (`merged_bf16` + `-F16.gguf`) when `cleanup_intermediates=true` (or `--dry-run-preflight`). |
| `colab-launch` | Emit (default `--dry-run`) or execute (`--execute`) single-shot `google-colab-cli v0.8.0` commands (`new` -> `drivemount` -> `install` -> `exec`, `max_retries=0`) after verifying live pins. |
| `generate-notebook` | Deterministically regenerate `notebooks/colab_runner.ipynb` or verify parity with `--check`. |

---

## Verification Scope Separation

### 1. Zero-Colab-CU Offline Unit Tests & Local Preflight

Verified locally with zero network access, zero GPU, and zero Colab Compute Units:

```bash
uv sync --locked --extra dev
uv run --frozen pytest -v -W error -m "not docker"
uv run --frozen aiinfra preflight --data configs/data/smoke_local.yaml --stage configs/stages/sft_smoke.yaml
uv run --frozen aiinfra generate-notebook --check
```

Covers:
- Strict Pydantic v2 validation across all 19 shipped YAML profiles, live-run unverified/placeholder SHA blocking, and online verification record parity (`tests/test_config_schema.py`).
- Exact dedup, cross-split leakage detection, group split isolation, over-length drop accounting, `thinking_ratio >= 0.70`, and HF download unverified-SHA blocking (`tests/test_data_pipeline.py`).
- Qwen3.8 XML `<tool_call>` serialization/parsing, `thinking` -> `reasoning_content`, golden fixture verification, assistant-only loss masks, and `PreTokenizedSFTCollator` handoff (`tests/test_templates.py`).
- Language-only LoRA discovery/regex excluding vision/embed/lm_head/`conv1d`, DeltaNet layer coverage checks, `UnslothBackend` kwargs, `HuggingFaceBackend` `NotImplementedError`, and honest `dpo`/`grpo` skeletons (`tests/test_training.py`).
- Hardware/RAM/temp-disk/Drive space guards, immutable Git commit checkout, adapter-only Drive snapshot corruption/fallback recovery, single-shot `colab-cli` command generation with CUDA pin installation, CPU-Torch vs. Colab-CUDA isolation, and notebook drift parity (`tests/test_colab_runners.py`).
- Multi-turn XML agent error-recovery loop, budget limits, Docker CLI hardening/env stripping, gated external judge, fair `select_winning_base`, 3-tier `not_run` reporting, and 15-task + 3-PNG asset integrity (`tests/test_evaluation.py`).
- Stage-aware export resource preflight (`120 GB` vs `206 GB` temp disk), multimodal shard/visual tensor verification, `UnsupportedExportError` limitation logging, and mock-vs-real-load smoke gating (`tests/test_export.py`).
- Unified CLI 9-subcommand E2E workflows, live unverified-config blocking before GPU/download calls, and tagged offline fixture execution (`tests/test_cli_e2e.py`).

### 2. Local CPU Micro-Training, Real Tokenizer/Trainer CPU Integration & Docker Sandbox Verification

- **Local CPU Real Qwen3.8 Tokenizer Check & Formal `prepare-data` Tokenizer Mode (`tests/test_templates.py`, `tests/test_cli_e2e.py`)**:
  - `tests/test_templates.py::test_real_cached_qwen38_tokenizer_masking_and_validation` verifies the locally cached `Qwen/Qwen3.8-27B` `AutoTokenizer` (`pad_token_id=248044`, `eos_token_id=248046`, ChatML assistant-only masking fallback without `{% generation %}`), and skips cleanly when the HF cache is absent.
  - Formal remote `aiinfra prepare-data` defaults to real HF `AutoTokenizer.from_pretrained(repo_id, revision)` after verification guards (with `--offline-tokenizer` opt-out for offline fixtures).
- **Local CPU Micro-Training & Real `trl.SFTTrainer` CPU Integration (`tests/test_training.py`, `tests/test_task3_4_integration.py`, `tests/test_sft_trainer_cpu_integration.py`, `tests/test_cli_e2e.py`)**:
  - **Verified locally on CPU PyTorch**: both `run_cpu_micro_sft` AND production `run_sft(...)` running real `trl.SFTTrainer` + `transformers.Trainer` + `peft.get_peft_model` + `PreTokenizedSFTCollator` on an in-memory miniature `Qwen2ForCausalLM` (`vocab_size=320`) with a DeltaNet projection hook -> 2-step `checkpoint-2` -> `_PostCheckpointCallback` -> `verify_adapter_only_checkpoint` & Drive sync -> `resume_from` step-4 completion -> bit-exact continuous 4-step vs. 2+2 interrupted-resume parity across adapter weights, optimizer state, and `log_history`.
- **WSL2 Docker Sandbox Integration (`tests/test_docker_integration.py`)**:
  - **Verified passing locally against Docker Desktop (WSL2 backend)** in `docs/superpowers/verification/2026-11-30-docker-integration.log` (`1 passed in 15.74s`: `--network=none`, `--read-only`, `--cap-drop=ALL`, real pytest broken->fixed patch cycle, outbound socket denial, and timeout container cleanup). Re-verify whenever Docker Desktop is running with:

```bash
uv run --frozen pytest tests/test_docker_integration.py -m docker -v
```

### 3. Pending Colab GPU & Local RTX 5070 Ti 27B GGUF Empirical Runs

All empirical runs requiring real 27B weights, Colab GPUs, authenticated HF dataset downloads, or local `llama.cpp` inference remain **pending** and are NOT verified by offline/CPU/Docker tests:

1. **Online SHA Verification Completed; Live 27B & Gated Dataset Downloads Pending**:
   - Online 40-char SHAs, raw `chat_template.jinja` SHA-256 digests (`8952` bytes), and all 12 PyPI pins in `configs/env/colab_train_pins.yaml` are verified and recorded in `docs/superpowers/verification/2026-11-30-hf-revisions-verified.json`.
   - Live Colab downloads of the 27B weights and `trendmicro-ailab/Primus-Reasoning` (`gated: "auto"`, requiring a read-only HF token) remain pending live Colab execution.
2. **Colab GPU Smoke & Fair Short-SFT Comparison (`notebooks/colab_runner.ipynb`)**:
   - Primary entry point: open `notebooks/colab_runner.ipynb` in Colab Web UI, set an immutable `GIT_COMMIT`, select hardware YAML (`configs/hardware/g4_96gb_bf16.yaml` for BF16 or `configs/hardware/a100_40gb_qlora.yaml` for experimental 4-bit QLoRA), mount Google Drive, and run `preflight` -> `sft_smoke` -> `sft_short_compare` for both Official and Huihui models.
   - Evaluate each candidate against its OpenAI-compatible server (`vLLM` or `llama-server`) and emit fair comparison snapshots directly into `select_winning_base`:
     ```bash
     uv run --frozen aiinfra eval --model configs/models/qwen38_27b_official.yaml --stage configs/stages/sft_short_compare.yaml --api-base http://127.0.0.1:8080/v1 --run-real-tasks --write-compare-snapshot official_snap.json --train-samples 1500 --token-budget 2000000
     uv run --frozen aiinfra eval --model configs/models/qwen38_27b_huihui.yaml --stage configs/stages/sft_short_compare.yaml --api-base http://127.0.0.1:8080/v1 --run-real-tasks --write-compare-snapshot huihui_snap.json --train-samples 1500 --token-budget 2000000
     uv run --frozen aiinfra eval --compare-official official_snap.json --compare-huihui huihui_snap.json --compare-stage configs/stages/sft_short_compare.yaml --compare-output selection_decision.json
     ```
   - Secondary CLI launcher (single-shot `max_retries=0`):
     ```bash
     uv run --frozen aiinfra colab-launch --hardware configs/hardware/g4_96gb_bf16.yaml --session qwen38-smoke --dry-run
     ```
     (Pass `--execute` only when intentionally allocating Colab compute; on `503 Service Unavailable`, switch directly to `notebooks/colab_runner.ipynb`.)
3. **Full SFT, Preemption Resume & Multimodal Export on Colab**:
   - Execute full SFT for the selected base model (`configs/stages/sft_v1.yaml`), verify real Colab preemption recovery via Drive `restore`, and run `aiinfra export` with a real `llama.cpp` checkout (`--llama-cpp-dir`) after `check_export_resources` confirms >= 96 GB host RAM, >= 120 GB separate temp disk (`206 GB` when temp & Drive share one filesystem under `cleanup_intermediates=true`), and >= 88 GB Drive free space.
   - `export` syncs & re-verifies the complete multimodal `merged_bf16` directory to `<drive_export_dir>/merged_bf16` (recorded in `export_report.json` and preserved even if `mmproj` fails) and cleans local staging (`<work_dir>/merged_bf16` + `-F16.gguf`) once GGUF/`mmproj` + Drive sync complete cleanly.
4. **Local RTX 5070 Ti 27B GGUF Real-Load Smoke & Eval**:
   - Download verified GGUF (`Q4_K_M` / `IQ3_M`) + matched `mmproj` from Drive, launch `llama-server` via `configs/eval/local_gguf_profiles.yaml` (`default_text_only` vs. `optional_vision` with `--mmproj`), run real-load post-export smoke checks (`text_chat`, XML `tool_calls`, `eval_assets/vision_regression/manifest.json`) so `ExportReport.verified` is grounded in actual artifact loads, and execute `real_tool_tasks` inside the Docker sandbox.
