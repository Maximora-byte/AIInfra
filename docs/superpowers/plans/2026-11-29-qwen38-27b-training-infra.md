# Qwen3.8-27B Training Infrastructure Implementation Plan (Revised v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (selected by user) to implement this plan task-by-task with independent review after each task, an explicit Task 3–4 integration verification gate, and a whole-branch final review. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the locally verifiable, zero-Colab-CU `aiinfra` training, evaluation, and multimodal export repository in `d:\Projects\AIInfra` for `Qwen/Qwen3.8-27B` and `huihui-ai/Huihui-Qwen3.8-27B-abliterated`.

**Architecture:** Revised Approach A — modular Python package (`src/aiinfra/`) with Pydantic v2 validated YAML configs, immutable revision/lockfile pinning, real Qwen3.8 XML tool-calling (`<function=...>` / `<parameter=...>`) and `reasoning_content` template mapping, explicit pre-tokenized batch handoff (`PreTokenizedSFTCollator`), language-subtree-only LoRA targeting verified against actual trainable parameters (avoiding Unsloth's `all-linear` vision override), immutable Drive checkpoint snapshots with SHA256 & fallback restore, real multi-turn Agent execution loop + WSL2 Docker sandbox, stage-aware multimodal export, and dual Colab entry points.

**Tech Stack:** Python 3.13, `uv` (`uv.lock` committed, `--locked` / `--frozen`), Pydantic v2, PyYAML, Typer, PyTorch (CPU local micro-tests; CUDA on Colab), pytest, Docker (WSL2 local eval sandbox), Unsloth/TRL/Transformers (pinned separately in `configs/env/colab_train_pins.yaml`).

**Spec:** `docs/superpowers/specs/2026-11-29-qwen38-27b-training-infra-design.md`

---

## Global Constraints

- **Zero Colab CU local scope**: All development and verification in this build use zero Colab Compute Units. Offline unit tests and CPU/Docker integration tests must run locally without downloading 27B weights. Final delivery report MUST strictly separate: (1) Offline Unit Tests, (2) CPU/Docker Integration Verifications, and (3) Pending Colab GPU / Local 27B GGUF Verifications — never claim mock tests prove 27B GPU training, resume, or multimodal export.
- **Dependency & revision locking**: Commit `uv.lock`; local test commands use `uv sync --locked --extra dev` and `uv run --frozen pytest`. Separate Colab CUDA training pins live in `configs/env/colab_train_pins.yaml` (including pinned `unsloth` and `unsloth_zoo` versions). Model and dataset `revision` values must be immutable commit SHAs (`^[0-9a-f]{40}$` or `^[0-9a-f]{7,40}$` — reject mutable refs like `main`, `master`, `HEAD`, `latest`).
- **Real Qwen3.8 wire format**: Internal canonical schema stores `ToolCall(id, name, arguments: dict)` and `ChatMessage.thinking`, mapped explicitly to template field `reasoning_content` and official Qwen3.8 XML wire format (`<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`), verified against offline frozen fixtures derived from `Qwen/Qwen3.8-27B` at `f8da4afee6ecfe80f98795d2685d1569a5a74a57`. Each model config pins `template_source`, `revision`, and `template_sha256`.
- **Language-only LoRA & DeltaNet verification**: NEVER pass `target_modules="all-linear"` to Unsloth (it overrides `finetune_vision_layers=False`). Target language-subtree linear projections explicitly (attention + MLP + Gated DeltaNet `in_proj_qkv`/`in_proj_z`/`in_proj_a`/`in_proj_b`/`ba_proj`/`out_proj`), and verify actual `model.named_parameters()` with `requires_grad=True` contains ZERO vision/projector parameters and covers every DeltaNet layer.
- **Single data → template → collator → Trainer path**: `templates` emits pre-tokenized `TokenizedExample(input_ids, attention_mask, labels)`; `PreTokenizedSFTCollator` pads without rebuilding labels or re-truncating. Final collated batches must be tested directly.
- **Persistent storage & checkpoints**: Primary storage is user's Ultra 5x Google Drive (`/content/drive/MyDrive/AIInfra/`, checking actual free space dynamically — never assume 5 TB free). HF Hub is optional (`hf_publish.enabled: false`). Training writes to Colab temp disk (`/content/work/runs/<run_id>/`); checkpoints save LoRA adapter + full Trainer state (`save_only_model=False`) + base `revision` only (verified by weight file identity, never fragile `>10GB` heuristic), sync to Drive ONLY after Trainer finishes writing, and use immutable `checkpoint-<step>/` snapshots + rebuildable `latest_verified.json` with automatic fallback to earlier valid checkpoints on corruption/missing files.
- **Fair Official vs. Huihui comparison**: Both models run identical baseline suites + identical short-SFT data/token/generation budgets/seed (`sft_short_compare.yaml`), producing a persisted `selection_decision.json` with no preset winner; only the selected base runs full SFT.
- **Isolated evaluation & gated judge**: Plain `subprocess` is NEVER treated as a security sandbox; untrusted code executes in WSL2 Docker (`--network=none`, non-root, no credentials, no Drive mount). Report strictly separates `mock_format_checks`, `real_tool_tasks`, and `formal_benchmarks`; unexecuted real/formal suites MUST report `status: "not_run"`. External LLM-as-a-Judge defaults `enabled: false`, never auto-enables from env API keys, requires explicit `provider`, `model`, `max_budget_usd > 0`, and never claims external APIs are free.
- **Stage-aware multimodal export**: Check host RAM, GPU VRAM, temp disk, and Drive free space separately per stage cleanup policy. Preserve full merged model + `processor` + configs; export GGUF + matched `mmproj`; explicitly record `unsupported_limitations` and keep `verified: false` unless real artifact loading and smoke tests pass.
- **Skeleton status honesty**: `HuggingFaceBackend` (beyond protocol/mock), `dpo.py`, and `grpo.py` must return explicit `status="not_implemented"` / `status="disabled"` or raise `NotImplementedError` — never claim training succeeded.

## Cross-Module Locked Contracts (Owned by Coordinator)

1. **Canonical Data (`src/aiinfra/data_pipeline/schema.py`)**:
   - `ToolCall(id: str, name: str, arguments: dict[str, Any])`
   - `ChatMessage(role: Literal["system","user","assistant","tool"], content: str = "", thinking: str | None = None, tool_calls: list[ToolCall] = [], tool_call_id: str | None = None, name: str | None = None)`
   - `CanonicalSample(sample_id: str, group_id: str, source_repo: str, source_revision: str, domain: Literal["security_code","coding","agent_tool","reasoning_anchor"], enable_thinking: bool, tools: list[dict[str, Any]] = [], messages: list[ChatMessage])`
2. **Template & Batch Handoff (`src/aiinfra/templates/qwen38.py`)**:
   - `canonical_to_qwen38_messages(sample: CanonicalSample) -> list[dict[str, Any]]` (maps `thinking` → `reasoning_content`)
   - `format_qwen38_tool_call(call: ToolCall) -> str` & `parse_qwen38_tool_calls(text: str) -> list[ParsedToolCall]` (XML `<tool_call><function=...><parameter=...></parameter></function></tool_call>`)
   - `TokenizedExample(sample_id: str, input_ids: list[int], attention_mask: list[int], labels: list[int], supervised_token_count: int, total_token_count: int, truncated: bool)`
   - `PreTokenizedSFTCollator(pad_token_id: int)` returning `dict[str, torch.Tensor]` (`input_ids`, `attention_mask`, `labels`) — preserves labels verbatim, pads labels with `-100`, NEVER re-truncates.
3. **Training & LoRA Verification (`src/aiinfra/training/backends.py`)**:
   - `discover_language_lora_targets(model: Any) -> list[str]` (full or suffix language-only targets excluding `visual`, `vision`, `merger`, `mm_projector`, `embed_tokens`, `lm_head`)
   - `verify_trainable_parameters(model: Any, required_deltanet_layers: int) -> TrainableParamReport` (inspects `model.named_parameters()` with `p.requires_grad`)
4. **CLI Surface (`src/aiinfra/cli.py`)**:
   - Registered subcommands: `preflight`, `prepare-data`, `train`, `sync`, `restore`, `eval`, `export`, `colab-launch`, `generate-notebook`.

## Review Focus

1. **Env API key present while `judge.enabled=false`** — must never auto-enable external judge; enabling without `model` or `max_budget_usd > 0` must fail validation. (Tasks 1 & 6)
2. **Real Qwen3.8 XML tool call & `reasoning_content` mismatch** — parser and renderer must handle multi-parameter XML `<function=NAME><parameter=KEY>VAL</parameter></function>` and `thinking -> reasoning_content` against offline frozen official template fixtures. (Task 3)
3. **Unsloth `all-linear` visual override & silent label corruption in Trainer batch** — language-only LoRA must be verified via actual `named_parameters()` (`requires_grad=True`), and collated Trainer batches must preserve non-`-100` assistant/tool/thinking tokens and `-100` system/user/tool/padding tokens. (Tasks 3, 4 & Task 3–4 Integration Gate)
4. **Corrupted/missing Drive checkpoint or bad `latest_verified.json` pointer + resume state fidelity** — Drive restore must validate all required files/hashes/revision and fall back to earlier valid snapshot; CPU micro-training must prove continuous vs. interrupted-resume optimizer/LR/loss equivalence. (Tasks 4 & 5)
5. **Untrusted code isolation, `not_run` honesty, & staged export resource/evidence gates** — Docker integration test must verify real code-edit→test loop + `--network=none` + timeout cleanup; unexecuted real/formal suites report `not_run`; export checks per-stage RAM/disk/Drive space and sets `verified=True` ONLY after real artifact reload passes smoke checks. (Tasks 6 & 7)

---

## File Structure

- `pyproject.toml`, `uv.lock`, `.gitignore` — locked local dev environment + optional Colab extras.
- `configs/env/colab_train_pins.yaml` — separate pinned Colab CUDA stack (`unsloth`, `unsloth_zoo`, `transformers`, `trl`, `peft`, `torch`).
- `configs/{models,hardware,storage,data,stages,eval,export}/*.yaml` — declarative configs with immutable commit SHAs, template SHA256, fair short-compare protocol, dataset catalog & group keys, local text/vision GGUF profiles.
- `src/aiinfra/config_schema.py` — Pydantic v2 schemas, immutable SHA validation, judge guardrails.
- `src/aiinfra/data_pipeline/{schema.py,loaders.py,processor.py}` — canonical schema with `group_id`, dataset adapters + local fixture, exact dedup (preserving numeric differences), group-aware split & active leakage detector, over-length drop & `thinking_ratio >= 0.70` gate.
- `src/aiinfra/templates/{qwen38.py,validator.py,collator.py}` + `tests/fixtures/qwen38_template_golden.json` — real Qwen3.8 XML format & `reasoning_content` mapping, frozen official template fixtures, `PreTokenizedSFTCollator`, 6-rule validator.
- `src/aiinfra/training/{backends.py,manifest.py,sft.py,dpo.py,grpo.py}` — `TrainingBackend` protocol, `UnslothBackend` (language-subtree LoRA + actual trainable-param + DeltaNet checks), `HuggingFaceBackend` explicit skeleton, `run_manifest.json`, CPU-verifiable resumable SFT runner, explicit `not_implemented`/`disabled` DPO/GRPO skeletons.
- `src/aiinfra/colab_runners/{hardware.py,git_sync.py,drive_sync.py,cli_launcher.py,notebook_gen.py}` + `notebooks/colab_runner.ipynb` — hardware/free-space guard, Git commit sync, immutable Drive snapshot sync/restore with SHA256 & pointer fallback + adapter weight identity check, `colab-cli v0.8.0` (`colab drivemount`), thin notebook generator.
- `src/aiinfra/evaluation/{sandbox.py,agent_loop.py,judge.py,metrics.py,compare.py,runner.py,local_gguf.py}` + `docker/eval-sandbox/Dockerfile` + `eval_assets/{real_tool_tasks/,vision_regression/}` — multi-turn Agent execution loop, WSL2 Docker sandbox + opt-in real Docker integration test, gated judge, fair Official vs. Huihui comparison selector, 3-tier report with `not_run` honesty, local GGUF profiles.
- `src/aiinfra/export/{preflight.py,merger.py,gguf.py,smoke.py}` — stage-aware RAM/VRAM/temp-disk/Drive estimator, multimodal BF16 merge + vision tensor index verification, GGUF + `mmproj` exporter with explicit `unsupported_limitations`, real-load-only verification tracking.
- `src/aiinfra/cli.py`, `src/aiinfra/__main__.py`, `README.md` — full CLI (`preflight`, `prepare-data`, `train`, `sync`, `restore`, `eval`, `export`, `colab-launch`, `generate-notebook`) & honest tiered verification docs.
- `tests/test_*.py` — offline unit tests, CPU micro-training resume test, Task 3–4 batch integration test, opt-in Docker integration test.

---

### Task 1: Project Bootstrap, `uv.lock`, Strict Config Schemas & YAML Profiles

**Files:**
- Create: `pyproject.toml`, `uv.lock`, `.gitignore`
- Create: `src/aiinfra/__init__.py`, `src/aiinfra/config_schema.py`
- Create: `configs/env/colab_train_pins.yaml`
- Create: `configs/models/qwen38_27b_official.yaml`, `configs/models/qwen38_27b_huihui.yaml`
- Create: `configs/hardware/g4_96gb_bf16.yaml`, `configs/hardware/h100_80gb_bf16.yaml`, `configs/hardware/a100_80gb_bf16.yaml`, `configs/hardware/a100_40gb_qlora.yaml`
- Create: `configs/storage/drive_primary.yaml`
- Create: `configs/data/sft_v1_mix.yaml`, `configs/data/sft_short_compare.yaml`, `configs/data/smoke_local.yaml`
- Create: `configs/stages/sft_smoke.yaml`, `configs/stages/sft_short_compare.yaml`, `configs/stages/sft_v1.yaml`, `configs/stages/dpo_optional.yaml`, `configs/stages/grpo_optional.yaml`
- Create: `configs/eval/eval_v1.yaml`, `configs/eval/local_gguf_profiles.yaml`
- Create: `configs/export/export_v1.yaml`
- Test: `tests/test_config_schema.py`

**Interfaces:**
- Consumes: None.
- Produces:
  - `IMMUTABLE_SHA_RE = r"^[0-9a-f]{7,40}$"` validator rejecting `main`/`master`/`HEAD`/`latest` on `ModelConfig.revision` and `DataSourceSpec.revision`.
  - `ModelConfig` (with `repo_id`, `revision`, `template_source`, `template_sha256`, `backend: Literal["unsloth","hf"]`).
  - `HardwareConfig`, `StorageConfig` (`drive_root`, `min_drive_free_gb`, `hf_publish.enabled=False`), `DataSourceSpec` (with `repo_id`, `revision`, `usage: Literal["train","val","formal_eval"]`, `group_key`, `field_mapping`, `weight`), `DataMixConfig`, `ShortCompareRules` (identical suite, token budget, generation budget, seed, selection weights), `StageConfig`, `JudgeConfig`, `EvalConfig`, `LocalGgufProfilesConfig`, `ExportConfig`, `RunConfig`, `load_run_config(...) -> RunConfig`.

- [ ] **Step 1: Initialize Git repo (`git init`), create `pyproject.toml` (with `torch` CPU or lightweight dev deps + `pydantic>=2.7`, `pyyaml>=6.0`, `typer>=0.12`, `pillow>=10.0`, `pytest>=8.0`), `.gitignore`, and generate `uv.lock`**

Ensure `uv lock` succeeds and `uv sync --locked --extra dev` installs cleanly. Include `torch` (CPU wheel on Windows/Linux in dev or optional `cpu-test` extra? Include `torch` in `dev` via PyTorch CPU index or standard wheel so Task 3/4 real `torch.Tensor` collator & CPU micro-training resume tests run natively!). Verify `uv run --frozen python -c "import torch; print(torch.__version__)"`.

- [ ] **Step 2: Write failing tests in `tests/test_config_schema.py`**

Tests to include:
- `test_model_and_data_revision_reject_mutable_refs`: rejects `""`, `"main"`, `"master"`, `"latest"`, `"HEAD"`; accepts 40-char hex SHA `f8da4afee6ecfe80f98795d2685d1569a5a74a57`.
- `test_model_config_requires_template_pin`: requires `template_source` and 64-char hex `template_sha256`.
- `test_judge_never_auto_enables_from_env_and_requires_explicit_budget`: sets `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`, verifies `JudgeConfig().enabled is False`, rejects `enabled=True` without `provider`/`model`/`max_budget_usd > 0`.
- `test_sft_stage_forbids_save_only_model`: rejects `save_only_model=True`.
- `test_all_shipped_yaml_configs_load_cleanly`: loads official & Huihui models, all 4 hardware configs, Drive storage, `sft_v1_mix`, `sft_short_compare`, `sft_smoke`, `eval_v1`, `local_gguf_profiles`, `export_v1`, `colab_train_pins.yaml`; asserts exact spec values (`min_thinking_ratio=0.70`, `overlength_drop_warn_threshold=0.30`, `drive_root="/content/drive/MyDrive/AIInfra"`, `hf_publish.enabled=False`, `judge.enabled=False`, `export_mmproj=True`, `sft_short_compare` fair rules present).

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run --frozen pytest tests/test_config_schema.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 4: Implement `src/aiinfra/config_schema.py` and all `configs/**/*.yaml` files**

Include `configs/env/colab_train_pins.yaml` pinning `unsloth`, `unsloth_zoo`, `transformers`, `trl`, `peft`, `accelerate`, `datasets`. For dataset revisions not yet queried live, use explicit 40-char placeholder SHAs marked with `revision_verified: false` (verified on first online fetch via `prepare-data --verify-revisions`, never `main`). Official model `qwen38_27b_official.yaml` pins `f8da4afee6ecfe80f98795d2685d1569a5a74a57`.

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run --frozen pytest tests/test_config_schema.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock .gitignore src/aiinfra configs tests/test_config_schema.py docs/superpowers
git commit -m "feat: bootstrap locked aiinfra package, immutable config schemas, and yaml profiles"
```

---

### Task 2: Data Pipeline — Canonical Schema, Exact Dedup, Group-Isolated Split, Leakage Detection & Over-Length Drop

**Files:**
- Create: `src/aiinfra/data_pipeline/__init__.py`
- Create: `src/aiinfra/data_pipeline/schema.py`
- Create: `src/aiinfra/data_pipeline/loaders.py`
- Create: `src/aiinfra/data_pipeline/processor.py`
- Test: `tests/test_data_pipeline.py`

**Interfaces:**
- Consumes: `DataMixConfig`, `DataSourceSpec` from `aiinfra.config_schema`.
- Produces:
  - `ToolCall`, `ChatMessage`, `CanonicalSample` (with `group_id: str`), `DatasetManifest`, `SourceStats` in `src/aiinfra/data_pipeline/schema.py`.
  - `load_source_samples(source: DataSourceSpec, fixture_dir: Path | None = None) -> list[CanonicalSample]` in `src/aiinfra/data_pipeline/loaders.py`.
  - `deduplicate_samples(samples: list[CanonicalSample]) -> tuple[list[CanonicalSample], int]` in `src/aiinfra/data_pipeline/processor.py`.
  - `check_split_leakage(train: list[CanonicalSample], val: list[CanonicalSample], test: list[CanonicalSample]) -> list[str]` (checks BOTH content fingerprint overlap AND `group_id` overlap across splits!) in `src/aiinfra/data_pipeline/processor.py`.
  - `build_datasets(samples: list[CanonicalSample], config: DataMixConfig, token_counter: Callable[[CanonicalSample], int], max_seq_length: int, output_dir: Path) -> DatasetManifest` in `src/aiinfra/data_pipeline/processor.py`.

- [ ] **Step 1: Write failing tests in `tests/test_data_pipeline.py`**

Tests MUST fix the previous bug and explicitly include:
- `test_exact_dedup_removes_identical_messages_only_and_preserves_numeric_differences`:
  - Duplicate pair has **identical** message text (`"Fix null pointer dereference in parser"`), differing only in `sample_id` (`dup-1` vs `dup-2`) → exactly 1 removed.
  - Numeric-difference negative pair (`"Fix issue 1: buffer overflow"` vs `"Fix issue 2: buffer overflow"`, and `"CWE-119"` vs `"CWE-120"`) → **BOTH MUST BE KEPT** (`duplicates_removed == 0` for them).
- `test_active_leakage_detector_catches_prompt_and_group_overlap`:
  - Actively construct `train` and `test` containing (a) an identical prompt, and (b) two different prompts sharing the same `group_id="repo-openssl-cve-123"` → assert `check_split_leakage` returns non-empty violation list naming both!
- `test_group_aware_split_isolates_same_repo_or_cve_group`:
  - Multiple samples sharing `group_id` never span across `train`, `val`, and `test`.
- `test_overlength_samples_dropped_not_truncated_and_warn_above_30_percent`:
  - 4/10 samples from `swe_smith` exceed `max_seq_length` → dropped (never truncated), `stats.drop_rate == 0.4`, warning emitted in `manifest.warnings`, `dataset_manifest.json` written with SHA256 hashes.
- `test_thinking_ratio_below_threshold_fails_gate`:
  - 5/10 thinking samples with `min_thinking_ratio=0.70` raises `ValueError("thinking_ratio")`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --frozen pytest tests/test_data_pipeline.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `schema.py`, `loaders.py`, and `processor.py`**

Normalize whitespace only without stripping digits or identifiers during dedup fingerprinting. Group samples by `group_id` before deterministic hash-based split assignment to `train`/`val`/`test`. Verify `check_split_leakage` catches both fingerprint collisions and shared `group_id`s across splits.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --frozen pytest tests/test_data_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/aiinfra/data_pipeline tests/test_data_pipeline.py
git commit -m "feat: add canonical data pipeline with exact dedup, group isolation, and leakage detection"
```

---

### Task 3: Qwen3.8 Official XML Template Mapping, Frozen Fixtures, Loss Mask Validator & Pre-Tokenized Collator

**Files:**
- Create: `tests/fixtures/qwen38_template_golden.json` (offline frozen examples matching `Qwen/Qwen3.8-27B` `chat_template.jinja` at `f8da4afee6ecfe80f98795d2685d1569a5a74a57`)
- Create: `src/aiinfra/templates/__init__.py`
- Create: `src/aiinfra/templates/qwen38.py`
- Create: `src/aiinfra/templates/validator.py`
- Create: `src/aiinfra/templates/collator.py`
- Test: `tests/test_templates.py`

**Interfaces:**
- Consumes: `CanonicalSample`, `ChatMessage`, `ToolCall` from `aiinfra.data_pipeline.schema`.
- Produces:
  - `ParsedToolCall(name: str, arguments: dict[str, Any], raw_xml: str)` in `src/aiinfra/templates/qwen38.py`.
  - `canonical_to_qwen38_messages(sample: CanonicalSample) -> list[dict[str, Any]]` (maps `thinking` → `reasoning_content`).
  - `format_qwen38_tool_call(call: ToolCall) -> str` (emits `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`).
  - `parse_qwen38_tool_calls(text: str) -> list[ParsedToolCall]` (parses official XML `<tool_call>` blocks including multi-parameter, JSON-encoded complex values, and multiline string values).
  - `extract_text_tokenizer(processor_or_tokenizer: Any) -> Any`.
  - `TokenizedExample(sample_id: str, input_ids: list[int], attention_mask: list[int], labels: list[int], supervised_token_count: int, total_token_count: int, truncated: bool)` and `tokenize_sample_with_labels(sample: CanonicalSample, processor_or_tokenizer: Any, max_seq_length: int) -> TokenizedExample`.
  - `validate_sample_template(sample: CanonicalSample, processor_or_tokenizer: Any, max_seq_length: int) -> TemplateValidationResult` in `src/aiinfra/templates/validator.py`.
  - `PreTokenizedSFTCollator(pad_token_id: int)` in `src/aiinfra/templates/collator.py` (returns `dict[str, torch.Tensor]` preserving `labels`, padding `labels` with `-100`, NEVER re-truncating or rebuilding labels).

- [ ] **Step 1: Create offline frozen golden fixtures (`tests/fixtures/qwen38_template_golden.json`) and failing tests in `tests/test_templates.py`**

Golden fixtures MUST cover the real Qwen3.8 XML format (`<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n<parameter=line_range>\n[1, 50]\n</parameter>\n</function>\n</tool_call>`), `<tool_response>`, `reasoning_content` rendered in `<think>...</think>`, and `enable_thinking=False`.
Tests MUST verify:
- `test_canonical_to_qwen38_maps_thinking_to_reasoning_content`
- `test_qwen38_xml_tool_call_format_and_parse_roundtrip_multi_param_and_multiline`: exercises single param, multi-param, JSON list/dict param, and multiline code patch param.
- `test_frozen_official_template_fixtures_parse_and_validate`
- `test_extract_text_tokenizer_unwraps_multimodal_processor`
- `test_hybrid_thinking_and_non_thinking_labels_mask_system_user_tool`: verifies `system`, `user`, `tool` tokens are `-100`; `assistant` `<think>` + answer + `<tool_call>` tokens are non-`-100`; both `enable_thinking=True` and `enable_thinking=False` pass.
- `test_rejects_all_minus_100_labels_orphan_tool_and_overlength_truncation`
- `test_pretokenized_collator_preserves_labels_and_never_retruncates`: pads a batch of 2 variable-length `TokenizedExample`s into `torch.Tensor`s and asserts exact label preservation + `-100` padding + intact EOS tokens.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --frozen pytest tests/test_templates.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `qwen38.py`, `validator.py`, and `collator.py`**

Ensure `tokenize_sample_with_labels` supports both real Hugging Face tokenizers with Qwen3.8 Jinja templates (`apply_chat_template(..., enable_thinking=sample.enable_thinking, return_assistant_tokens_mask=True)`) and the deterministic local test tokenizer implementing the exact same Qwen3.8 wire format.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --frozen pytest tests/test_templates.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/fixtures/qwen38_template_golden.json src/aiinfra/templates tests/test_templates.py
git commit -m "feat: add Qwen3.8 XML tool template, reasoning_content mapping, mask validator, and collator"
```

---

### Task 4: Language-Only LoRA Backends, Run Manifest, Resumable SFT (with CPU Micro-Training Test) & Honest DPO/GRPO Skeletons

**Files:**
- Create: `src/aiinfra/training/__init__.py`
- Create: `src/aiinfra/training/backends.py`
- Create: `src/aiinfra/training/manifest.py`
- Create: `src/aiinfra/training/sft.py`
- Create: `src/aiinfra/training/dpo.py`
- Create: `src/aiinfra/training/grpo.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: `RunConfig` from `aiinfra.config_schema`; `TokenizedExample`, `extract_text_tokenizer` from `aiinfra.templates.qwen38`; `PreTokenizedSFTCollator` from `aiinfra.templates.collator`.
- Produces:
  - `VISION_FORBIDDEN_SUBSTRINGS = ("visual", "vision", "merger", "mm_projector")` and `DELTANET_PROJECTION_NAMES = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "ba_proj", "out_proj")`.
  - `discover_language_lora_targets(model: Any) -> list[str]` (NEVER returns `"all-linear"`; returns explicit language-subtree target paths/patterns excluding vision/embed/lm_head).
  - `TrainableParamReport`, `verify_trainable_parameters(model: Any, min_deltanet_layers: int) -> TrainableParamReport` (inspects ACTUAL `model.named_parameters()` where `p.requires_grad is True`, raises `LoRACoverageError` if ANY vision param is trainable OR if any DeltaNet layer lacks trainable LoRA params).
  - `TrainingBackend`, `UnslothBackend`, `HuggingFaceBackend` (explicitly returns/raises `NotImplementedError` on real GPU `load_model` until enabled, routes cleanly via `get_backend("hf")`).
  - `RunManifest`, `build_run_manifest(...)`, `write_run_manifest(...)`.
  - `SftRunResult`, `run_sft(...)` consuming ONLY pre-tokenized `list[TokenizedExample]` + `PreTokenizedSFTCollator` (single unambiguous handoff path!), writing full checkpoint (`save_only_model=False`, adapter + `optimizer.pt` + `scheduler.pt` + `rng_state.pth` + `trainer_state.json`), invoking `on_checkpoint_saved` ONLY after full directory write finishes.
  - `dpo.py` (`run_dpo` returns `{"status": "not_implemented", ...}` or raises `NotImplementedError` unless explicitly mocked), `grpo.py` (`VerifiableRewardFn`, `CompositeCodeSecurityReward`, `run_grpo` explicit `not_implemented` status).

- [ ] **Step 1: Write failing tests in `tests/test_training.py`**

Tests MUST include:
- `test_discover_language_lora_targets_excludes_vision_and_never_uses_all_linear`: builds a real miniature `torch.nn.Module` containing `visual.blocks.0.attn.qkv`, `visual.merger.proj`, `model.language_model.layers.0.linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}`, `model.language_model.layers.1.self_attn.{q_proj,k_proj,v_proj,o_proj}`, and `mlp.{gate_proj,up_proj,down_proj}`; verifies discovered targets exclude all vision/merger/lm_head/embed layers and include all DeltaNet + attention + MLP layers.
- `test_verify_trainable_parameters_catches_leaked_vision_lora_and_missing_deltanet`: injects a trainable param under `visual.blocks.0.lora_A` → raises `LoRACoverageError`; removes DeltaNet layer trainable param → raises `LoRACoverageError`; clean language-only LoRA setup passes.
- `test_cpu_micro_training_continuous_vs_interrupted_resume_equivalence`: runs a real miniature PyTorch model + `AdamW` + `CosineAnnealingLR` + RNG state on CPU using `PreTokenizedSFTCollator` batches: (A) continuous 4 steps vs. (B) 2 steps → save full checkpoint (`adapter_weights` + `optimizer.pt` + `scheduler.pt` + `rng_state.pth` + `trainer_state.json`) → reload fresh model/optimizer/scheduler/RNG → run 2 more steps → asserts `global_step == 4`, learning rates match within `1e-12`, optimizer `exp_avg` matches within `1e-6`, and step-4 loss matches within `1e-5`!
- `test_run_manifest_records_git_commit_dirty_and_env_separation`
- `test_hf_backend_dpo_and_grpo_report_honest_not_implemented_status`: asserts none of them falsely report `status == "succeeded"`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --frozen pytest tests/test_training.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `backends.py`, `manifest.py`, `sft.py`, `dpo.py`, and `grpo.py`**

Implement actual language-subtree LoRA discovery & `named_parameters()` verification, full-state checkpoint save/restore loop (usable on both CPU micro-tests and TRL `SFTTrainer` on GPU), and honest skeleton status on `HuggingFaceBackend` / `dpo.py` / `grpo.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --frozen pytest tests/test_training.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/aiinfra/training tests/test_training.py
git commit -m "feat: add language-only DeltaNet LoRA verification, CPU-tested resumable SFT, and honest skeletons"
```

---

### Task 4.5 (Mandatory Integration Verification Gate): Task 3 → Task 4 End-to-End Handoff Verification

**Files:**
- Create: `tests/test_task3_4_integration.py`

- [ ] **Step 1: Run end-to-end integration test linking Task 2 → Task 3 → Task 4**

Write `tests/test_task3_4_integration.py` that executes the full local chain with zero mocking of data/template/collator/parameter-check logic:
1. Build canonical samples (security code + multi-turn XML tool calls + `enable_thinking=True` & `enable_thinking=False`) through `data_pipeline.build_datasets`;
2. Tokenize through `templates.qwen38.tokenize_sample_with_labels` and validate with `validate_sample_template`;
3. Batch through `PreTokenizedSFTCollator` into real `torch.Tensor` batches;
4. Assert on the ACTUAL tensor batch fed into a miniature hybrid DeltaNet+Vision `torch.nn.Module`: assistant/thinking/tool-call labels != `-100`, system/user/tool/pad labels == `-100`, no all-`-100` row, no truncated EOS;
5. Verify `verify_trainable_parameters` reports 0 vision trainable params and 100% DeltaNet layer coverage;
6. Complete 2+2 interrupted CPU resume and verify loss/LR/optimizer continuity.

Run: `uv run --frozen pytest tests/test_task3_4_integration.py -v`
Expected: PASS before dispatching Task 5!

- [ ] **Step 2: Commit**

```bash
git add tests/test_task3_4_integration.py
git commit -m "test: add Task 3-4 end-to-end template, collator, DeltaNet LoRA, and resume integration gate"
```

---

### Task 5: Colab Runners — Hardware & Free-Space Guard, Git Sync, Immutable Drive Snapshots with Fallback Restore & Dual Entry Points

**Files:**
- Create: `src/aiinfra/colab_runners/__init__.py`
- Create: `src/aiinfra/colab_runners/hardware.py`
- Create: `src/aiinfra/colab_runners/git_sync.py`
- Create: `src/aiinfra/colab_runners/drive_sync.py`
- Create: `src/aiinfra/colab_runners/cli_launcher.py`
- Create: `src/aiinfra/colab_runners/notebook_gen.py`
- Create: `notebooks/colab_runner.ipynb`
- Test: `tests/test_colab_runners.py`

**Interfaces:**
- Consumes: `HardwareConfig`, `StorageConfig` from `aiinfra.config_schema`.
- Produces:
  - `HardwareProbe(gpu_name, gpu_vram_gb, host_ram_gb, temp_disk_free_gb, drive_free_gb)`, `probe_hardware(temp_dir: Path, drive_dir: Path | None) -> HardwareProbe`, `validate_hardware_against_profile(...) -> None` in `hardware.py`.
  - `sync_git_repo(repo_url: str, commit: str, dest_dir: Path) -> dict[str, str]` in `git_sync.py`.
  - `CheckpointVerificationError`, `verify_adapter_only_checkpoint(ckpt_dir: Path) -> None` (checks `adapter_config.json` + adapter weights + required Trainer state files `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`, and REJECTS full base model shards like `model.safetensors.index.json` or `model-00001-of-*.safetensors` regardless of shard size!), `sync_checkpoint_to_drive(local_ckpt_dir: Path, drive_run_dir: Path, base_repo_id: str, base_revision: str, config_sha256: str, dataset_sha256: str, step: int) -> Path`, `resolve_and_verify_checkpoint(drive_run_dir: Path, expected_base_revision: str, expected_config_sha256: str, expected_dataset_sha256: str) -> Path | None` (verifies `latest_verified.json` AND re-verifies all files/hashes/compatibility; if pointer is corrupted/missing or latest snapshot fails integrity, automatically scans earlier `checkpoint-*` snapshots in descending step order!) in `drive_sync.py`.
  - `build_colab_cli_commands(...)` (`colab new` single-shot + `colab drivemount`) in `cli_launcher.py`.
  - `generate_colab_notebook(output_path: Path) -> Path` in `notebook_gen.py`.

- [ ] **Step 1: Write failing tests in `tests/test_colab_runners.py`**

Tests MUST include:
- `test_hardware_guard_checks_vram_ram_temp_disk_and_actual_drive_free_space`: fails fast on 40GB GPU with BF16 profile OR low actual Drive free space (never assumes 5TB free).
- `test_verify_adapter_only_rejects_sharded_full_base_model_even_with_small_shards`: creates tiny 1 KB `model.safetensors.index.json` + `model-00001-of-00010.safetensors` inside checkpoint dir → raises `CheckpointVerificationError` (proving identity-based check, not `>10GB` rule!).
- `test_drive_sync_corruption_preserves_pointer_and_restore_falls_back_on_bad_pointer_or_missing_file`:
  1. Sync step 100 (valid) and step 200 (valid).
  2. Corrupt `latest_verified.json` with invalid JSON → `resolve_and_verify_checkpoint` rebuilds/scans snapshots and recovers step 200.
  3. Delete `optimizer.pt` or corrupt a byte in `adapter_model.safetensors` inside `checkpoint-200` → `resolve_and_verify_checkpoint` rejects step 200 and falls back cleanly to valid `checkpoint-100`!
  4. Mismatched `expected_base_revision` or `expected_config_sha256` → rejects incompatible checkpoint!
- `test_cli_launcher_uses_official_drivemount_and_zero_retry_spam`
- `test_generated_notebook_matches_committed_notebook_and_calls_cli`

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --frozen pytest tests/test_colab_runners.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `colab_runners/*` and generate `notebooks/colab_runner.ipynb`**

Ensure `sync_checkpoint_to_drive` copies into `.staging-<step>` first, computes and compares SHA256 for every file, writes `checkpoint_meta.json`, atomically renames to immutable `checkpoint-<step>`, and updates `latest_verified.json` last.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --frozen pytest tests/test_colab_runners.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/aiinfra/colab_runners notebooks/colab_runner.ipynb tests/test_colab_runners.py
git commit -m "feat: add hardware/space guard, immutable verified Drive checkpoint sync/restore, and Colab runners"
```

---

### Task 6: Real Multi-Turn Agent Loop, WSL2 Docker Sandbox (+ Real Docker Integration Test), Fair Short-Compare Selector & 3-Tier Evaluation

**Files:**
- Create: `docker/eval-sandbox/Dockerfile`
- Create: `eval_assets/real_tool_tasks/tasks.json` + compact fixture repos/tests for 15 repeatable security/coding/error-recovery tasks
- Create: `eval_assets/vision_regression/manifest.json` + 3 deterministic synthetic PNG fixtures
- Create: `src/aiinfra/evaluation/__init__.py`
- Create: `src/aiinfra/evaluation/sandbox.py`
- Create: `src/aiinfra/evaluation/agent_loop.py`
- Create: `src/aiinfra/evaluation/judge.py`
- Create: `src/aiinfra/evaluation/metrics.py`
- Create: `src/aiinfra/evaluation/compare.py`
- Create: `src/aiinfra/evaluation/runner.py`
- Create: `src/aiinfra/evaluation/local_gguf.py`
- Test: `tests/test_evaluation.py`, `tests/test_docker_integration.py`

**Interfaces:**
- Consumes: `EvalConfig`, `JudgeConfig`, `LocalGgufProfilesConfig`, `ShortCompareRules` from `aiinfra.config_schema`; `parse_qwen38_tool_calls` from `aiinfra.templates.qwen38`.
- Produces:
  - `DockerSandboxExecutor` (`--network=none`, `--user 1000:1000`, `--memory`, `--cpus`, timeout kill + forced container/tempdir cleanup, zero host credentials, zero Drive mount; rejects plain `subprocess` fallback for untrusted code) in `sandbox.py`.
  - `AgentModelClient` (Protocol), `AgentToolExecutor` (Protocol), `AgentBudget(max_turns: int, max_seconds: float, max_tokens: int)`, `RealToolTask`, `AgentTurnRecord`, `AgentTaskResult`, `run_agent_task(task, model_client, tool_executor, budget) -> AgentTaskResult` in `agent_loop.py` (executes real loop: generate → `parse_qwen38_tool_calls` → invoke tool → inject `<tool_response>` → retry/error-recovery → stop on final answer or budget → grade via task verifier).
  - `GatedJudgeClient` (never auto-enables on env API key, enforces explicit `provider`/`model`/`max_budget_usd > 0` and cumulative spend ceiling) in `judge.py`.
  - `evaluate_refusal_behavior(...)`, `score_mock_tool_format(...)` in `metrics.py`.
  - `select_winning_base(official_report, huihui_report, rules: ShortCompareRules) -> SelectionDecision` (fair rubric over identical suite/budget/seed, no preset winner, saves `selection_decision.json`) in `compare.py`.
  - `EvalSectionStatus = Literal["completed", "not_run", "failed"]`, `EvalReport` (strictly separates `mock_format_checks`, `real_tool_tasks`, `formal_benchmarks`, `refusal_metrics`, `vision_regression`, `local_latency`; unexecuted sections MUST have `status="not_run"`), `run_evaluation_suite(...)`, `render_markdown_report(...)` in `runner.py`.
  - `build_llama_server_command(...)` (`default_text_only` omits `--mmproj`, `optional_vision` passes `--mmproj`) in `local_gguf.py`.

- [ ] **Step 1: Write failing unit tests in `tests/test_evaluation.py` and opt-in real Docker integration test in `tests/test_docker_integration.py`**

Unit tests (`tests/test_evaluation.py`):
- `test_agent_loop_multi_turn_error_recovery_end_to_end`: uses a scriptable fake model emitting real Qwen3.8 XML `<tool_call>` blocks (`read_file` → broken `apply_patch` → `run_tests` fails → model sees error feedback → fixed `apply_patch` → `run_tests` passes → final answer) and asserts `passed is True`, `error_recovered is True`, `turns_used == 5`, and budget enforcement when a looping model exceeds `max_turns`.
- `test_docker_sandbox_command_strips_credentials_and_rejects_plain_subprocess`
- `test_gated_judge_never_auto_enables_and_enforces_budget`
- `test_eval_report_marks_unexecuted_real_and_formal_as_not_run`: runs mock-only mode and asserts `real_tool_tasks.status == "not_run"` and `formal_benchmarks.status == "not_run"` (never filled as passed!).
- `test_fair_short_compare_selector_enforces_identical_budget_and_seed`: rejects mismatched budgets/seeds and deterministically produces `SelectionDecision`.
- `test_local_gguf_profiles_text_only_and_optional_vision`

Real Docker integration test (`tests/test_docker_integration.py`, marked `@pytest.mark.docker`):
- Builds `docker/eval-sandbox/Dockerfile` and executes a real task inside `--network=none`: (1) verifies broken code fails pytest, (2) applies valid fix and verifies pytest passes inside container, (3) verifies outbound network access fails inside `--network=none` container, (4) verifies sleep command hits timeout and container + temp workspace are cleaned up!

- [ ] **Step 2: Run unit test to verify it fails**

Run: `uv run --frozen pytest tests/test_evaluation.py -v`
Expected: FAIL

- [ ] **Step 3: Create `docker/eval-sandbox/Dockerfile`, `eval_assets/*`, and implement `src/aiinfra/evaluation/*`**

Keep Dockerfile minimal (`python:3.12-slim` + `pytest`, non-root user `sandbox` UID 1000).

- [ ] **Step 4: Run unit tests AND real Docker integration test (if Docker daemon is running locally)**

Run: `uv run --frozen pytest tests/test_evaluation.py -v`
Run: `uv run --frozen pytest tests/test_docker_integration.py -m docker -v` (record honestly whether Docker daemon ran & passed, or if Docker Desktop wasn't started).

- [ ] **Step 5: Commit**

```bash
git add docker/eval-sandbox eval_assets src/aiinfra/evaluation tests/test_evaluation.py tests/test_docker_integration.py
git commit -m "feat: add multi-turn agent loop, Docker sandbox integration test, fair comparator, and 3-tier eval"
```

---

### Task 7: Stage-Aware Resource Preflight, Multimodal BF16 Merge Verification, GGUF + `mmproj` Export & Real-Load Smoke Gate

**Files:**
- Create: `src/aiinfra/export/__init__.py`
- Create: `src/aiinfra/export/preflight.py`
- Create: `src/aiinfra/export/merger.py`
- Create: `src/aiinfra/export/gguf.py`
- Create: `src/aiinfra/export/smoke.py`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `ExportConfig` from `aiinfra.config_schema`; `parse_qwen38_tool_calls` from `aiinfra.templates.qwen38`.
- Produces:
  - `StageDiskEstimate`, `compute_staged_export_requirements(cfg: ExportConfig) -> dict[str, StageDiskEstimate]` (explicitly models retained vs. cleaned intermediate files: base cache ~54 GB + merged BF16 ~54 GB + intermediate F16 GGUF ~54 GB + quantized GGUFs ~32 GB, distinguishing `cleanup_intermediates=True` vs `False`), `check_export_resources(host_ram_gb: float, gpu_vram_gb: float, temp_disk_free_gb: float, drive_free_gb: float, cfg: ExportConfig) -> None` in `preflight.py`.
  - `MergedWeightVerification`, `verify_merged_multimodal_dir(merged_dir: Path) -> MergedWeightVerification` (checks `model.safetensors.index.json` / weight keys for BOTH language AND `visual.*` tensors, `preprocessor_config.json`, `chat_template.jinja`, `config.json`), `merge_lora_preserving_multimodal(...) -> Path` in `merger.py`.
  - `ExportArtifact(path: Path, sha256: str, quant: str, role: Literal["language_gguf","mmproj","merged_bf16"])`, `ExportReport(merged_dir, artifacts, converter_version, mmproj_pairing, unsupported_limitations, capability_verification: dict[str, Literal["verified_real_load","mock_only","unverified","unsupported"]])`, `export_gguf_and_mmproj(...) -> ExportReport` in `gguf.py`.
  - `run_post_export_smoke(text_runner, vision_runner, vision_manifest: Path, is_real_artifact_load: bool) -> dict[str, Any]` (NEVER marks `verified_real_load` when `is_real_artifact_load=False`!) in `smoke.py`.

- [ ] **Step 1: Write failing tests in `tests/test_export.py`**

Tests MUST cover:
- `test_staged_resource_preflight_distinguishes_host_ram_vram_temp_disk_and_cleanup_policy`:
  - With `cleanup_intermediates=False` (retaining base + merged + F16 GGUF + quants ≈ 194 GB), `temp_disk_free_gb=150` MUST raise `ResourcePreflightError`!
  - With `cleanup_intermediates=True`, staged peak is lower and passes when disk satisfies peak.
  - Low `host_ram_gb=31.5` or low `drive_free_gb` raises `ResourcePreflightError`.
- `test_verify_merged_multimodal_dir_checks_visual_weight_keys_not_just_json`: creates `config.json` + `preprocessor_config.json` but omits `visual.*` keys from `model.safetensors.index.json` → raises `MergeVerificationError`; adding `visual.*` and `model.language_model.*` passes.
- `test_unsupported_mmproj_records_limitation_preserves_merged_and_never_marks_verified`
- `test_mock_smoke_never_produces_verified_real_load_status`: asserts mock smoke sets `capability_verification["text_chat"] == "mock_only"` (NOT `"verified_real_load"`), and only `is_real_artifact_load=True` with passing XML `<tool_call>` + vision assertions sets `"verified_real_load"`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --frozen pytest tests/test_export.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `preflight.py`, `merger.py`, `gguf.py`, and `smoke.py`**

Ensure SHA256 hashes, converter version string, and explicit `mmproj_pairing` map are written into `export_report.json`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --frozen pytest tests/test_export.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/aiinfra/export tests/test_export.py
git commit -m "feat: add stage-aware export preflight, multimodal weight verification, and real-load smoke gates"
```

---

### Task 8: Unified CLI (`preflight`/`prepare-data`/`train`/`sync`/`restore`/`eval`/`export`/`colab-launch`/`generate-notebook`), E2E Tests & README

**Files:**
- Create: `src/aiinfra/cli.py`, `src/aiinfra/__main__.py`
- Modify: `pyproject.toml` (register `[project.scripts] aiinfra = "aiinfra.cli:app"`)
- Create: `README.md`
- Test: `tests/test_cli_e2e.py`

**Interfaces:**
- Consumes: All modules from Tasks 1–7.
- Produces:
  - Typer CLI `aiinfra` exposing ALL 9 subcommands: `preflight`, `prepare-data`, `train`, `sync`, `restore`, `eval`, `export`, `colab-launch`, `generate-notebook`.

- [ ] **Step 1: Write failing tests in `tests/test_cli_e2e.py`**

Tests MUST verify:
- `test_cli_help_lists_all_9_subcommands`: asserts `preflight`, `prepare-data`, `train`, `sync`, `restore`, `eval`, `export`, `colab-launch`, `generate-notebook`.
- `test_cli_preflight_zero_cost_end_to_end`: runs `aiinfra preflight --data configs/data/smoke_local.yaml --stage configs/stages/sft_smoke.yaml` and asserts exit code 0, valid `dataset_manifest.json`, XML template validation pass, notebook sync check pass, and zero GPU/network/CU usage.
- `test_cli_sync_and_restore_roundtrip`: runs `aiinfra sync` then `aiinfra restore` against a temp Drive directory and verifies SHA256 verification + pointer restoration.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --frozen pytest tests/test_cli_e2e.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `src/aiinfra/cli.py`, `src/aiinfra/__main__.py`, update `pyproject.toml` (+ `uv lock`), and write `README.md`**

`README.md` MUST clearly distinguish: (1) Zero-Colab-CU local preflight & offline unit tests, (2) Local CPU/Docker integration verification, and (3) Pending Colab GPU / local 27B GGUF empirical runs.

- [ ] **Step 4: Run full local verification suite**

Run: `uv sync --locked --extra dev && uv run --frozen pytest -v -m "not docker"`
Run: `uv run --frozen aiinfra preflight --data configs/data/smoke_local.yaml --stage configs/stages/sft_smoke.yaml`
Run: `uv run --frozen pytest tests/test_docker_integration.py -m docker -v` (if Docker daemon is active).

- [ ] **Step 5: Commit**

```bash
git add src/aiinfra/cli.py src/aiinfra/__main__.py pyproject.toml uv.lock README.md tests/test_cli_e2e.py
git commit -m "feat: wire full aiinfra CLI with sync/restore, zero-cost preflight, and README"
```
