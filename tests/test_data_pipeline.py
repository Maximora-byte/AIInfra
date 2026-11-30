from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aiinfra.config_schema import (
    DataMixConfig,
    DataSourceSpec,
    UnverifiedConfigError,
    load_yaml_model,
)
from aiinfra.data_pipeline import (
    CanonicalSample,
    ChatMessage,
    DatasetManifest,
    ToolCall,
    build_datasets,
    check_split_leakage,
    content_fingerprint,
    deduplicate_samples,
    generate_local_smoke_samples,
    load_source_samples,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_DATA_CONFIG_PATH = REPO_ROOT / "configs" / "data" / "smoke_local.yaml"


def _make_sample(
    sample_id: str,
    group_id: str,
    user_text: str,
    assistant_text: str,
    *,
    source_repo: str = "SWE-bench/SWE-smith",
    source_revision: str = "2222222222222222222222222222222222222222",
    domain: str = "coding",
    enable_thinking: bool = True,
    thinking: str | None = "Analyze the problem step by step.",
) -> CanonicalSample:
    return CanonicalSample(
        sample_id=sample_id,
        group_id=group_id,
        source_repo=source_repo,
        source_revision=source_revision,
        domain=domain,  # type: ignore[arg-type]
        enable_thinking=enable_thinking,
        messages=[
            ChatMessage(role="user", content=user_text),
            ChatMessage(
                role="assistant",
                content=assistant_text,
                thinking=thinking if enable_thinking else None,
            ),
        ],
    )


def test_exact_dedup_removes_identical_messages_only_and_preserves_numeric_differences() -> (
    None
):
    dup_1 = _make_sample(
        sample_id="dup-1",
        group_id="grp-dup-1",
        user_text="Fix null pointer dereference in parser",
        assistant_text="Add a null check before dereferencing ptr.",
    )
    dup_2 = _make_sample(
        sample_id="dup-2",
        group_id="grp-dup-2",
        user_text="\r\nFix null pointer dereference in parser   \r\n",
        assistant_text="Add a null check before dereferencing ptr.\t \n\n",
    )
    issue_1 = _make_sample(
        sample_id="num-1",
        group_id="grp-num-1",
        user_text="Fix issue 1: buffer overflow",
        assistant_text="Use bounded memcpy for buffer 1.",
    )
    issue_2 = _make_sample(
        sample_id="num-2",
        group_id="grp-num-2",
        user_text="Fix issue 2: buffer overflow",
        assistant_text="Use bounded memcpy for buffer 2.",
    )
    cwe_119 = _make_sample(
        sample_id="cwe-119",
        group_id="grp-cwe-119",
        user_text="Analyze CWE-119 in network handler",
        assistant_text="Mitigate CWE-119 with bounds validation.",
        domain="security_code",
    )
    cwe_120 = _make_sample(
        sample_id="cwe-120",
        group_id="grp-cwe-120",
        user_text="Analyze CWE-120 in network handler",
        assistant_text="Mitigate CWE-120 with bounds validation.",
        domain="security_code",
    )

    assert content_fingerprint(dup_1) == content_fingerprint(dup_2)
    assert content_fingerprint(issue_1) != content_fingerprint(issue_2)
    assert content_fingerprint(cwe_119) != content_fingerprint(cwe_120)

    deduped, removed = deduplicate_samples(
        [dup_1, dup_2, issue_1, issue_2, cwe_119, cwe_120]
    )
    assert removed == 1
    assert [s.sample_id for s in deduped] == [
        "dup-1",
        "num-1",
        "num-2",
        "cwe-119",
        "cwe-120",
    ]


def test_active_leakage_detector_catches_prompt_and_group_overlap() -> None:
    train = [
        _make_sample(
            sample_id="tr-prompt-leak",
            group_id="grp-train-only",
            user_text="Audit the auth middleware for session fixation.",
            assistant_text="Regenerate session ID after login.",
            domain="security_code",
        ),
        _make_sample(
            sample_id="tr-group-leak",
            group_id="repo-openssl-cve-123",
            user_text="Inspect X509 parser certificate chain check.",
            assistant_text="Validate depth limit before traversal.",
            domain="security_code",
        ),
    ]
    test = [
        _make_sample(
            sample_id="te-prompt-leak",
            group_id="grp-test-only",
            user_text="Audit the auth middleware for session fixation.",
            assistant_text="Regenerate session ID after login.",
            domain="security_code",
        ),
        _make_sample(
            sample_id="te-group-leak",
            group_id="repo-openssl-cve-123",
            user_text="Check ASN.1 integer decoding overflow in OpenSSL.",
            assistant_text="Reject negative or oversized DER lengths.",
            domain="security_code",
        ),
    ]

    violations = check_split_leakage(train, [], test)
    assert len(violations) >= 2
    joined = "\n".join(violations)
    assert "fingerprint" in joined.lower()
    assert "repo-openssl-cve-123" in joined


def test_group_aware_split_isolates_same_repo_or_cve_group(tmp_path: Path) -> None:
    samples: list[CanonicalSample] = []
    for i in range(5):
        samples.append(
            _make_sample(
                sample_id=f"cve-a-{i}",
                group_id="repo-openssl-cve-123",
                user_text=f"Investigate CVE-123 case {i} in openssl.",
                assistant_text=f"Patch CVE-123 case {i} safely.",
                domain="security_code",
            )
        )
        samples.append(
            _make_sample(
                sample_id=f"cve-b-{i}",
                group_id="repo-curl-cve-456",
                user_text=f"Investigate CVE-456 case {i} in curl.",
                assistant_text=f"Patch CVE-456 case {i} safely.",
                domain="security_code",
            )
        )
    for j in range(12):
        samples.append(
            _make_sample(
                sample_id=f"uniq-{j}",
                group_id=f"unique-group-{j}",
                user_text=f"Solve coding problem {j} cleanly.",
                assistant_text=f"Solution for coding problem {j}.",
            )
        )

    config = DataMixConfig(
        name="group_split_test",
        val_ratio=0.15,
        test_ratio=0.15,
        min_thinking_ratio=0.70,
        seed=42,
    )
    manifest = build_datasets(
        samples=samples,
        config=config,
        token_counter=lambda s: 32,
        max_seq_length=256,
        output_dir=tmp_path,
    )
    assert manifest.leakage_violations == 0

    split_samples: dict[str, list[CanonicalSample]] = {}
    for split_name in ("train", "val", "test"):
        lines = (tmp_path / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
        split_samples[split_name] = [
            CanonicalSample.model_validate_json(line) for line in lines if line.strip()
        ]

    assert check_split_leakage(
        split_samples["train"], split_samples["val"], split_samples["test"]
    ) == []

    for target_group in ("repo-openssl-cve-123", "repo-curl-cve-456"):
        counts_per_split = [
            sum(1 for s in split_samples[name] if s.group_id == target_group)
            for name in ("train", "val", "test")
        ]
        assert sorted(counts_per_split) == [0, 0, 5]


def test_overlength_samples_dropped_not_truncated_and_warn_above_30_percent(
    tmp_path: Path,
) -> None:
    swe_source = DataSourceSpec(
        name="swe_smith",
        repo_id="SWE-bench/SWE-smith",
        revision="2222222222222222222222222222222222222222",
        domain="coding",
        group_key="repo",
    )
    config = DataMixConfig(
        name="overlength_test",
        sources=[swe_source],
        min_thinking_ratio=0.70,
        overlength_drop_warn_threshold=0.30,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )

    samples: list[CanonicalSample] = []
    for i in range(10):
        is_overlength = i >= 6
        body = (
            ("long_token " * 140) + f"END_MARKER_{i}"
            if is_overlength
            else f"Concise full answer for task {i} END_MARKER_{i}"
        )
        samples.append(
            _make_sample(
                sample_id=f"swe-{i}",
                group_id=f"swe-repo-{i}",
                user_text=f"Fix issue {i} in SWE-smith.",
                assistant_text=body,
                source_repo=swe_source.repo_id,
                source_revision=swe_source.revision,
                domain="coding",
                enable_thinking=True,
            )
        )

    def word_token_counter(sample: CanonicalSample) -> int:
        return sum(
            len((m.content + " " + (m.thinking or "")).split())
            for m in sample.messages
        )

    manifest = build_datasets(
        samples=samples,
        config=config,
        token_counter=word_token_counter,
        max_seq_length=100,
        output_dir=tmp_path,
    )

    stats = manifest.sources["swe_smith"]
    assert stats.total == 10
    assert stats.dropped_overlength == 4
    assert stats.kept == 6
    assert stats.drop_rate == pytest.approx(0.4)
    assert any("swe_smith" in w for w in manifest.warnings)
    assert manifest.total_kept == 6
    assert sum(manifest.split_counts.values()) == 6

    manifest_file = tmp_path / "dataset_manifest.json"
    assert manifest_file.exists()
    loaded_manifest = DatasetManifest.model_validate_json(
        manifest_file.read_text(encoding="utf-8")
    )
    assert loaded_manifest.sources["swe_smith"].drop_rate == pytest.approx(0.4)

    kept_by_id: dict[str, CanonicalSample] = {}
    for split_name in ("train", "val", "test"):
        split_path = tmp_path / f"{split_name}.jsonl"
        assert split_path.exists()
        actual_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
        assert manifest.split_sha256[split_name] == actual_sha
        for line in split_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sample = CanonicalSample.model_validate_json(line)
                kept_by_id[sample.sample_id] = sample

    assert set(kept_by_id.keys()) == {f"swe-{i}" for i in range(6)}
    for i in range(6):
        assert kept_by_id[f"swe-{i}"].messages[-1].content == (
            f"Concise full answer for task {i} END_MARKER_{i}"
        )


def test_thinking_ratio_below_threshold_fails_gate(tmp_path: Path) -> None:
    config = DataMixConfig(
        name="thinking_gate_test",
        min_thinking_ratio=0.70,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )
    samples = [
        _make_sample(
            sample_id=f"sample-{i}",
            group_id=f"group-{i}",
            user_text=f"Question {i}",
            assistant_text=f"Answer {i}",
            enable_thinking=(i < 5),
        )
        for i in range(10)
    ]

    with pytest.raises(ValueError, match="thinking_ratio"):
        build_datasets(
            samples=samples,
            config=config,
            token_counter=lambda s: 20,
            max_seq_length=256,
            output_dir=tmp_path,
        )


def test_local_smoke_fixture_loader_and_roundtrip(tmp_path: Path) -> None:
    smoke_samples = generate_local_smoke_samples()
    assert len(smoke_samples) >= 12
    assert {s.domain for s in smoke_samples} == {
        "security_code",
        "coding",
        "agent_tool",
        "reasoning_anchor",
    }
    assert len({s.group_id for s in smoke_samples}) == len(smoke_samples)

    thinking_count = sum(1 for s in smoke_samples if s.enable_thinking)
    non_thinking_count = sum(1 for s in smoke_samples if not s.enable_thinking)
    assert thinking_count / len(smoke_samples) >= 0.75
    assert non_thinking_count >= 1

    has_tool_call_thinking = any(
        s.enable_thinking and any(m.tool_calls for m in s.messages)
        for s in smoke_samples
    )
    has_tool_call_non_thinking = any(
        not s.enable_thinking and any(m.tool_calls for m in s.messages)
        for s in smoke_samples
    )
    assert has_tool_call_thinking
    assert has_tool_call_non_thinking

    smoke_config = load_yaml_model(SMOKE_DATA_CONFIG_PATH, DataMixConfig)
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    for src in smoke_config.sources:
        matching = [s for s in smoke_samples if s.source_repo == src.repo_id]
        assert matching, f"Expected smoke samples for {src.repo_id}"
        (fixture_dir / f"{src.name}.jsonl").write_text(
            "\n".join(s.model_dump_json() for s in matching) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    reloaded: list[CanonicalSample] = []
    for src in smoke_config.sources:
        reloaded.extend(load_source_samples(src, fixture_dir=fixture_dir))

    out_dir = tmp_path / "out"
    manifest = build_datasets(
        samples=reloaded,
        config=smoke_config,
        token_counter=lambda s: sum(len(m.content.split()) for m in s.messages),
        max_seq_length=4096,
        output_dir=out_dir,
    )
    assert manifest.leakage_violations == 0
    assert manifest.thinking_ratio >= 0.70
    assert manifest.duplicates_removed == 0
    assert manifest.split_counts["train"] > 0
    assert manifest.split_counts["val"] > 0
    assert manifest.split_counts["test"] > 0


def test_source_normalizers_cover_known_dataset_shapes(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "hf_fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)

    # 1. cybersec_cwe_fixes / cwe-bench prompt+response via field_mapping
    cwe_src = DataSourceSpec(
        name="cwe-bench",
        repo_id="aiinfra-curated/cwe-bench",
        revision="1111111111111111111111111111111111111111",
        domain="security_code",
        group_key="cve_or_repo_id",
        field_mapping={"prompt": "instruction", "response": "patch_analysis"},
        max_samples=1,
    )
    (fixture_dir / "cwe-bench.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "cwe-row-1",
                        "cve_or_repo_id": "CVE-2024-0001",
                        "instruction": "Fix CWE-78 command injection in helper.",
                        "patch_analysis": "<think>Use subprocess list args.</think>\nPatched.",
                    }
                ),
                json.dumps(
                    {
                        "id": "cwe-row-2",
                        "cve_or_repo_id": "CVE-2024-0002",
                        "instruction": "Extra row beyond max_samples.",
                        "patch_analysis": "Ignored.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cwe_samples = load_source_samples(cwe_src, fixture_dir=fixture_dir)
    assert len(cwe_samples) == 1
    assert cwe_samples[0].group_id == "CVE-2024-0001"
    assert cwe_samples[0].enable_thinking is True
    assert cwe_samples[0].messages[-1].thinking == "Use subprocess list args."
    assert cwe_samples[0].messages[-1].content == "Patched."

    # 2. Toucan-1.5M OpenAI nested tool_calls + JSON-encoded tools & arguments
    toucan_src = DataSourceSpec(
        name="toucan_1_5m",
        repo_id="Agent-Ark/Toucan-1.5M",
        revision="3333333333333333333333333333333333333333",
        domain="agent_tool",
        group_key="conversation_group",
        field_mapping={"messages": "messages", "tools": "tools"},
    )
    (fixture_dir / "toucan_1_5m.jsonl").write_text(
        json.dumps(
            {
                "uuid": "toucan-1",
                "conversation_group": "tg-99",
                "tools": json.dumps(
                    [
                        {
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "description": "Read a file",
                                "parameters": {"type": "object"},
                            },
                        }
                    ]
                ),
                "messages": [
                    {"role": "user", "content": "Read src/app.py lines 1 to 10."},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Need to read src/app.py first.",
                        "tool_calls": [
                            {
                                "id": "call_read_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps(
                                        {"path": "src/app.py", "line_range": [1, 10]}
                                    ),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_read_1",
                        "name": "read_file",
                        "content": "def main():\n    return 0\n",
                    },
                    {
                        "role": "assistant",
                        "content": "src/app.py defines main returning 0.",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    toucan_samples = load_source_samples(toucan_src, fixture_dir=fixture_dir)
    assert len(toucan_samples) == 1
    ts = toucan_samples[0]
    assert ts.group_id == "tg-99"
    assert ts.enable_thinking is True
    assert len(ts.tools) == 1
    assert ts.messages[1].thinking == "Need to read src/app.py first."
    assert ts.messages[1].tool_calls == [
        ToolCall(
            id="call_read_1",
            name="read_file",
            arguments={"path": "src/app.py", "line_range": [1, 10]},
        )
    ]
    assert ts.messages[2].role == "tool"
    assert ts.messages[2].tool_call_id == "call_read_1"

    # 3. OpenThoughts-114k ShareGPT conversations with <think> extraction
    ot_src = DataSourceSpec(
        name="openthoughts_114k",
        repo_id="open-thoughts/OpenThoughts-114k",
        revision="4444444444444444444444444444444444444444",
        domain="reasoning_anchor",
        group_key="problem_id",
        field_mapping={"messages": "conversations"},
    )
    (fixture_dir / "openthoughts_114k.jsonl").write_text(
        json.dumps(
            {
                "problem_id": "ot-42",
                "system": "Think carefully.",
                "conversations": [
                    {"from": "human", "value": "Prove 2 + 2 = 4 in Peano arithmetic."},
                    {
                        "from": "gpt",
                        "value": "<think>Apply successor axiom twice.</think>\nBy Peano axioms, 2 + 2 = 4.",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ot_samples = load_source_samples(ot_src, fixture_dir=fixture_dir)
    assert len(ot_samples) == 1
    ot = ot_samples[0]
    assert ot.group_id == "ot-42"
    assert ot.messages[0].role == "system"
    assert ot.messages[1].role == "user"
    assert ot.messages[2].role == "assistant"
    assert ot.messages[2].thinking == "Apply successor axiom twice."
    assert ot.messages[2].content == "By Peano axioms, 2 + 2 = 4."
    assert ot.enable_thinking is True

    # 4. Primus-Instruct (instruction + input + output, no thinking)
    primus_inst_src = DataSourceSpec(
        name="primus_instruct",
        repo_id="trendmicro-ailab/Primus-Instruct",
        revision="5555555555555555555555555555555555555555",
        domain="security_code",
    )
    (fixture_dir / "primus_instruct.jsonl").write_text(
        json.dumps(
            {
                "id": "pi-1",
                "instruction": "Classify this vulnerability.",
                "input": "strcpy(buf, user_in);",
                "output": "CWE-120 Classic Buffer Overflow.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pi_samples = load_source_samples(primus_inst_src, fixture_dir=fixture_dir)
    assert len(pi_samples) == 1
    assert "strcpy(buf, user_in);" in pi_samples[0].messages[0].content
    assert pi_samples[0].enable_thinking is False

    # 5. Primus-Reasoning (prompt + reasoning + response)
    primus_reason_src = DataSourceSpec(
        name="primus_reasoning",
        repo_id="trendmicro-ailab/Primus-Reasoning",
        revision="6666666666666666666666666666666666666666",
        domain="security_code",
    )
    (fixture_dir / "primus_reasoning.jsonl").write_text(
        json.dumps(
            {
                "id": "pr-1",
                "prompt": "Why does disabling TLS hostname verification break security?",
                "reasoning": "MITM attackers can present any valid cert for another domain.",
                "response": "It allows man-in-the-middle impersonation.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pr_samples = load_source_samples(primus_reason_src, fixture_dir=fixture_dir)
    assert len(pr_samples) == 1
    assert pr_samples[0].enable_thinking is True
    assert pr_samples[0].messages[1].thinking is not None

    # 6. OpenCodeReasoning-2 + SWE-smith
    ocr_src = DataSourceSpec(
        name="opencodereasoning_2",
        repo_id="nvidia/OpenCodeReasoning-2",
        revision="7777777777777777777777777777777777777777",
        domain="coding",
    )
    (fixture_dir / "opencodereasoning_2.jsonl").write_text(
        json.dumps(
            {
                "id": "ocr-1",
                "question": "Implement binary search.",
                "deepseek_solution": "<think>Track lo and hi.</think>\nUse bisect.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ocr_samples = load_source_samples(ocr_src, fixture_dir=fixture_dir)
    assert len(ocr_samples) == 1
    assert ocr_samples[0].messages[1].thinking == "Track lo and hi."
    assert ocr_samples[0].messages[1].content == "Use bisect."

    swe_src = DataSourceSpec(
        name="swe_smith",
        repo_id="SWE-bench/SWE-smith",
        revision="2222222222222222222222222222222222222222",
        domain="coding",
        group_key="repo",
    )
    (fixture_dir / "swe_smith.jsonl").write_text(
        json.dumps(
            {
                "instance_id": "swe-1",
                "repo": "psf/requests",
                "messages": [
                    {"role": "user", "content": "Fix redirect header leak."},
                    {
                        "role": "assistant",
                        "content": "Strip Authorization on cross-origin redirect.",
                        "thinking": "Check rebuild_auth.",
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    swe_samples = load_source_samples(swe_src, fixture_dir=fixture_dir)
    assert len(swe_samples) == 1
    assert swe_samples[0].group_id == "psf/requests"
    assert swe_samples[0].enable_thinking is True

    # Missing fixture file fails clearly
    missing_src = DataSourceSpec(
        name="does_not_exist",
        repo_id="org/missing",
        revision="8888888888888888888888888888888888888888",
        domain="coding",
    )
    with pytest.raises(FileNotFoundError):
        load_source_samples(missing_src, fixture_dir=fixture_dir)


def test_load_source_samples_hf_lazy_import_uses_pinned_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    captured: dict[str, object] = {}

    def fake_load_dataset(repo_id: str, split: str, revision: str):
        captured["repo_id"] = repo_id
        captured["split"] = split
        captured["revision"] = revision
        return [
            {
                "id": "hf-1",
                "repo": "org/repo-pinned",
                "messages": [
                    {"role": "user", "content": "Solve task 1."},
                    {
                        "role": "assistant",
                        "content": "Done.",
                        "thinking": "Step 1.",
                    },
                ],
            },
            {
                "id": "hf-2",
                "repo": "org/repo-pinned-2",
                "messages": [
                    {"role": "user", "content": "Solve task 2."},
                    {"role": "assistant", "content": "Done 2."},
                ],
            },
        ]

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    src = DataSourceSpec(
        name="swe_smith_trajectories",
        repo_id="SWE-bench/SWE-smith-trajectories",
        revision="08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
        revision_verified=True,
        domain="coding",
        group_key="instance_id",
        max_samples=1,
    )
    loaded = load_source_samples(src, fixture_dir=None)
    assert captured == {
        "repo_id": "SWE-bench/SWE-smith-trajectories",
        "split": "train",
        "revision": "08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
    }
    assert len(loaded) == 1
    assert loaded[0].group_id == "org/repo-pinned"
    assert loaded[0].source_revision == "08e109b4a59eaeebf80e4675cd125d42e7ac99a4"


def test_load_source_samples_blocks_unverified_or_placeholder_revisions_before_hf_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    calls = 0

    def _forbidden_load_dataset(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("load_dataset must not be called for unverified sources")

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = _forbidden_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    for bad_src in [
        DataSourceSpec(
            name="unverified",
            repo_id="org/dataset",
            revision="08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
            revision_verified=False,
            domain="coding",
        ),
        DataSourceSpec(
            name="abbreviated",
            repo_id="org/dataset",
            revision="08e109b",
            revision_verified=True,
            domain="coding",
        ),
        DataSourceSpec(
            name="placeholder",
            repo_id="org/dataset",
            revision="1" * 40,
            revision_verified=True,
            domain="coding",
        ),
    ]:
        with pytest.raises(UnverifiedConfigError):
            load_source_samples(bad_src, fixture_dir=None)

    assert calls == 0

    # local/* smoke source still runs offline without calling load_dataset
    local_src = DataSourceSpec(
        name="smoke_coding",
        repo_id="local/smoke-coding",
        revision="bbbbbbb222222222222222222222222222222222",
        revision_verified=False,
        domain="coding",
        max_samples=2,
    )
    local_samples = load_source_samples(local_src, fixture_dir=None)
    assert len(local_samples) == 2
    assert calls == 0


def test_real_hf_dataset_schemas_and_loader_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from aiinfra.templates.qwen38 import OfflineQwen38Processor
    from aiinfra.templates.validator import validate_sample_template

    processor = OfflineQwen38Processor()
    sft_mix = load_yaml_model(REPO_ROOT / "configs" / "data" / "sft_v1_mix.yaml", DataMixConfig)
    sft_short = load_yaml_model(
        REPO_ROOT / "configs" / "data" / "sft_short_compare.yaml", DataMixConfig
    )
    mix_by_name = {src.name: src for src in sft_mix.sources}
    short_by_name = {src.name: src for src in sft_short.sources}

    recorded_calls: list[dict[str, object]] = []
    dataset_rows_by_key: dict[tuple[str, str | None, str], list[dict[str, object]]] = {
        ("SWE-bench/SWE-smith-trajectories", None, "tool"): [
            {
                "instance_id": "psf__requests-1234",
                "messages": [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "You are a repo agent."}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Inspect auth redirect bug."},
                            {"type": "text", "text": "Return minimal patch."},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Reading sessions.py."}],
                        "thought": "Check rebuild_auth before editing.",
                        "tool_calls": [
                            {
                                "id": "call_swe_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": json.dumps({"path": "sessions.py"}),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "content": [{"type": "text", "text": "def rebuild_auth(): pass"}],
                        "tool_call_ids": ["call_swe_1"],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Patch verified."}],
                        "thought": "Everything looks consistent.",
                    },
                ],
            }
        ],
        ("Agent-Ark/Toucan-1.5M", "SFT", "train"): [
            {
                "uuid": "toucan-uuid-1",
                "tools": json.dumps(
                    [
                        {
                            "type": "function",
                            "function": {
                                "name": "lookup_cve",
                                "description": "Look up CVE details.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"cve_id": {"type": "string"}},
                                    "required": ["cve_id"],
                                },
                            },
                        }
                    ]
                ),
                "messages": [
                    {"role": "system", "content": "You have security tools."},
                    {"role": "user", "content": "Fetch summary for CVE-2024-1234."},
                    {
                        "role": "assistant",
                        "content": "<think>Call lookup_cve for CVE-2024-1234.</think>",
                    },
                    {
                        "role": "tool_call",
                        "content": json.dumps(
                            {
                                "name": "lookup_cve",
                                "arguments": {"cve_id": "CVE-2024-1234"},
                            }
                        ),
                    },
                    {
                        "role": "tool_response",
                        "content": json.dumps({"severity": "HIGH"}),
                    },
                    {
                        "role": "assistant",
                        "content": "<think>Summarize severity.</think>\nCVE-2024-1234 is HIGH severity.",
                    },
                ],
            },
            {
                "uuid": "toucan-uuid-2",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "ping_host",
                            "description": "Check host status.",
                            "parameters": {
                                "type": "object",
                                "properties": {"host": {"type": "string"}},
                                "required": ["host"],
                            },
                        },
                    }
                ],
                "messages": [
                    {"role": "user", "content": "Check localhost."},
                    {
                        "role": "tool_call",
                        "content": {"name": "ping_host", "arguments": {"host": "localhost"}},
                    },
                    {"role": "tool", "content": "ok"},
                    {"role": "assistant", "content": "Host localhost is ok."},
                ],
            },
        ],
        ("open-thoughts/OpenThoughts-114k", "default", "train"): [
            {
                "problem_id": "ot-prob-7",
                "system": "Solve step by step.",
                "conversations": [
                    {"from": "human", "value": "What is 17 * 19?"},
                    {
                        "from": "gpt",
                        "value": (
                            "<|begin_of_thought|>\n"
                            "17 * (20 - 1) = 340 - 17 = 323.\n"
                            "<|end_of_thought|>\n\n"
                            "<|begin_of_solution|>\n"
                            "323\n"
                            "<|end_of_solution|>"
                        ),
                    },
                ],
            }
        ],
        ("trendmicro-ailab/Primus-Reasoning", None, "train"): [
            {
                "prompt": "Why should SQL queries be parameterized?",
                "prompt_id": "primus-pid-99",
                "messages": [
                    {"role": "user", "content": "Why should SQL queries be parameterized?"},
                    {
                        "role": "assistant",
                        "content": (
                            "<|reserved_special_token_0|>\n"
                            "Untrusted input concatenated into SQL alters query structure.\n"
                            "<|reserved_special_token_1|>\n"
                            "Parameterization separates code from data and prevents SQL injection."
                        ),
                    },
                ],
            }
        ],
    }

    def fake_load_dataset(
        repo_id: str,
        *,
        name: str | None = None,
        split: str = "train",
        revision: str,
        streaming: bool = False,
    ):
        recorded_calls.append(
            {
                "repo_id": repo_id,
                "name": name,
                "split": split,
                "revision": revision,
                "streaming": streaming,
            }
        )
        return dataset_rows_by_key[(repo_id, name, split)]

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    # 1. SWE-bench/SWE-smith-trajectories (split="tool", content blocks, thought, tool_call_ids)
    swe_samples = load_source_samples(mix_by_name["swe_smith_trajectories"])
    assert len(swe_samples) == 1
    swe = swe_samples[0]
    assert swe.group_id == "psf__requests-1234"
    assert swe.enable_thinking is True
    assert swe.messages[0].content == "You are a repo agent."
    assert swe.messages[1].content == "Inspect auth redirect bug.\nReturn minimal patch."
    assert swe.messages[2].thinking == "Check rebuild_auth before editing."
    assert swe.messages[2].content == "Reading sessions.py."
    assert swe.messages[2].tool_calls == [
        ToolCall(id="call_swe_1", name="read_file", arguments={"path": "sessions.py"})
    ]
    assert swe.messages[3].role == "tool"
    assert swe.messages[3].tool_call_id == "call_swe_1"
    assert swe.messages[3].content == "def rebuild_auth(): pass"
    assert swe.messages[4].thinking == "Everything looks consistent."
    assert swe.messages[4].content == "Patch verified."
    swe_val = validate_sample_template(swe, processor, 4096)
    assert swe_val.valid is True, swe_val.errors

    # 2. Agent-Ark/Toucan-1.5M (config_name="SFT", role="tool_call", max_samples streaming)
    toucan_samples = load_source_samples(short_by_name["toucan_1_5m"])
    assert len(toucan_samples) == 2
    tc_merged, tc_new = toucan_samples
    assert tc_merged.group_id == "toucan-uuid-1"
    assert tc_merged.enable_thinking is True
    assert tc_merged.messages[2].role == "assistant"
    assert tc_merged.messages[2].thinking == "Call lookup_cve for CVE-2024-1234."
    assert tc_merged.messages[2].tool_calls == [
        ToolCall(
            id="call_3_0",
            name="lookup_cve",
            arguments={"cve_id": "CVE-2024-1234"},
        )
    ]
    assert tc_merged.messages[3].role == "tool"
    assert tc_merged.messages[4].thinking == "Summarize severity."
    assert tc_merged.messages[4].content == "CVE-2024-1234 is HIGH severity."
    tc_merged_val = validate_sample_template(tc_merged, processor, 4096)
    assert tc_merged_val.valid is True, tc_merged_val.errors

    assert tc_new.group_id == "toucan-uuid-2"
    assert tc_new.enable_thinking is False
    assert tc_new.messages[1].role == "assistant"
    assert tc_new.messages[1].tool_calls == [
        ToolCall(id="call_1_0", name="ping_host", arguments={"host": "localhost"})
    ]
    tc_new_val = validate_sample_template(tc_new, processor, 4096)
    assert tc_new_val.valid is True, tc_new_val.errors

    # 3. open-thoughts/OpenThoughts-114k (config_name="default", begin/end_of_thought & solution tags)
    ot_samples = load_source_samples(short_by_name["openthoughts_114k"])
    assert len(ot_samples) == 1
    ot = ot_samples[0]
    assert ot.group_id == "ot-prob-7"
    assert ot.enable_thinking is True
    assert ot.messages[0].role == "system"
    assert ot.messages[2].thinking == "17 * (20 - 1) = 340 - 17 = 323."
    assert ot.messages[2].content == "323"
    ot_val = validate_sample_template(ot, processor, 4096)
    assert ot_val.valid is True, ot_val.errors

    # 4. trendmicro-ailab/Primus-Reasoning (split="train", prompt_id, reserved_special_token_0/1)
    primus_samples = load_source_samples(mix_by_name["primus_reasoning"])
    assert len(primus_samples) == 1
    pr = primus_samples[0]
    assert pr.group_id == "primus-pid-99"
    assert pr.enable_thinking is True
    assert pr.messages[1].thinking == "Untrusted input concatenated into SQL alters query structure."
    assert pr.messages[1].content == "Parameterization separates code from data and prevents SQL injection."
    pr_val = validate_sample_template(pr, processor, 4096)
    assert pr_val.valid is True, pr_val.errors

    assert recorded_calls == [
        {
            "repo_id": "SWE-bench/SWE-smith-trajectories",
            "name": None,
            "split": "tool",
            "revision": "08e109b4a59eaeebf80e4675cd125d42e7ac99a4",
            "streaming": True,
        },
        {
            "repo_id": "Agent-Ark/Toucan-1.5M",
            "name": "SFT",
            "split": "train",
            "revision": "0df3cf37f2abefb380370cfb02eabea2a35ae782",
            "streaming": True,
        },
        {
            "repo_id": "open-thoughts/OpenThoughts-114k",
            "name": "default",
            "split": "train",
            "revision": "bd093c3994fd54d2390985b66988ddf282a55eb6",
            "streaming": True,
        },
        {
            "repo_id": "trendmicro-ailab/Primus-Reasoning",
            "name": None,
            "split": "train",
            "revision": "9706c39afcb1649e2212498edba59e901e1535f9",
            "streaming": True,
        },
    ]


def test_toucan_python_literal_tool_call_and_blank_key_sanitization_validates_cleanly(
    tmp_path: Path,
) -> None:
    from aiinfra.data_pipeline.loaders import _normalize_tool_calls
    from aiinfra.templates.qwen38 import OfflineQwen38Processor
    from aiinfra.templates.validator import validate_sample_template

    fixture_dir = tmp_path / "toucan_literal"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    toucan_src = DataSourceSpec(
        name="toucan_1_5m",
        repo_id="Agent-Ark/Toucan-1.5M",
        revision="0df3cf37f2abefb380370cfb02eabea2a35ae782",
        revision_verified=True,
        config_name="SFT",
        split="train",
        domain="agent_tool",
        group_key="uuid",
        field_mapping={"messages": "messages", "tools": "tools"},
    )
    rows = [
        {
            "uuid": "toucan-pylit-1",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lyrical-mcp-find_rhymes",
                        "description": "Find rhymes.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input_word": {"type": "string"},
                                "year": {"type": "string"},
                            },
                        },
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "Find rhymes for smile from 2024."},
                {
                    "role": "tool_call",
                    "content": (
                        "{'name': 'lyrical-mcp-find_rhymes', "
                        "'arguments': '{\"input_word\": \"smile\", \"year\": \"2024\", \"\": \"\"}'}"
                    ),
                },
                {"role": "tool_response", "content": '{"rhymes": ["mile", "style"]}'},
                {"role": "assistant", "content": "Rhymes include mile and style."},
            ],
        },
        {
            "uuid": "toucan-pylit-2",
            "tools": [],
            "messages": [
                {"role": "user", "content": "List models and lookup details."},
                {
                    "role": "tool_call",
                    "content": (
                        "[{'name': 'mcpollinations-listTextModels', "
                        "'arguments': '{\"\": \"\", \"   \": \"ignored\"}'}, "
                        "{'name': 'lookup', 'arguments': \"{'q': 'solar', '': ''}\"}]"
                    ),
                },
                {"role": "tool_response", "content": "['openai']"},
                {"role": "tool_response", "content": "{'ok': True}"},
                {"role": "assistant", "content": "Listed models and looked up solar."},
            ],
        },
    ]
    (fixture_dir / "toucan_1_5m.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    samples = load_source_samples(toucan_src, fixture_dir=fixture_dir)
    assert len(samples) == 2

    processor = OfflineQwen38Processor()
    first = samples[0]
    assert first.messages[1].role == "assistant"
    assert first.messages[1].tool_calls == [
        ToolCall(
            id="call_1_0",
            name="lyrical-mcp-find_rhymes",
            arguments={"input_word": "smile", "year": "2024"},
        )
    ]
    res_first = validate_sample_template(first, processor, max_seq_length=4096)
    assert res_first.valid is True, res_first.errors
    assert res_first.parsed_tool_calls_count == 1

    second = samples[1]
    assert second.messages[1].tool_calls == [
        ToolCall(id="call_1_0", name="mcpollinations-listTextModels", arguments={}),
        ToolCall(id="call_1_1", name="lookup", arguments={"q": "solar"}),
    ]
    res_second = validate_sample_template(second, processor, max_seq_length=4096)
    assert res_second.valid is True, res_second.errors
    assert res_second.parsed_tool_calls_count == 2

    # Direct _normalize_tool_calls also parses Python literal dicts/lists and strips blank keys
    direct_calls = _normalize_tool_calls(
        "{'name': 'ping_host', 'arguments': \"{'host': 'localhost', '': '', '  ': 1}\"}",
        msg_index=0,
    )
    assert direct_calls == [
        ToolCall(id="call_0_0", name="ping_host", arguments={"host": "localhost"})
    ]


def test_dedup_preserves_python_indentation_and_deduplicates_line_endings_and_trailing_ws() -> None:
    indented_block = "if flag:\n    authorize()\n    transfer()"
    unindented_transfer = "if flag:\n    authorize()\ntransfer()"
    crlf_trailing_variant = "\r\nif flag:   \r\n    authorize()\t \r\n    transfer()  \r\n\n"
    leading_indent_first_line = "    authorize()"
    no_indent_first_line = "authorize()"

    sample_a = _make_sample(
        sample_id="py-a",
        group_id="grp-py-a",
        user_text="Inspect Python branch control flow.",
        assistant_text=indented_block,
    )
    sample_b = _make_sample(
        sample_id="py-b",
        group_id="grp-py-b",
        user_text="Inspect Python branch control flow.",
        assistant_text=unindented_transfer,
    )
    sample_a_crlf = _make_sample(
        sample_id="py-a-crlf",
        group_id="grp-py-a-crlf",
        user_text="Inspect Python branch control flow.",
        assistant_text=crlf_trailing_variant,
    )
    sample_lead = _make_sample(
        sample_id="py-lead",
        group_id="grp-py-lead",
        user_text="Inspect leading indent.",
        assistant_text=leading_indent_first_line,
    )
    sample_nolead = _make_sample(
        sample_id="py-nolead",
        group_id="grp-py-nolead",
        user_text="Inspect leading indent.",
        assistant_text=no_indent_first_line,
    )

    assert content_fingerprint(sample_a) != content_fingerprint(sample_b)
    assert content_fingerprint(sample_a) == content_fingerprint(sample_a_crlf)
    assert content_fingerprint(sample_lead) != content_fingerprint(sample_nolead)

    kept_distinct, removed_distinct = deduplicate_samples([sample_a, sample_b])
    assert removed_distinct == 0
    assert [s.sample_id for s in kept_distinct] == ["py-a", "py-b"]

    kept_with_dup, removed_dup = deduplicate_samples([sample_a, sample_b, sample_a_crlf])
    assert removed_dup == 1
    assert [s.sample_id for s in kept_with_dup] == ["py-a", "py-b"]


def test_build_datasets_applies_source_weights_deterministically_preserving_groups(
    tmp_path: Path,
) -> None:
    source_a = DataSourceSpec(
        name="source_a",
        repo_id="local/source-a",
        revision="1111111111111111111111111111111111111111",
        domain="coding",
        weight=1.0,
    )
    source_b = DataSourceSpec(
        name="source_b",
        repo_id="local/source-b",
        revision="2222222222222222222222222222222222222222",
        domain="reasoning_anchor",
        weight=0.5,
    )
    config = DataMixConfig(
        name="weighted_sampling_test",
        sources=[source_a, source_b],
        min_thinking_ratio=0.70,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42,
    )

    samples: list[CanonicalSample] = []
    for i in range(10):
        samples.append(
            _make_sample(
                sample_id=f"a-{i}",
                group_id=f"grp-a-{i}",
                user_text=f"Source A prompt {i}",
                assistant_text=f"Source A response {i}",
                source_repo=source_a.repo_id,
                source_revision=source_a.revision,
                domain="coding",
                enable_thinking=True,
            )
        )
        samples.append(
            _make_sample(
                sample_id=f"b-{i}",
                group_id=f"grp-b-{i}",
                user_text=f"Source B prompt {i}",
                assistant_text=f"Source B response {i}",
                source_repo=source_b.repo_id,
                source_revision=source_b.revision,
                domain="reasoning_anchor",
                enable_thinking=True,
            )
        )

    out_1 = tmp_path / "run_1"
    out_2 = tmp_path / "run_2"
    manifest_1 = build_datasets(
        samples=samples,
        config=config,
        token_counter=lambda s: 24,
        max_seq_length=256,
        output_dir=out_1,
    )
    manifest_2 = build_datasets(
        samples=samples,
        config=config,
        token_counter=lambda s: 24,
        max_seq_length=256,
        output_dir=out_2,
    )

    assert manifest_1.sources["source_a"].total == 10
    assert manifest_1.sources["source_a"].kept == 10
    assert manifest_1.sources["source_a"].weighted_dropped == 0
    assert manifest_1.sources["source_b"].total == 10
    assert manifest_1.sources["source_b"].kept == 5
    assert manifest_1.sources["source_b"].weighted_dropped == 5
    assert manifest_1.weighted_dropped == 5
    assert manifest_1.total_kept == 15
    assert manifest_1.leakage_violations == 0

    # Repeated runs with the same seed produce byte-identical splits.
    assert manifest_1.split_sha256 == manifest_2.split_sha256
    for split_name in ("train", "val", "test"):
        assert (out_1 / f"{split_name}.jsonl").read_bytes() == (
            out_2 / f"{split_name}.jsonl"
        ).read_bytes()

    # Multi-sample groups in down-sampled source keep/drop entire groups together (never partial group).
    grouped_b: list[CanonicalSample] = [
        _make_sample(
            sample_id=f"ga-{i}",
            group_id=f"ga-{i}",
            user_text=f"GA prompt {i}",
            assistant_text=f"GA answer {i}",
            source_repo=source_a.repo_id,
            source_revision=source_a.revision,
            domain="coding",
        )
        for i in range(4)
    ]
    for grp_idx in range(4):
        for member_idx in range(2):
            grouped_b.append(
                _make_sample(
                    sample_id=f"gb-{grp_idx}-{member_idx}",
                    group_id=f"gb-{grp_idx}",
                    user_text=f"GB prompt {grp_idx}-{member_idx}",
                    assistant_text=f"GB answer {grp_idx}-{member_idx}",
                    source_repo=source_b.repo_id,
                    source_revision=source_b.revision,
                    domain="reasoning_anchor",
                )
            )
    out_grp = tmp_path / "run_grp"
    manifest_grp = build_datasets(
        samples=grouped_b,
        config=config,
        token_counter=lambda s: 24,
        max_seq_length=256,
        output_dir=out_grp,
    )
    assert manifest_grp.sources["source_b"].kept == 4
    reloaded_b = [
        CanonicalSample.model_validate_json(line)
        for split_name in ("train", "val", "test")
        for line in (out_grp / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    b_counts_by_gid: dict[str, int] = {}
    for s in reloaded_b:
        if s.source_repo == source_b.repo_id:
            b_counts_by_gid[s.group_id] = b_counts_by_gid.get(s.group_id, 0) + 1
    assert len(b_counts_by_gid) == 2
    assert all(cnt == 2 for cnt in b_counts_by_gid.values())



