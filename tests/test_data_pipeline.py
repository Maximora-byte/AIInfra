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
        user_text="Fix   null  pointer\ndereference in parser",
        assistant_text="Add a null check   before dereferencing ptr.",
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

