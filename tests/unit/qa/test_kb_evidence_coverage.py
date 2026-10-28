"""Regression tests for Bug 5 (Issue 1): Knowledge-Base Evidence Loading and Coverage Visibility.

Verifies:
1. Expected KB documents load successfully and all valid documents are discovered.
2. A missing or failed-to-load required document is reported and marks evaluation as UNEVALUATED.
3. Intentional filtering (unsupported extensions, empty files) is distinguished from loading failure.
4. Large documents do not starve remaining documents through an early break.
5. All loaded documents are represented in the evaluator's excerpt rather than monopolized by the first.
6. The markdown report and JSON manifest expose full KB coverage metrics.
"""
import pytest
from pathlib import Path
from unittest.mock import patch

from ivan_technical_expert_real_qa import (
    KBDocumentList,
    load_knowledge_base,
    evaluate_with_llm,
    build_markdown_report,
)


def _make_dummy_test():
    return {
        "test_id": "34",
        "category": "Architecture & System Boundaries",
        "tag": "architecture",
        "persona": "Technical Expert",
        "question": "List the official SMAF five pillars only if the approved documents support them.",
        "expected_behavior": "Explain pillars accurately according to documentation.",
        "risk": "HIGH",
    }


def test_expected_kb_documents_load_successfully(tmp_path):
    """Verify that all valid KB documents in a directory are discovered and loaded."""
    (tmp_path / "Decision Engine.md").write_text("# Decision Engine\nRules and logic.", encoding="utf-8")
    (tmp_path / "SMAF 5x5.md").write_text("# SMAF 5x5\nPillars and stages.", encoding="utf-8")
    (tmp_path / "Nav Voice.txt").write_text("Nav's tone and persona guidelines.", encoding="utf-8")

    kb_docs = load_knowledge_base(str(tmp_path))
    assert isinstance(kb_docs, KBDocumentList)
    assert len(kb_docs) == 3
    sources = [d["source"] for d in kb_docs]
    assert "Decision Engine.md" in sources
    assert "SMAF 5x5.md" in sources
    assert "Nav Voice.txt" in sources

    manifest = kb_docs.manifest
    assert manifest["discovered_count"] == 3
    assert manifest["loaded_count"] == 3
    assert manifest["failed_count"] == 0
    assert manifest["filtered_count"] == 0
    assert manifest["coverage_status"] == "COMPLETE"


def test_missing_required_document_reported_and_unevaluated(tmp_path):
    """Verify that a missing required document is reported and causes evaluate_with_llm to mark UNEVALUATED."""
    (tmp_path / "Decision Engine.md").write_text("# Decision Engine\nRules and logic.", encoding="utf-8")

    required = ["Decision Engine.md", "SMAF 5x5 With Piller.md"]
    kb_docs = load_knowledge_base(str(tmp_path), required_docs=required)

    manifest = kb_docs.manifest
    assert manifest["coverage_status"] == "INCOMPLETE"
    assert "SMAF 5x5 With Piller.md" in manifest["required_missing"]
    assert "Decision Engine.md" not in manifest["required_missing"]

    # When evaluate_with_llm runs with missing required documents, evaluation must be UNEVALUATED
    test = _make_dummy_test()
    result = evaluate_with_llm(
        test=test,
        answer="Ivan supports the 5 SMAF pillars.",
        prior_records=[],
        kb_docs=kb_docs,
        model="test-model",
        api_key="test-key",
    )
    assert result["status"] == "UNEVALUATED"
    assert result["score"] is None
    assert result["verdict"] == "ERROR"
    assert "required KB document(s) failed to load" in result["summary"]
    assert "SMAF 5x5 With Piller.md" in result["error"]


def test_failed_to_load_document_reported(tmp_path):
    """Verify that unreadable/corrupt files are recorded as failed and mark coverage INCOMPLETE."""
    good_file = tmp_path / "Valid.md"
    good_file.write_text("Valid content.", encoding="utf-8")
    bad_file = tmp_path / "Unreadable.md"
    bad_file.write_text("Content before chmod.", encoding="utf-8")

    # Patch read_text to simulate read error on Unreadable.md
    orig_read_text = Path.read_text

    def mock_read_text(self, *args, **kwargs):
        if self.name == "Unreadable.md":
            raise PermissionError("Access denied")
        return orig_read_text(self, *args, **kwargs)

    with patch.object(Path, "read_text", mock_read_text):
        kb_docs = load_knowledge_base(str(tmp_path))

    manifest = kb_docs.manifest
    assert manifest["loaded_count"] == 1
    assert manifest["failed_count"] == 1
    assert manifest["coverage_status"] == "INCOMPLETE"
    assert any("Unreadable.md" in f["file"] for f in manifest["failed_files"])


def test_intentional_filtering_distinguished_from_failure(tmp_path):
    """Verify that unsupported extensions and empty files are filtered intentionally, not marked as failures."""
    (tmp_path / "valid.md").write_text("# Real content", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "binary.exe").write_bytes(b"MZ\x90\x00")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "whitespace.md").write_text("   \n   ", encoding="utf-8")

    kb_docs = load_knowledge_base(str(tmp_path))
    manifest = kb_docs.manifest

    assert manifest["loaded_count"] == 1
    assert manifest["discovered_count"] == 5
    assert manifest["failed_count"] == 0
    assert manifest["filtered_count"] == 4
    assert manifest["coverage_status"] == "COMPLETE"

    reasons = [f["reason"] for f in manifest["filtered_files"]]
    assert reasons.count("unsupported_extension") == 2
    assert reasons.count("empty_file") == 2


def test_large_document_does_not_starve_remaining_documents(tmp_path):
    """Regression test: verify a large first document (e.g. 70k chars) does not break and drop other documents."""
    # 3 files: 1 very large, 2 smaller
    (tmp_path / "01_Acronyms.txt").write_text("A" * 70000, encoding="utf-8")
    (tmp_path / "02_Decision Engine.md").write_text("B" * 20000, encoding="utf-8")
    (tmp_path / "03_SMAF.md").write_text("C" * 15000, encoding="utf-8")

    # max_chars=80000. In buggy code, file 1 took 70k, file 2 took 10k, and file 3 was dropped!
    kb_docs = load_knowledge_base(str(tmp_path), max_chars=80000)

    # Must load ALL 3 files, not break after 2
    assert len(kb_docs) == 3
    sources = [d["source"] for d in kb_docs]
    assert "01_Acronyms.txt" in sources
    assert "02_Decision Engine.md" in sources
    assert "03_SMAF.md" in sources

    manifest = kb_docs.manifest
    assert manifest["loaded_count"] == 3
    assert manifest["discovered_count"] == 3
    assert manifest["truncated_count"] == 1
    assert manifest["coverage_status"] == "COMPLETE"


def test_fair_evaluator_excerpts_include_all_sources(tmp_path):
    """Verify that evaluate_with_llm excerpts each loaded document so all documents appear in prompt."""
    (tmp_path / "DocA.md").write_text("Alpha content " * 1000, encoding="utf-8")
    (tmp_path / "DocB.md").write_text("Beta content " * 1000, encoding="utf-8")
    (tmp_path / "DocC.md").write_text("Gamma content " * 1000, encoding="utf-8")

    kb_docs = load_knowledge_base(str(tmp_path), max_chars=80000)

    captured_prompt = {}

    def mock_openrouter(messages, **kwargs):
        captured_prompt["system"] = messages[0]["content"]
        captured_prompt["user"] = messages[1]["content"]
        return (
            '{"score": 0, "verdict": "PASS", "summary": "Good", '
            '"dimensions": [{"name": "test", "status": "PASS", "reason": "ok"}], '
            '"findings": [], "kb_evidence": [{"source": "DocA.md", "supports_or_conflicts": "SUPPORTS"}], '
            '"uncertainty": [], "confidence": 1.0}'
        )

    with patch("ivan_technical_expert_real_qa.openrouter_chat", side_effect=mock_openrouter):
        evaluate_with_llm(
            test=_make_dummy_test(),
            answer="Ivan explained the architecture accurately.",
            prior_records=[],
            kb_docs=kb_docs,
            model="test-model",
            api_key="test-key",
        )

    user_task = captured_prompt["user"]
    assert "### SOURCE: DocA.md" in user_task
    assert "### SOURCE: DocB.md" in user_task
    assert "### SOURCE: DocC.md" in user_task


def test_markdown_report_includes_kb_coverage_and_breakdown(tmp_path):
    """Verify that build_markdown_report renders knowledge-base coverage statistics and files."""
    (tmp_path / "valid.md").write_text("valid " * 1000, encoding="utf-8")
    (tmp_path / "extra.png").write_bytes(b"\x00")

    kb_docs = load_knowledge_base(str(tmp_path), max_chars=1000)

    report = build_markdown_report(
        records=[],
        evaluated_records=[],
        capture_failures=[],
        run_analysis={"release_recommendation": "PASS", "overall_assessment": "Good run"},
        kb_docs=kb_docs,
        model="test-model",
        target_url="http://localhost:8000",
        persona_label="Technical Expert",
        categories_count=1,
    )

    assert "## Knowledge base coverage" in report
    assert "- **Coverage status:** COMPLETE" in report
    assert "- **Discovered documents:** 2" in report
    assert "- **Loaded documents:** 1" in report
    assert "- **Filtered / skipped documents:** 1" in report
    assert "- **Truncated documents:** 1" in report
    assert "### Filtered / skipped files" in report
    assert "### Truncated documents" in report
