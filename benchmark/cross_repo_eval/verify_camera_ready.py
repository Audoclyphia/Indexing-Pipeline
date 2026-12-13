"""Verify the frozen camera-ready evidence and paper source invariants."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _abstract_word_count(source: str) -> int:
    match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, flags=re.DOTALL
    )
    if match is None:
        raise AssertionError("abstract environment not found")
    abstract = re.sub(
        r"\\(?:textbf|texttt|emph)\{([^{}]*)\}", r"\1", match.group(1)
    )
    abstract = re.sub(r"\\[A-Za-z]+|[{}$~]", " ", abstract)
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", abstract))


def verify() -> dict:
    paper_path = WORKSPACE / "conference_101719 (4).tex"
    pdf_path = WORKSPACE / "output" / "pdf" / "conference_101719 (4).pdf"
    source = paper_path.read_text(encoding="utf-8")
    manifest = _load_json(HERE / "reproducibility_manifest.json")
    ground_truth = _load_json(HERE / "petclinic_ground_truth.json")
    results = _load_json(HERE / "results.json")

    abstract_words = _abstract_word_count(source)
    assert 130 <= abstract_words <= 150, abstract_words

    forbidden_phrases = (
        "73.8",
        "Copilot",
        "Antigravity",
        "Kiro",
        "language/framework agnostic",
        "13-repository corpus",
        "2,730",
        "five-point CodeWiki",
    )
    forbidden_hits = [
        phrase for phrase in forbidden_phrases if phrase.lower() in source.lower()
    ]
    assert not forbidden_hits, forbidden_hits
    assert source.count(r"\begin{figure*}") == 2
    assert r"\includegraphics[width=0.98\textwidth]{ArchDiagram.png}" in source
    assert r"\usepackage{hyperref}" not in source

    assert len(ground_truth["repository_links"]) == 3
    assert len(ground_truth["endpoint_links"]) == 6
    assert ground_truth["annotation"]["status"] == "pending_two_author_consensus"
    for link in ground_truth["endpoint_links"]:
        for side in ("source_evidence", "target_evidence"):
            evidence = link[side]
            assert evidence["path"]
            assert len(evidence["lines"]) >= 2

    assert results["status"] == "complete"
    assert len(results["runs"]) == 3
    aggregate = results["aggregate"]
    assert aggregate["repository_level"] == {
        "precision_mean": 1.0,
        "recall_mean": 1.0,
        "f1_mean": 1.0,
    }
    assert aggregate["endpoint_level"]["f1_mean"] == 0.7692307692307692

    final_artifacts = manifest["final_artifacts"]
    benchmark = manifest["cross_repository_benchmark"]
    assert _sha256(paper_path) == final_artifacts["source_sha256"]
    assert _sha256(pdf_path) == final_artifacts["pdf_sha256"]
    assert _sha256(HERE / "results.json") == benchmark["results_sha256"]
    assert (
        _sha256(HERE / "petclinic_ground_truth.json")
        == benchmark["ground_truth_sha256"]
    )
    assert (
        _sha256(HERE / "manual_error_audit.json")
        == benchmark["manual_error_audit_sha256"]
    )
    for run_id, expected_hash in benchmark["raw_run_sha256"].items():
        assert _sha256(HERE / "runs" / f"{run_id}.json") == expected_hash

    return {
        "abstract_words": abstract_words,
        "forbidden_hits": forbidden_hits,
        "figure_star_count": 2,
        "ground_truth": {
            "repository_links": 3,
            "endpoint_links": 6,
            "annotation_status": ground_truth["annotation"]["status"],
        },
        "completed_runs": len(results["runs"]),
        "repository_f1": aggregate["repository_level"]["f1_mean"],
        "endpoint_f1": aggregate["endpoint_level"]["f1_mean"],
        "manifest_hashes_verified": True,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
