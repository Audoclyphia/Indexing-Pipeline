"""Score exported cross-repository candidates and relations against ground truth."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit
import re


def _repo_name(value: Any) -> str:
    text = str(value or "").strip().replace("\\", "/")
    if text.startswith("repo://"):
        parts = text[7:].split("/")
        return parts[1].lower() if len(parts) > 1 else parts[0].lower()
    return text.rstrip("/").split("/")[-1].lower()


def _repo(record: Mapping[str, Any], side: str) -> str:
    explicit = record.get(f"{side}_repo")
    if explicit:
        return _repo_name(explicit)
    uri_key = "src" if side == "source" else "dst"
    return _repo_name(record.get(uri_key))


def _symbol(value: Any) -> str:
    text = str(value or "").strip().replace("#", ".")
    text = re.sub(r"\.(METHOD|ENDPOINT|FUNCTION|CLASS):", ".", text, flags=re.I)
    return text.lower()


def _path(value: Any) -> str:
    text = str(value or "").strip()
    parsed = urlsplit(text)
    path = parsed.path if parsed.scheme or parsed.netloc else text.split("?", 1)[0]
    path = re.sub(r"\{[^/{}]+\}", "{}", path)
    return "/" + path.strip("/")


def _repository_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return (_repo(record, "source"), _repo(record, "target"))


def _endpoint_key(record: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        _repo(record, "source"),
        _symbol(record.get("source_symbol")),
        _repo(record, "target"),
        str(record.get("http_method") or record.get("method") or "").upper(),
        _path(record.get("http_path") or record.get("path") or ""),
    )


def _metrics(expected: set[tuple], observed: set[tuple]) -> dict[str, int | float]:
    true_positives = len(expected & observed)
    false_positives = len(observed - expected)
    false_negatives = len(expected - observed)
    precision = true_positives / len(observed) if observed else 0.0
    recall = true_positives / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _serialized(values: Iterable[tuple]) -> list[list[str]]:
    return [list(value) for value in sorted(values)]


def score_run(
    ground_truth: Mapping[str, Any], run: Mapping[str, Any]
) -> dict[str, Any]:
    """Return exact repository/endpoint metrics plus auditable FP/FN records."""
    endpoint_source_scope = {
        _symbol(value)
        for value in ground_truth.get("scope", {}).get("endpoint_source_symbols", [])
    }

    def in_endpoint_scope(record: Mapping[str, Any]) -> bool:
        return (
            not endpoint_source_scope
            or _symbol(record.get("source_symbol")) in endpoint_source_scope
        )

    expected_endpoints = {
        _endpoint_key(item)
        for item in ground_truth.get("endpoint_links", [])
        if in_endpoint_scope(item)
    }
    expected_repositories = {
        _repository_key(item) for item in ground_truth.get("repository_links", [])
    }
    observed_endpoints = {
        _endpoint_key(item)
        for item in run.get("relations", [])
        if in_endpoint_scope(item)
    }
    observed_repositories = {
        _repository_key(item) for item in run.get("relations", [])
    }
    candidate_endpoints = {
        _endpoint_key(item)
        for item in run.get("candidate_pairs", [])
        if in_endpoint_scope(item)
    }

    return {
        "endpoint_scope": {
            "source_symbols": sorted(endpoint_source_scope),
            "definition": "direct declared client methods only",
        },
        "repository_level": _metrics(expected_repositories, observed_repositories),
        "endpoint_level": _metrics(expected_endpoints, observed_endpoints),
        "candidate_stage": {
            "ground_truth_count": len(expected_endpoints),
            "matched_count": len(expected_endpoints & candidate_endpoints),
            "recall": (
                len(expected_endpoints & candidate_endpoints) / len(expected_endpoints)
                if expected_endpoints
                else 0.0
            ),
        },
        "false_positives": {
            "repository_level": _serialized(observed_repositories - expected_repositories),
            "endpoint_level": _serialized(observed_endpoints - expected_endpoints),
        },
        "false_negatives": {
            "repository_level": _serialized(expected_repositories - observed_repositories),
            "endpoint_level": _serialized(expected_endpoints - observed_endpoints),
        },
    }
