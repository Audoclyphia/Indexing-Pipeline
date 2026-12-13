"""Execute one preregistered linker repetition and export its complete trace."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from benchmark.cross_repo_eval.score_results import _repo_name
from src.components.cross_repo_linker.cross_repo_linker import CrossRepoLinker
from src.core.config import Settings
from src.schemas.relation import Relation
from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding
from src.services.llm.openrouter import OpenRouter


def _http_identity(*signals: str) -> tuple[str, str]:
    for signal in signals:
        match = re.search(
            r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b\s+(\S+)",
            str(signal),
            flags=re.I,
        )
        if not match:
            continue
        method, raw_path = match.groups()
        parsed = urlsplit(raw_path.rstrip(".,;"))
        path = parsed.path if parsed.scheme or parsed.netloc else raw_path.split("?", 1)[0]
        return method.upper(), "/" + path.strip("/")
    return "", ""


def _source_symbol(node: Any) -> str:
    class_name = Path(str(node.file_path)).stem
    name = str(node.name or node.uri.rsplit(":", 1)[-1])
    return name if name.startswith(f"{class_name}.") else f"{class_name}.{name}"


def serialize_candidate(pair: Mapping[str, Any]) -> dict[str, Any]:
    """Convert an internal embedding candidate to the stable evaluation schema."""
    source = pair["src_node"]
    target = pair["dst_node"]
    outbound = str(pair.get("matched_outbound_signal") or "")
    inbound = str(pair.get("matched_inbound_contract") or "")
    method, path = _http_identity(outbound, inbound)
    return {
        "src": source.uri,
        "dst": target.uri,
        "source_repo": source.repo_id,
        "source_symbol": _source_symbol(source),
        "source_path": source.file_path,
        "target_repo": target.repo_id,
        "target_symbol": str(target.name),
        "target_path": target.file_path,
        "http_method": method,
        "http_path": path,
        "matched_outbound_signal": outbound,
        "matched_inbound_contract": inbound,
        "embedding_similarity": float(pair["embedding_similarity"]),
    }


def serialize_relation(
    relation: Relation, candidates: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Attach the matched candidate identity to a final linker relation."""
    candidate = next(
        (
            item
            for item in candidates
            if item.get("src") == relation.src and item.get("dst") == relation.dst
        ),
        {},
    )
    props = dict(relation.props or {})
    return {
        **candidate,
        "src": relation.src,
        "dst": relation.dst,
        "source_repo": candidate.get("source_repo") or _repo_name(relation.src),
        "target_repo": candidate.get("target_repo") or _repo_name(relation.dst),
        "type": relation.type,
        "confidence": props.get("confidence"),
        "evidence_type": props.get("evidence_type"),
        "reasoning": props.get("reasoning"),
    }


class CapturingCrossRepoLinker(CrossRepoLinker):
    """CrossRepoLinker variant that records the actual embedding-stage pairs."""

    def __init__(self, config: Settings, repo_ids: list[str]):
        super().__init__(config, repo_ids)
        self.exported_candidates: list[dict[str, Any]] = []

    def _build_embedding_candidates(self, src_nodes, dst_nodes):
        candidates = super()._build_embedding_candidates(src_nodes, dst_nodes)
        self.exported_candidates.extend(serialize_candidate(pair) for pair in candidates)
        return candidates


def execute_run(ground_truth: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """Run the existing linker against a previously indexed isolated project."""
    configuration = dict(ground_truth["configuration"])
    os.environ["CROSS_REPO_EMBEDDING_SIMILARITY_THRESHOLD"] = str(
        configuration["embedding_threshold"]
    )
    os.environ["CROSS_REPO_MIN_CONFIDENCE"] = str(
        configuration["confidence_threshold"]
    )
    os.environ["CROSS_REPO_MAX_CANDIDATE_PAIRS_PER_REPO_PAIR"] = str(
        configuration["pair_cap"]
    )

    repo_ids = [item["id"] for item in ground_truth["repositories"]]
    settings = Settings()
    knowledge_graph = settings.get_knowledge_graph()
    indexed_repo_ids = set(knowledge_graph.get_all_repo_ids(ground_truth["project_id"]))
    expected_repo_ids = set(repo_ids)
    if indexed_repo_ids != expected_repo_ids:
        raise RuntimeError(
            "isolated project repository set mismatch: "
            f"expected={sorted(expected_repo_ids)}, observed={sorted(indexed_repo_ids)}"
        )

    settings._llm_model = OpenRouter(
        model=configuration["llm_model"],
        temperature=float(configuration["temperature"]),
    )
    settings._embed_model = SentenceTransformerEmbedding(
        model_name=configuration["embedding_model"]
    )
    linker = CapturingCrossRepoLinker(settings, repo_ids)
    relations = linker.repo_linking()
    candidates = linker.exported_candidates
    return {
        "schema_version": 1,
        "benchmark_id": ground_truth["benchmark_id"],
        "project_id": ground_truth["project_id"],
        "run_id": run_id,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration,
        "candidate_pairs": candidates,
        "relations": [serialize_relation(relation, candidates) for relation in relations],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    ground_truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    result = execute_run(ground_truth, args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
