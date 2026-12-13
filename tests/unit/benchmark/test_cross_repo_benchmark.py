"""Behavioral tests for the PetClinic cross-repository benchmark scorer."""

import json
import pytest

from benchmark.cross_repo_eval.score_results import score_run
from benchmark.cross_repo_eval.run_benchmark import build_results
from benchmark.cross_repo_eval.export_linker_run import (
    serialize_candidate,
    serialize_relation,
)
from benchmark.cross_repo_eval.index_pinned_repositories import build_task, select_repositories
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


def test_score_run_reports_exact_repository_and_endpoint_confusion_counts():
    """Changing repository direction or endpoint identity must change the metrics."""
    ground_truth = {
        "repository_links": [
            {"source_repo": "gateway", "target_repo": "customers"},
            {"source_repo": "gateway", "target_repo": "vets"},
        ],
        "endpoint_links": [
            {
                "source_repo": "gateway",
                "source_symbol": "CustomersClient.getOwner",
                "target_repo": "customers",
                "http_method": "GET",
                "http_path": "/owners/{ownerId}",
            },
            {
                "source_repo": "gateway",
                "source_symbol": "VetsClient.getVet",
                "target_repo": "vets",
                "http_method": "GET",
                "http_path": "/vets/{vetId}",
            },
        ],
    }
    run = {
        "candidate_pairs": [
            ground_truth["endpoint_links"][0],
            ground_truth["endpoint_links"][1],
        ],
        "relations": [
            ground_truth["endpoint_links"][0],
            {
                "source_repo": "gateway",
                "source_symbol": "VisitsClient.getVisits",
                "target_repo": "visits",
                "http_method": "GET",
                "http_path": "/pets/visits",
            },
        ],
    }

    result = score_run(ground_truth, run)

    assert result["repository_level"] == {
        "true_positives": 1,
        "false_positives": 1,
        "false_negatives": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    assert result["endpoint_level"]["true_positives"] == 1
    assert result["endpoint_level"]["false_positives"] == 1
    assert result["endpoint_level"]["false_negatives"] == 1
    assert result["candidate_stage"]["recall"] == 1.0
    assert len(result["false_positives"]["endpoint_level"]) == 1
    assert len(result["false_negatives"]["endpoint_level"]) == 1


def test_score_run_normalizes_repository_uris_symbols_and_http_paths():
    """Equivalent exporter representations must score as the same endpoint link."""
    ground_truth = {
        "repository_links": [
            {"source_repo": "petclinic-api-gateway", "target_repo": "petclinic-vets-service"}
        ],
        "endpoint_links": [
            {
                "source_repo": "petclinic-api-gateway",
                "source_symbol": "VetsServiceClient.getVet",
                "target_repo": "petclinic-vets-service",
                "http_method": "GET",
                "http_path": "/vets/{vetId}",
            }
        ],
    }
    run = {
        "candidate_pairs": [],
        "relations": [
            {
                "src": "repo://audoclyphia-evals/petclinic-api-gateway/src/VetsServiceClient.java#METHOD:getVet",
                "dst": "repo://audoclyphia-evals/petclinic-vets-service/src/VetResource.java#ENDPOINT:getVet",
                "source_symbol": "VetsServiceClient#getVet",
                "http_method": "get",
                "http_path": "http://vets-service/vets/{id}?trace=true",
            }
        ],
    }

    result = score_run(ground_truth, run)

    assert result["repository_level"]["f1"] == 1.0
    assert result["endpoint_level"]["f1"] == 1.0
    assert result["candidate_stage"]["recall"] == 0.0


def test_endpoint_metrics_ignore_predictions_outside_declared_client_method_scope():
    """Browser-controller edges are outside the six direct client-method benchmark."""
    ground_truth = {
        "scope": {
            "endpoint_source_symbols": ["CustomersServiceClient.getOwner"]
        },
        "repository_links": [
            {"source_repo": "gateway", "target_repo": "customers"}
        ],
        "endpoint_links": [
            {
                "source_repo": "gateway",
                "source_symbol": "CustomersServiceClient.getOwner",
                "target_repo": "customers",
                "http_method": "GET",
                "http_path": "/owners/{ownerId}",
            }
        ],
    }
    run = {
        "candidate_pairs": list(ground_truth["endpoint_links"]),
        "relations": [
            ground_truth["endpoint_links"][0],
            {
                "source_repo": "gateway",
                "source_symbol": "owner-list.controller.callback",
                "target_repo": "customers",
                "http_method": "GET",
                "http_path": "/api/customer/owners",
            },
        ],
    }

    result = score_run(ground_truth, run)

    assert result["endpoint_level"]["precision"] == 1.0
    assert result["endpoint_level"]["false_positives"] == 0


def test_results_fixture_is_machine_readable_and_explicitly_not_run():
    """An absent empirical run must never be mistaken for zero-valued evaluation."""
    fixture_path = (
        __import__("pathlib").Path(__file__).parents[3]
        / "benchmark"
        / "cross_repo_eval"
        / "results.json"
    )
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))

    assert payload["status"] in {"not_run", "complete", "partial"}
    if payload["status"] == "not_run":
        assert payload["runs"] == []
        assert payload["aggregate"] is None


def test_build_results_aggregates_repetitions_without_pooling_counts():
    """A bad repetition must remain visible instead of being hidden by pooled totals."""
    ground_truth = {
        "configuration": {
            "llm_model": "google/gemini-2.5-flash-lite",
            "embedding_model": "sentence-transformers/all-mpnet-base-v2",
            "temperature": 0,
            "embedding_threshold": 0.70,
            "confidence_threshold": 0.25,
            "pair_cap": 0,
        },
        "repository_links": [
            {"source_repo": "gateway", "target_repo": "customers"}
        ],
        "endpoint_links": [
            {
                "source_repo": "gateway",
                "source_symbol": "CustomersClient.getOwner",
                "target_repo": "customers",
                "http_method": "GET",
                "http_path": "/owners/{ownerId}",
            }
        ],
    }
    correct = {
        "run_id": "run-1",
        "configuration": dict(ground_truth["configuration"]),
        "candidate_pairs": list(ground_truth["endpoint_links"]),
        "relations": list(ground_truth["endpoint_links"]),
    }
    missed = {
        "run_id": "run-2",
        "configuration": dict(ground_truth["configuration"]),
        "candidate_pairs": [],
        "relations": [],
    }

    result = build_results(ground_truth, [correct, missed])

    assert result["status"] == "partial"
    assert result["aggregate"]["endpoint_level"]["precision_mean"] == 0.5
    assert result["aggregate"]["endpoint_level"]["recall_mean"] == 0.5
    assert result["aggregate"]["endpoint_level"]["f1_mean"] == 0.5
    assert result["aggregate"]["candidate_stage"]["recall_mean"] == 0.5
    assert len(result["runs"]) == 2


def test_build_results_rejects_post_hoc_configuration_changes():
    """Changing a preregistered threshold must stop scoring."""
    ground_truth = {
        "configuration": {"embedding_threshold": 0.70},
        "repository_links": [],
        "endpoint_links": [],
    }
    changed = {
        "run_id": "tuned",
        "configuration": {"embedding_threshold": 0.65},
        "candidate_pairs": [],
        "relations": [],
    }

    with pytest.raises(ValueError, match="configuration does not match"):
        build_results(ground_truth, [changed])


def test_exporter_preserves_candidate_stage_http_identity():
    """Dropping the matched signals would make endpoint candidate recall unscorable."""
    source = Node(
        uri="repo://audoclyphia-evals/petclinic-api-gateway/src/CustomersServiceClient.java#FUNCTION:getOwner",
        repo_id="audoclyphia-evals/petclinic-api-gateway",
        project_id="camera-ready",
        name="getOwner",
        kind=NodeKind.FUNCTION,
        file_path="src/CustomersServiceClient.java",
        summary=SemanticSummary(
            purpose="client",
            outbound_calls=["HTTP GET http://customers-service/owners/{ownerId}"],
        ),
    )
    target = Node(
        uri="repo://audoclyphia-evals/petclinic-customers-service/src/OwnerResource.java#ENDPOINT:findOwner",
        repo_id="audoclyphia-evals/petclinic-customers-service",
        project_id="camera-ready",
        name="findOwner",
        kind=NodeKind.ENDPOINT,
        file_path="src/OwnerResource.java",
        summary=SemanticSummary(
            purpose="provider",
            inbound_contracts=["HTTP endpoint GET /owners/{ownerId}"],
        ),
    )
    pair = {
        "src_node": source,
        "dst_node": target,
        "embedding_similarity": 0.91,
        "matched_outbound_signal": source.summary.outbound_calls[0],
        "matched_inbound_contract": target.summary.inbound_contracts[0],
    }

    exported = serialize_candidate(pair)

    assert exported["source_symbol"] == "CustomersServiceClient.getOwner"
    assert exported["http_method"] == "GET"
    assert exported["http_path"] == "/owners/{ownerId}"
    assert exported["embedding_similarity"] == 0.91


def test_exporter_enriches_final_relation_from_its_candidate_pair():
    """A final graph edge must retain the endpoint identity used for scoring."""
    candidate = {
        "src": "repo://owner/gateway/src/VetsServiceClient.java#FUNCTION:getAllVets",
        "dst": "repo://owner/vets/src/VetResource.java#ENDPOINT:showResourcesVetList",
        "source_repo": "owner/gateway",
        "source_symbol": "VetsServiceClient.getAllVets",
        "target_repo": "owner/vets",
        "http_method": "GET",
        "http_path": "/vets",
    }
    relation = Relation(
        src=candidate["src"],
        dst=candidate["dst"],
        type="EXTERNAL_REPO_CALL",
        props={"confidence": 0.88, "evidence_type": "explicit_http_call"},
    )

    exported = serialize_relation(relation, [candidate])

    assert exported["source_symbol"] == "VetsServiceClient.getAllVets"
    assert exported["http_path"] == "/vets"
    assert exported["confidence"] == 0.88
    assert exported["type"] == "EXTERNAL_REPO_CALL"


def test_index_task_uses_only_tracked_files_and_the_isolated_project(tmp_path):
    """Untracked files or the wrong project ID would contaminate the benchmark."""
    (tmp_path / "Tracked.java").write_text("class Tracked {}", encoding="utf-8")
    (tmp_path / "untracked.txt").write_text("do not ingest", encoding="utf-8")
    repo = {
        "id": "audoclyphia-evals/petclinic-vets-service",
        "url": "https://github.com/audoclyphia-evals/petclinic-vets-service",
        "sha": "4d92a93a4f42829051cf48b1dfec45d34eefaa66",
    }

    task = build_task(
        checkout=tmp_path,
        repo=repo,
        project_id="audoclyphia-camera-ready-petclinic-20260909",
        tracked_paths=["Tracked.java"],
    )

    assert task.project_id == "audoclyphia-camera-ready-petclinic-20260909"
    assert task.repository.full_name == repo["id"]
    assert task.metadata.task_type.value == "initialize"
    assert list(task.file_contents) == ["Tracked.java"]
    assert task.file_contents["Tracked.java"].content == "class Tracked {}"


def test_select_repositories_can_resume_only_the_gateway():
    """A failed final stage can resume without re-indexing completed providers."""
    repositories = [
        {"id": "audoclyphia-evals/petclinic-customers-service", "role": "provider"},
        {"id": "audoclyphia-evals/petclinic-api-gateway", "role": "caller"},
    ]

    selected = select_repositories(
        repositories,
        only=["audoclyphia-evals/petclinic-api-gateway"],
    )

    assert [repo["id"] for repo in selected] == [
        "audoclyphia-evals/petclinic-api-gateway"
    ]


def test_select_repositories_rejects_unknown_resume_target():
    repositories = [{"id": "audoclyphia-evals/petclinic-api-gateway"}]

    with pytest.raises(ValueError, match="unknown repository"):
        select_repositories(repositories, only=["audoclyphia-evals/missing"])
