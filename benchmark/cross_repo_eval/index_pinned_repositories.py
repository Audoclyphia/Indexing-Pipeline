"""Index exact clean checkouts into the isolated PetClinic benchmark project."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from src.core.config import Settings
from src.schemas.entities.repository import Repository
from src.schemas.entities.task import DocumentationTask, FileContent, TaskMetadata
from src.schemas.enums.task_type import TaskType


def build_task(
    checkout: Path,
    repo: Mapping[str, Any],
    project_id: str,
    tracked_paths: Sequence[str],
) -> DocumentationTask:
    """Create one initialization task strictly from an explicit tracked-file list."""
    owner, name = str(repo["id"]).split("/", 1)
    file_contents = {
        path: FileContent(
            path=path,
            content=(checkout / Path(path)).read_text(encoding="utf-8", errors="replace"),
        )
        for path in tracked_paths
        if (checkout / Path(path)).is_file()
    }
    repository = Repository(
        name=name,
        owner=owner,
        full_name=str(repo["id"]),
        clone_url=str(repo["url"]),
        html_url=str(repo["url"]),
        default_branch="detached",
        language="Java",
    )
    return DocumentationTask(
        metadata=TaskMetadata(
            task_type=TaskType.INITIALIZE,
            source_service="camera-ready-cross-repo-benchmark",
            labels={"source_sha": str(repo["sha"])},
        ),
        repository=repository,
        installation_id="evaluation-only",
        project_id=project_id,
        file_contents=file_contents,
        commit_message=[f"Pinned evaluation snapshot {repo['sha']}"],
    )


def _git(checkout: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(checkout), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip()


def _tracked_paths(checkout: Path) -> list[str]:
    output = subprocess.run(
        ["git", "-C", str(checkout), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    return [item.decode("utf-8") for item in output.split(b"\0") if item]


def select_repositories(
    repositories: Sequence[Mapping[str, Any]],
    only: Sequence[str] | None = None,
) -> list[Mapping[str, Any]]:
    """Return providers-first repositories, optionally restricted for a resume."""
    known = {str(item["id"]) for item in repositories}
    requested = set(only or known)
    unknown = requested - known
    if unknown:
        raise ValueError(f"unknown repository selection: {sorted(unknown)}")
    return [
        item
        for item in sorted(
            repositories,
            key=lambda repository: repository.get("role") == "caller",
        )
        if str(item["id"]) in requested
    ]


def index_repositories(
    ground_truth: Mapping[str, Any],
    checkouts: Mapping[str, Path],
    reset_project: bool,
    only: Sequence[str] | None = None,
) -> None:
    from src.pipeline.orchestrator import Orchestrator
    from src.services.llm.openrouter import OpenRouter

    configuration = ground_truth["configuration"]
    project_id = str(ground_truth["project_id"])
    os.environ["OPENROUTER_MODEL"] = str(configuration["llm_model"])
    os.environ["EMBEDDING_MODEL_NAME"] = str(configuration["embedding_model"])

    if reset_project:
        Settings().get_knowledge_graph().delete_project(project_id)

    repos = {item["id"]: item for item in ground_truth["repositories"]}
    missing = set(repos) - set(checkouts)
    extra = set(checkouts) - set(repos)
    if missing or extra:
        raise ValueError(
            f"checkout mapping mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )

    ordered = select_repositories(list(repos.values()), only=only)
    for repo in ordered:
        checkout = checkouts[repo["id"]].resolve()
        observed_sha = _git(checkout, "rev-parse", "HEAD")
        if observed_sha != repo["sha"]:
            raise ValueError(
                f"checkout {repo['id']} is at {observed_sha}, expected {repo['sha']}"
            )
        if _git(checkout, "status", "--porcelain"):
            raise ValueError(f"checkout {repo['id']} is not clean")

        task = build_task(checkout, repo, project_id, _tracked_paths(checkout))
        orchestrator = Orchestrator(task)
        orchestrator.settings._llm_model = OpenRouter(
            model=str(configuration["llm_model"]),
            temperature=float(configuration["temperature"]),
        )
        orchestrator.run()


def _checkout_mapping(values: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        repo_id, separator, path = value.partition("=")
        if not separator or not repo_id or not path:
            raise ValueError("--checkout must be REPOSITORY_ID=PATH")
        result[repo_id] = Path(path)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--checkout", action="append", default=[], required=True)
    parser.add_argument("--reset-project", action="store_true")
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        help="Resume only the named repository ID; may be repeated.",
    )
    args = parser.parse_args(argv)

    ground_truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    index_repositories(
        ground_truth,
        _checkout_mapping(args.checkout),
        reset_project=args.reset_project,
        only=args.only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
