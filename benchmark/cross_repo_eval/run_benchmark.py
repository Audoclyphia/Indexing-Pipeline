"""Build a machine-readable PetClinic benchmark report from exported runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from benchmark.cross_repo_eval.score_results import score_run


def _validate_configuration(
    expected: Mapping[str, Any], observed: Mapping[str, Any], run_id: str
) -> None:
    mismatches = {
        key: {"expected": value, "observed": observed.get(key)}
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"run {run_id!r} configuration does not match preregistration: "
            f"{json.dumps(mismatches, sort_keys=True)}"
        )


def _aggregate(scored_runs: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not scored_runs:
        return None
    aggregate: dict[str, Any] = {"run_count": len(scored_runs)}
    for level in ("repository_level", "endpoint_level"):
        aggregate[level] = {
            f"{metric}_mean": mean(run[level][metric] for run in scored_runs)
            for metric in ("precision", "recall", "f1")
        }
    aggregate["candidate_stage"] = {
        "recall_mean": mean(run["candidate_stage"]["recall"] for run in scored_runs)
    }
    return aggregate


def build_results(
    ground_truth: Mapping[str, Any], runs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Validate preregistration and score each repetition without pooled averaging."""
    expected_configuration = ground_truth.get("configuration", {})
    scored_runs = []
    for index, run in enumerate(runs, start=1):
        run_id = str(run.get("run_id") or f"run-{index}")
        _validate_configuration(expected_configuration, run.get("configuration", {}), run_id)
        scored = score_run(ground_truth, run)
        scored_runs.append(
            {
                "run_id": run_id,
                "completed_at": run.get("completed_at"),
                "configuration": run.get("configuration", {}),
                **scored,
            }
        )

    return {
        "schema_version": 1,
        "status": "complete" if len(scored_runs) >= 3 else ("partial" if scored_runs else "not_run"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ground_truth_status": ground_truth.get("annotation", {}).get("status"),
        "runs": scored_runs,
        "aggregate": _aggregate(scored_runs),
    }


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--run", dest="runs", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    result = build_results(_load(args.ground_truth), [_load(path) for path in args.runs])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
