import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List
from dotenv import load_dotenv

load_dotenv()

# Allow running the script directly from the scripts folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph


def _default_output_path(repo_id: str) -> Path:
    safe_repo_id = re.sub(r"[^A-Za-z0-9._-]+", "_", repo_id).strip("_")
    return Path(f"{safe_repo_id or 'repo'}_clusters.json")


def _fetch_clusters(repo_id: str) -> List[Dict[str, Any]]:
    kg = Neo4jKnowledgeGraph(repo_id=repo_id, ensure_schema=False)
    rows = kg.query(
        """
        MATCH (c:KGNode {kind: 'CLUSTER', repo_id: $repo_id})
        OPTIONAL MATCH (m:KGNode {repo_id: $repo_id})-[:BELONGS_TO]->(c)
        WITH c, collect(
          CASE
            WHEN m IS NULL THEN NULL
            ELSE {uri: m.uri}
          END
        ) AS raw_members
        RETURN c.uri AS cluster_uri,
               coalesce(c.summary_purpose, '') AS cluster_summary,
               raw_members
        ORDER BY c.uri
        """,
        {"repo_id": repo_id},
    ) or []

    output: List[Dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        members = []
        for member in row.get("raw_members", []):
            if not member:
                continue
            member_uri = member.get("uri")
            if not member_uri:
                continue
            members.append(member_uri)

        output.append(
            {
                f"cluster {index}": {
                    "summary": row.get("cluster_summary", ""),
                    "members": members,
                }
            }
        )

    return output


def _write_json(data: List[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export repo clusters and member summaries to a JSON file."
    )
    parser.add_argument(
        "repo_id",
        help="Repository identifier stored in KGNode.repo_id (for example: owner/repo).",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON file path. Defaults to <repo_id>_clusters.json in current directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = Path(args.output) if args.output else _default_output_path(args.repo_id)

    try:
        result = _fetch_clusters(args.repo_id)
        _write_json(result, output_path)
    except Exception as exc:
        print(f"Failed to export clusters: {exc}")
        return 1

    print(f"Exported {len(result)} clusters to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
