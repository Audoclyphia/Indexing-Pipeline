import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from src.components.semantic_engine.generator import SemanticEngine
from src.core.config import Settings
from src.schemas.node import Node, SemanticSummary
from src.schemas.relation import Relation

logger = logging.getLogger(__name__)


DEFAULT_VALIDATION_RUBRIC = """
1. Purpose accuracy: The purpose must describe what the code does, not what it should do. Rely on code structure, signatures, and logic rather than comments.
2. Stubbed Nodes: For FILE and CLASS nodes, method bodies may be stubbed (empty or `pass`). Do not penalize or fail them for lack of implementation body. Instead, judge their purpose and functionality by examining their related child nodes (functions/methods provided in the evidence), along with their signatures and structure.
3. Feature alignment: The feature_domain should represent a user-facing or platform capability.
4. Complexity realism: complexity_score should roughly match branch and control flow density.
5. Interface correctness: outbound_calls and inbound_contracts should reflect observable integration signals.
6. Cross-repo judgment: is_cross_repo_candidate should be T only with realistic provider/consumer evidence.
""".strip()


STOPWORDS = {
	"the", "and", "for", "with", "this", "that", "from", "into", "when", "where", "which",
	"are", "was", "were", "has", "have", "had", "use", "uses", "using", "does", "doing",
	"code", "file", "class", "function", "method", "module", "node", "data", "value",
}


class SemanticValidator(SemanticEngine):
	def __init__(self, config: Settings = None):
		self.config = config if config else Settings()
		self.enabled = bool(self.config.semantic_validation_enabled)
		self.faithfulness_threshold = self._clamp_score(self.config.semantic_validation_faithfulness_threshold)
		self.truthfulness_threshold = self._clamp_score(self.config.semantic_validation_truthfulness_threshold)
		self.rubric_threshold = self._clamp_score(self.config.semantic_validation_rubric_threshold)
		self.max_retries = max(1, int(self.config.semantic_validation_max_retries))
		self.max_nodes_per_call = max(1, int(self.config.semantic_validation_max_nodes_per_call))
		self.fail_open = bool(self.config.semantic_validation_fail_open)
		self.max_code_chars = max(300, int(self.config.semantic_validation_max_code_chars))
		self.max_workers = max(1, int(self.config.semantic_validation_max_workers))
		self.rubric = self._load_rubric(self.config.semantic_validation_rubric_path)
		self.reports_path = os.path.join(os.path.dirname(__file__), "reports.jsonl")
		self.llm = self.config.get_llm() if self.enabled else None

	def validate_batch(
		self,
		nodes: List[Node],
		summaries: Dict[str, SemanticSummary],
		relations: List[Relation],
		existing_semantics: Optional[Dict[str, SemanticSummary]] = None,
	) -> Dict[str, SemanticSummary]:
		if not self.enabled or not summaries:
			return summaries

		try:
			existing_semantics = existing_semantics or {}
			working: Dict[str, SemanticSummary] = {
				uri: summary.model_copy(deep=True) if isinstance(summary, SemanticSummary) else summary
				for uri, summary in summaries.items()
			}

			final_report: Dict[str, Dict[str, Any]] = {}
			attempts_used = 0
			nodes_to_validate = nodes

			for attempt in range(1, self.max_retries + 1):
				attempts_used = attempt
				precheck = self._run_prechecks(nodes_to_validate, working)
				judged, judge_ok = self._judge_batch(nodes_to_validate, working, relations, existing_semantics, precheck)

				# Update final_report with only the newly judged ones
				current_report = self._merge_reports(
					{uri: working[uri] for uri in precheck.keys()},
					precheck,
					judged
				)
				final_report.update(current_report)

				failed_uris = [uri for uri, report in final_report.items() if not report.get("passed", False)]
				if not failed_uris:
					break

				if attempt >= self.max_retries:
					break

				repaired = self._repair_failed_nodes(
					failed_uris=failed_uris,
					nodes=nodes,
					summaries=working,
					relations=relations,
					existing_semantics=existing_semantics,
					reports=final_report,
				)
				if not repaired:
					break

				for uri, repaired_summary in repaired.items():
					working[uri] = repaired_summary

				# Only re-evaluate repaired nodes on the next attempt
				nodes_to_validate = [n for n in nodes if n.uri in repaired]

			self._attach_validation_metadata(nodes, final_report, attempts_used)

			passed_count = sum(1 for report in final_report.values() if report.get("passed", False))
			logger.info(
				"Semantic validation completed: %s/%s nodes passed (attempts_used=%s)",
				passed_count,
				len(final_report),
				attempts_used,
			)

			self._persist_final_report(
				final_report=final_report,
				nodes=nodes,
				attempts_used=attempts_used,
				status="completed",
			)

			if self.fail_open:
				return working

			return {
				uri: summary
				for uri, summary in working.items()
				if final_report.get(uri, {}).get("passed", False)
			}
		except Exception as exc:
			logger.warning("Semantic validation failed with unexpected error: %s", exc)
			self._persist_final_report(
				final_report={},
				nodes=nodes,
				attempts_used=0,
				status="error",
				note=str(exc),
			)
			return summaries if self.fail_open else {}

	def _persist_final_report(
		self,
		final_report: Dict[str, Dict[str, Any]],
		nodes: List[Node],
		attempts_used: int,
		status: str,
		note: Optional[str] = None,
	) -> None:
		passed_count = sum(1 for report in final_report.values() if report.get("passed", False))
		entry: Dict[str, Any] = {
			"report_id": str(uuid4()),
			"created_at_utc": datetime.now(timezone.utc).isoformat(),
			"status": status,
			"attempts_used": attempts_used,
			"nodes_count": len(nodes),
			"passed_count": passed_count,
			"failed_count": max(0, len(final_report) - passed_count),
			"report": final_report,
		}
		if note:
			entry["note"] = note

		try:
			with open(self.reports_path, "a", encoding="utf-8") as handle:
				handle.write(json.dumps(entry, ensure_ascii=True) + "\n")
		except OSError as exc:
			logger.warning("Failed to persist semantic validation report to %s: %s", self.reports_path, exc)

	def _run_prechecks(
		self,
		nodes: List[Node],
		summaries: Dict[str, SemanticSummary],
	) -> Dict[str, Dict[str, Any]]:
		precheck: Dict[str, Dict[str, Any]] = {}
		for node in nodes:
			summary = summaries.get(node.uri)
			if not summary:
				continue

			issues: List[str] = []
			hard_fail = False

			purpose = (summary.purpose or "").strip()
			if not purpose:
				hard_fail = True
				issues.append("purpose is empty")
			elif len(purpose) < 16:
				issues.append("purpose is too short")

			complexity = summary.complexity_score
			if complexity is None:
				issues.append("complexity_score is missing")
			elif complexity < 1 or complexity > 10:
				issues.append("complexity_score is out of expected range 1-10")

			lexical_alignment = self._lexical_alignment_score(purpose, node.code_snippet or "")
			integration_signals = self._extract_integration_signals(node.code_snippet or "")

			claimed_integrations = len(summary.outbound_calls) + len(summary.inbound_contracts)
			integration_confidence = 1.0
			if claimed_integrations > 0 and integration_signals == 0:
				integration_confidence = 0.45
				issues.append("integration claims are not strongly evidenced in code")

			precheck[node.uri] = {
				"issues": issues,
				"hard_fail": hard_fail,
				"faithfulness_heuristic": lexical_alignment,
				"truthfulness_heuristic": self._clamp_score((lexical_alignment * 0.6) + (integration_confidence * 0.4)),
				"rubric_heuristic": self._clamp_score(1.0 - (0.08 * len(issues))),
			}

		return precheck

	def _judge_batch(
		self,
		nodes: List[Node],
		summaries: Dict[str, SemanticSummary],
		relations: List[Relation],
		existing_semantics: Dict[str, SemanticSummary],
		precheck: Dict[str, Dict[str, Any]],
	) -> tuple[Dict[str, Dict[str, Any]], bool]:
		if not summaries:
			return {}, True

		batch_payload: Dict[str, Dict[str, Any]] = {}
		for node in nodes:
			summary = summaries.get(node.uri)
			if not summary:
				continue

			evidence = self._build_evidence(node, relations, existing_semantics)
			batch_payload[node.uri] = {
				"node": {
					"name": node.name,
					"kind": node.kind.value,
					"file_path": node.file_path,
				},
				"summary": summary.model_dump(),
				"precheck": precheck.get(node.uri, {}),
				"evidence": evidence,
			}

		if not batch_payload:
			return {}, True

		all_items = list(batch_payload.items())
		merged: Dict[str, Dict[str, Any]] = {}
		
		# Process chunks in parallel using ThreadPoolExecutor
		with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
			futures = {}
			for idx in range(0, len(all_items), self.max_nodes_per_call):
				chunk = dict(all_items[idx: idx + self.max_nodes_per_call])
				future = executor.submit(self._judge_payload, chunk)
				futures[future] = chunk
			
			for future in as_completed(futures):
				parsed_chunk = future.result()
				if parsed_chunk and isinstance(parsed_chunk, dict):
					merged.update(parsed_chunk)
				else:
					logger.warning("Failed to judge a chunk of nodes, falling back to heuristics for this chunk.")

		return merged, len(merged) > 0 or not all_items

	def _judge_payload(self, batch_payload: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Dict[str, Any]]]:
		if not batch_payload:
			return {}

		prompt = f"""
You are a strict semantic summary judge.
Return JSON only, no markdown and no explanation.

Global rubric:
{self.rubric}

Important Notes:
1. For FILE and CLASS nodes, method bodies are intentionally stubbed out (`pass` or empty). DO NOT penalize them for lacking implementation bodies. Instead, evaluate their purpose and functionality by examining their related nodes (child functions/methods provided in the evidence), along with their signatures and structure.
2. Rely primarily on code logic and structure rather than comments.

Task:
Score each summary against evidence and rubric.
For each top-level key (node URI), return this object:
- faithfulness_score: number in [0,1]
- truthfulness_score: number in [0,1]
- rubric_score: number in [0,1]
- rubric_checks: array of objects with keys criterion, pass, note (pass must be "T" or "F")
- issues: array of concise strings

Do not add or remove top-level keys.

Input:
{json.dumps(batch_payload, ensure_ascii=True)}
"""

		try:
			response = self.llm.call(prompt)
		except Exception as exc:
			logger.warning("Semantic validator judge call failed: %s", exc)
			return None

		cleaned = self._extract_json(response)
		try:
			parsed = json.loads(cleaned)
			if isinstance(parsed, dict):
				return parsed
		except json.JSONDecodeError:
			logger.warning("Semantic validator judge response was not valid JSON")

		return None

	def _merge_reports(
		self,
		summaries: Dict[str, SemanticSummary],
		precheck: Dict[str, Dict[str, Any]],
		judged: Dict[str, Dict[str, Any]],
	) -> Dict[str, Dict[str, Any]]:
		reports: Dict[str, Dict[str, Any]] = {}
		for uri in summaries.keys():
			pre = precheck.get(uri, {})
			judge = judged.get(uri, {}) if isinstance(judged, dict) else {}

			faithfulness = self._safe_score(judge.get("faithfulness_score"), pre.get("faithfulness_heuristic", 0.0))
			truthfulness = self._safe_score(judge.get("truthfulness_score"), pre.get("truthfulness_heuristic", 0.0))
			rubric_score = self._safe_score(judge.get("rubric_score"), pre.get("rubric_heuristic", 0.0))

			issues: List[str] = []
			issues.extend(pre.get("issues", []))
			judge_issues = judge.get("issues", [])
			if isinstance(judge_issues, list):
				for issue in judge_issues:
					text = str(issue).strip()
					if text:
						issues.append(text)

			# Keep deterministic ordering while removing duplicates.
			dedup_issues = list(dict.fromkeys(issues))
			hard_fail = bool(pre.get("hard_fail", False))

			passed = (
				not hard_fail
				and faithfulness >= self.faithfulness_threshold
				and truthfulness >= self.truthfulness_threshold
				and rubric_score >= self.rubric_threshold
			)

			reports[uri] = {
				"faithfulness_score": faithfulness,
				"truthfulness_score": truthfulness,
				"rubric_score": rubric_score,
				"passed": passed,
				"issues": dedup_issues,
				"rubric_checks": judge.get("rubric_checks", []),
			}

		return reports

	def _repair_failed_nodes(
		self,
		failed_uris: List[str],
		nodes: List[Node],
		summaries: Dict[str, SemanticSummary],
		relations: List[Relation],
		existing_semantics: Dict[str, SemanticSummary],
		reports: Dict[str, Dict[str, Any]],
	) -> Dict[str, SemanticSummary]:
		node_by_uri = {node.uri: node for node in nodes}

		repair_payload: Dict[str, Dict[str, Any]] = {}
		for uri in failed_uris:
			node = node_by_uri.get(uri)
			summary = summaries.get(uri)
			if not node or not summary:
				continue

			repair_payload[uri] = {
				"node": {
					"name": node.name,
					"kind": node.kind.value,
					"file_path": node.file_path,
				},
				"current_summary": summary.model_dump(),
				"evidence": self._build_evidence(node, relations, existing_semantics),
				"validation_issues": reports.get(uri, {}).get("issues", []),
				"rubric": self.rubric,
			}

		if not repair_payload:
			return {}

		all_items = list(repair_payload.items())
		repaired: Dict[str, SemanticSummary] = {}
		
		# Process chunks in parallel using ThreadPoolExecutor
		with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
			futures = {}
			for idx in range(0, len(all_items), self.max_nodes_per_call):
				chunk_payload = dict(all_items[idx: idx + self.max_nodes_per_call])
				future = executor.submit(self._repair_payload_chunk, chunk_payload, node_by_uri, summaries)
				futures[future] = chunk_payload
			
			for future in as_completed(futures):
				chunk_repaired = future.result()
				repaired.update(chunk_repaired)

		return repaired

	def _repair_payload_chunk(
		self,
		repair_payload: Dict[str, Dict[str, Any]],
		node_by_uri: Dict[str, Node],
		summaries: Dict[str, SemanticSummary],
	) -> Dict[str, SemanticSummary]:
		if not repair_payload:
			return {}

		prompt = f"""
You are a semantic summary repair assistant.
Return JSON only, no markdown and no explanation.

For each top-level key (node URI), output a corrected summary object with exactly:
- purpose (string)
- feature_domain (string)
- complexity_score (integer 1-10)
- outbound_calls (array of strings)
- inbound_contracts (array of strings)
- is_cross_repo_candidate ("T" or "F")

Use evidence and issues to repair unsupported claims.
Do not add or remove top-level keys.

Important Notes:
1. For FILE and CLASS nodes, method bodies are intentionally stubbed out (`pass` or empty). DO NOT penalize them for lacking implementation bodies. Instead, evaluate their purpose and functionality by examining their related nodes (child functions/methods provided in the evidence), along with their signatures and structure.
2. Rely primarily on code logic and structure rather than comments.

Input:
{json.dumps(repair_payload, ensure_ascii=True)}
"""

		try:
			response = self.llm.call(prompt)
		except Exception as exc:
			logger.warning("Semantic validator repair call failed: %s", exc)
			return {}

		cleaned = self._extract_json(response)
		try:
			parsed = json.loads(cleaned)
		except json.JSONDecodeError:
			logger.warning("Semantic validator repair response was not valid JSON")
			return {}

		if not isinstance(parsed, dict):
			return {}

		repaired: Dict[str, SemanticSummary] = {}
		for uri, payload in parsed.items():
			if uri not in repair_payload:
				continue

			node = node_by_uri.get(uri)
			current = summaries.get(uri)
			if not node or not current:
				continue

			if not isinstance(payload, dict):
				continue

			repaired[uri] = SemanticSummary(
				purpose=str(payload.get("purpose") or current.purpose or ""),
				feature_domain=str(payload.get("feature_domain") or current.feature_domain or ""),
				complexity_score=self._normalize_complexity(payload.get("complexity_score"), current.complexity_score),
				outbound_calls=self._normalize_string_list(payload.get("outbound_calls") if "outbound_calls" in payload else current.outbound_calls),
				inbound_contracts=self._normalize_string_list(payload.get("inbound_contracts") if "inbound_contracts" in payload else current.inbound_contracts),
				is_cross_repo_candidate=self._normalize_cross_repo_candidate(
					payload.get("is_cross_repo_candidate", current.is_cross_repo_candidate),
					node.kind,
				),
			)

		return repaired

	def _build_evidence(
		self,
		node: Node,
		relations: List[Relation],
		existing_semantics: Dict[str, SemanticSummary],
	) -> Dict[str, Any]:
		code = (node.code_snippet or "")[: self.max_code_chars]
		relation_hints: List[str] = []
		for relation in relations:
			if relation.src == node.uri:
				hint = self._relation_hint(relation.type, relation.dst, existing_semantics, outbound=True)
				if hint:
					relation_hints.append(hint)
			elif relation.dst == node.uri:
				hint = self._relation_hint(relation.type, relation.src, existing_semantics, outbound=False)
				if hint:
					relation_hints.append(hint)

		# Keep evidence compact to preserve token efficiency.
		return {
			"code_signals": self._extract_code_signals(code),
			"relation_hints": relation_hints,
		}

	def _relation_hint(
		self,
		relation_type: str,
		peer_uri: str,
		existing_semantics: Dict[str, SemanticSummary],
		outbound: bool,
	) -> str:
		peer_name = peer_uri.split(":")[-1] if ":" in peer_uri else peer_uri
		prefix = "OUT" if outbound else "IN"
		peer_summary = existing_semantics.get(peer_uri)
		if isinstance(peer_summary, SemanticSummary) and peer_summary.purpose:
			return f"{prefix}:{relation_type}:{peer_name}:{peer_summary.purpose[:120]}"
		return f"{prefix}:{relation_type}:{peer_name}"

# to be checked
	def _extract_code_signals(self, code: str) -> Dict[str, Any]:
		lines = [line.strip() for line in code.splitlines() if line.strip()]
		compact = "\n".join(lines)

		# def_matches = re.findall(r"\b(def|class|function|interface|async\s+def)\s+[A-Za-z_][A-Za-z0-9_]*", compact)
		# import_matches = re.findall(r"\b(import|from)\s+[A-Za-z0-9_\.]+", compact)
		# url_matches = re.findall(r"https?://[^\s'\"]+", compact)
		# endpoint_matches = re.findall(r"@(app|router|bp)\.(get|post|put|delete|patch)\b", compact)
		# queue_keywords = len(re.findall(r"\b(rabbitmq|kafka|queue|topic|publish|consume|sqs|pubsub)\b", compact, flags=re.IGNORECASE))

		signals = {
			"snippet": compact,
		}
		return signals

	@staticmethod
	def _extract_integration_signals(code: str) -> int:
		if not code:
			return 0
		patterns = [
			r"https?://",
			r"\b(requests\.|httpx\.|aiohttp\.|grpc\.|fetch\b|axios\.|urllib\.)",
			r"\b(rabbitmq|kafka|queue|topic|publish|consume|sqs|pubsub)\b",
			r"@(app|router|bp)\.(get|post|put|delete|patch)\b",
			r"\b(api\.|client\.|service\.)"
		]
		count = 0
		for pattern in patterns:
			count += len(re.findall(pattern, code, flags=re.IGNORECASE))
		return count

	@staticmethod
	def _tokenize(text: str) -> List[str]:
		tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text.lower())
		return [token for token in tokens if token not in STOPWORDS]

	def _lexical_alignment_score(self, purpose: str, code: str) -> float:
		purpose_tokens = set(self._tokenize(purpose))
		code_tokens = set(self._tokenize(code[: self.max_code_chars]))
		if not purpose_tokens:
			return 0.0
		if not code_tokens:
			return 0.0
		overlap = purpose_tokens.intersection(code_tokens)
		return self._clamp_score(len(overlap) / max(1, len(purpose_tokens)))

	def _attach_validation_metadata(
		self,
		nodes: List[Node],
		reports: Dict[str, Dict[str, Any]],
		attempts_used: int,
		status_override: Optional[str] = None,
	) -> None:
		for node in nodes:
			report = reports.get(node.uri, {})
			if not report and not status_override:
				continue
			status = status_override if status_override else ("pass" if report.get("passed", False) else "fail")
			node.metadata["semantic_validation"] = {
				"status": status,
				"faithfulness_score": report.get("faithfulness_score"),
				"truthfulness_score": report.get("truthfulness_score"),
				"rubric_score": report.get("rubric_score"),
				"issues": report.get("issues", []),
				"attempts_used": attempts_used,
				"thresholds": {
					"faithfulness": self.faithfulness_threshold,
					"truthfulness": self.truthfulness_threshold,
					"rubric": self.rubric_threshold,
				},
			}

	def _load_rubric(self, rubric_path: str) -> str:
		candidate_paths = [
			rubric_path,
			os.path.join(os.path.dirname(__file__), "validation_rubric.txt"),
		]
		for path in candidate_paths:
			if not path:
				continue
			try:
				if os.path.exists(path):
					with open(path, "r", encoding="utf-8") as handle:
						content = handle.read().strip()
						if content:
							return content
			except OSError:
				logger.warning("Failed to read semantic validation rubric from %s", path)
		return DEFAULT_VALIDATION_RUBRIC

	@staticmethod
	def _normalize_complexity(value: Any, fallback: Optional[int]) -> Optional[int]:
		try:
			parsed = int(value)
			if 1 <= parsed <= 10:
				return parsed
		except (TypeError, ValueError):
			pass

		if fallback is None:
			return 1
		if fallback < 1:
			return 1
		if fallback > 10:
			return 10
		return fallback

	@staticmethod
	def _safe_score(value: Any, fallback: float) -> float:
		try:
			return SemanticValidator._clamp_score(float(value))
		except (TypeError, ValueError):
			return SemanticValidator._clamp_score(fallback)

	@staticmethod
	def _clamp_score(value: float) -> float:
		if value < 0:
			return 0.0
		if value > 1:
			return 1.0
		return float(value)
