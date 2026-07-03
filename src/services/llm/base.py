import json
import os
import time
import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

class LLMBase(ABC):
    def __init__(self, token_log_path: str = None):
        self.token_log_path = token_log_path or os.getenv(
            "LLM_TOKEN_LOG_PATH", "benchmark/llm/llm_task_log.jsonl"
        )
        self._accumulated_stats = self._reset_accumulated_stats()
        self._stats_lock = threading.Lock()

    @abstractmethod
    def call(self, prompt: str) -> str:
        pass
    
    def _reset_accumulated_stats(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0,
            "call_count": 0,
            "success_count": 0,
            "failure_count": 0,
            "models_used": set(),
            "errors": [],
        }

    def _accumulate_stats(
        self,
        model: str,
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        latency_ms: int,
        success: bool,
        error: str = None,
    ) -> None:
        with self._stats_lock:
            self._accumulated_stats["call_count"] += 1
            self._accumulated_stats["latency_ms"] += latency_ms
            self._accumulated_stats["models_used"].add(model)

            if success:
                self._accumulated_stats["success_count"] += 1
                if prompt_tokens is not None:
                    self._accumulated_stats["prompt_tokens"] += prompt_tokens
                if completion_tokens is not None:
                    self._accumulated_stats["completion_tokens"] += completion_tokens
                if prompt_tokens is not None and completion_tokens is not None:
                    self._accumulated_stats["total_tokens"] += prompt_tokens + completion_tokens
            else:
                self._accumulated_stats["failure_count"] += 1
                if error:
                    self._accumulated_stats["errors"].append(error)

    def flush_stats(self, files, nodes, relations, total_time) -> Dict[str, Any]:
        stats = self._accumulated_stats
        if stats["call_count"] == 0:
            return stats

        log_entry = {
            "ts": time.time(),
            "models_used": list(stats["models_used"]),
            "prompt_tokens": stats["prompt_tokens"],
            "completion_tokens": stats["completion_tokens"],
            "total_tokens": stats["total_tokens"],
            "total_llm_latency_ms": stats["latency_ms"],
            "total_task_time_s": total_time,
            "call_count": stats["call_count"],
            "success_count": stats["success_count"],
            "failure_count": stats["failure_count"],
            "files": files,
            "nodes": nodes,
            "relations": relations,
        }

        if stats["errors"]:
            log_entry["errors"] = stats["errors"]

        self._append_jsonl(log_entry)

        result = stats.copy()
        result["models_used"] = list(result["models_used"])
        self._accumulated_stats = self._reset_accumulated_stats()
        return result

    def _append_jsonl(self, row: Dict[str, Any]) -> None:
        with open(self.token_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
