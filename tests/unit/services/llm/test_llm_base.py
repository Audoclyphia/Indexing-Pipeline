"""
Unit tests for LLMBase stat tracking (via a minimal concrete subclass).

LLMBase is abstract; we instantiate a trivial subclass to exercise the
non-abstract helpers: _accumulate_stats, flush_stats, _append_jsonl.
"""
import json
import os

import pytest

from src.services.llm.base import LLMBase


class DummyLLM(LLMBase):
    """Minimal concrete LLM for testing stat-tracking helpers."""
    def call(self, prompt: str) -> str:
        return "ok"


@pytest.fixture
def llm(tmp_path, monkeypatch):
    log_path = tmp_path / "token_log.jsonl"
    monkeypatch.setenv("LLM_TOKEN_LOG_PATH", str(log_path))
    return DummyLLM(token_log_path=str(log_path))


class TestAccumulateStatsSuccess:
    def test_success_path_increments_counters(self, llm):
        llm._accumulate_stats(
            model="gpt-4", prompt_tokens=100, completion_tokens=50,
            latency_ms=500, success=True,
        )
        s = llm._accumulated_stats
        assert s["call_count"] == 1
        assert s["success_count"] == 1
        assert s["failure_count"] == 0
        assert s["latency_ms"] == 500
        assert s["prompt_tokens"] == 100
        assert s["completion_tokens"] == 50
        assert s["total_tokens"] == 150
        assert "gpt-4" in s["models_used"]
        assert s["errors"] == []

    def test_total_tokens_only_when_both_present(self, llm):
        """total_tokens accumulates only when both prompt and completion are set."""
        llm._accumulate_stats(model="m", prompt_tokens=10, completion_tokens=None,
                              latency_ms=1, success=True)
        assert llm._accumulated_stats["total_tokens"] == 0
        assert llm._accumulated_stats["prompt_tokens"] == 10

    def test_multiple_calls_accumulate(self, llm):
        llm._accumulate_stats(model="a", prompt_tokens=10, completion_tokens=5,
                              latency_ms=100, success=True)
        llm._accumulate_stats(model="b", prompt_tokens=20, completion_tokens=5,
                              latency_ms=200, success=True)
        s = llm._accumulated_stats
        assert s["call_count"] == 2
        assert s["total_tokens"] == 40
        assert s["latency_ms"] == 300
        assert {"a", "b"} <= s["models_used"]


class TestAccumulateStatsFailure:
    def test_failure_path_records_error(self, llm):
        llm._accumulate_stats(model="m", prompt_tokens=None, completion_tokens=None,
                              latency_ms=10, success=False, error="boom")
        s = llm._accumulated_stats
        assert s["call_count"] == 1
        assert s["failure_count"] == 1
        assert s["success_count"] == 0
        assert "boom" in s["errors"]
        assert s["total_tokens"] == 0


class TestFlushStats:
    def test_flush_returns_accumulated_and_resets(self, llm):
        llm._accumulate_stats(model="m", prompt_tokens=10, completion_tokens=5,
                              latency_ms=100, success=True)
        result = llm.flush_stats(files=1, nodes=2, relations=3, total_time=1.5)

        assert result["call_count"] == 1
        assert result["total_tokens"] == 15
        assert result["models_used"] == ["m"]
        # internal counters reset
        assert llm._accumulated_stats["call_count"] == 0

    def test_flush_no_calls_returns_without_writing(self, llm):
        """When call_count == 0, flush_stats returns early (no log write)."""
        result = llm.flush_stats(files=0, nodes=0, relations=0, total_time=0.0)
        assert result["call_count"] == 0
        # log file must NOT exist (nothing written)
        assert not os.path.exists(llm.token_log_path)


class TestAppendJsonl:
    def test_writes_valid_json_lines(self, llm):
        llm._accumulate_stats(model="m", prompt_tokens=1, completion_tokens=1,
                              latency_ms=1, success=True)
        llm.flush_stats(files=1, nodes=1, relations=1, total_time=0.1)

        with open(llm.token_log_path, encoding="utf-8") as f:
            lines = f.readlines()

        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["call_count"] == 1
        assert entry["total_tokens"] == 2
        assert entry["models_used"] == ["m"]
