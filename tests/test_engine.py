"""Tests for WarmBench benchmark engine."""

import json
import pytest
from warmbench.engine import BenchmarkEngine, BenchmarkResult


class FakeStreamResponse:
    """Minimal fake of a requests streaming response for testing."""

    def __init__(self, lines):
        self._lines = lines

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self._lines)


def test_benchmark_result_creation():
    """Test creating a benchmark result."""
    result = BenchmarkResult(
        label="test-benchmark",
        prompt="Test prompt",
        max_tokens=100,
        temperature=0.5,
        ttft_ms=150.0,
        total_ms=500.0,
        completion_tokens=50,
        completion_tokens_per_sec=100.0,
        response_text="This is a test response"
    )
    
    assert result.label == "test-benchmark"
    assert result.prompt == "Test prompt"
    assert result.max_tokens == 100
    assert result.temperature == 0.5
    assert result.ttft_ms == 150.0
    assert result.total_ms == 500.0
    assert result.completion_tokens == 50
    assert result.completion_tokens_per_sec == 100.0
    assert result.response_text == "This is a test response"
    assert result.error is None


def test_benchmark_engine_initialization():
    """Test initializing benchmark engine."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )
    
    assert engine.endpoint == "http://localhost:8080/v1/chat/completions"
    assert engine.model == "test-model"
    assert engine.api_key is None
    assert len(engine.results) == 0


def test_benchmark_engine_with_api_key():
    """Test initializing engine with API key."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
        api_key="***"
    )
    
    assert engine.api_key == "***"


def test_dry_run_result():
    """Test dry run produces expected result."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )
    
    result = engine.run_benchmark(
        label="dry-run-test",
        prompt="Test prompt",
        dry_run=True
    )
    
    assert result.label == "dry-run-test"
    assert result.response_text == "[DRY RUN - no actual request made]"
    assert result.ttft_ms is None
    assert result.total_ms is None
    assert result.completion_tokens is None


def test_add_and_get_results():
    """Test adding and retrieving results."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )
    
    result1 = BenchmarkResult(
        label="result1",
        prompt="prompt1",
        max_tokens=100,
        temperature=0.0
    )
    result2 = BenchmarkResult(
        label="result2",
        prompt="prompt2",
        max_tokens=200,
        temperature=0.5
    )
    
    engine.results.append(result1)
    engine.results.append(result2)
    
    results = engine.get_results()
    assert len(results) == 2
    assert results[0].label == "result1"
    assert results[1].label == "result2"


def test_clear_results():
    """Test clearing results."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )
    
    result = BenchmarkResult(
        label="test",
        prompt="test",
        max_tokens=100,
        temperature=0.0
    )
    engine.results.append(result)
    
    assert len(engine.get_results()) == 1
    
    engine.clear_results()
    assert len(engine.get_results()) == 0


def test_token_count_from_server_usage_field(monkeypatch):
    """Token count must come from the server usage field, not chunk counting."""
    import warmbench.engine as engine_module

    lines = [
        b'data: {"choices": [{"delta": {"content": "Hello"}}]}',
        b'data: {"choices": [{"delta": {"content": " world"}}]}',
        # Final chunk reports usage from the server (3 tokens, not 2 chunks)
        b'data: {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}',
        b'data: [DONE]',
    ]

    def fake_post(*args, **kwargs):
        return FakeStreamResponse(lines)

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )
    result = engine.run_benchmark(label="usage-test", prompt="Say hello")

    # Usage field wins over the number of streamed content chunks
    assert result.completion_tokens == 3
    assert result.response_text == "Hello world"
    assert result.ttft_ms is not None
    assert result.total_ms is not None
    assert result.error is None


def test_payload_requests_usage_from_server(monkeypatch):
    """The request payload must ask the server to include usage."""
    import warmbench.engine as engine_module

    captured = {}

    def fake_post(*args, **kwargs):
        captured["json"] = kwargs.get("json")
        captured["stream"] = kwargs.get("stream")
        return FakeStreamResponse([b'data: [DONE]'])

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )
    engine.run_benchmark(label="payload-check", prompt="test")

    assert captured["stream"] is True
    assert captured["json"]["stream_options"] == {"include_usage": True}