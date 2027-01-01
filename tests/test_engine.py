"""Tests for WarmBench benchmark engine."""

import pytest
from warmbench.engine import BenchmarkEngine, BenchmarkResult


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
    
    assert engine.api_key == "test-key"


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