"""Integration tests for WarmBench.

Covers streaming, token accuracy, competing workload detection,
resource interruption, unavailable monitoring, malformed responses,
endpoint failures, and result exports.
"""

import csv
import json
import pytest
import requests
from warmbench.engine import BenchmarkEngine, BenchmarkResult
from warmbench.monitor import ResourceMonitor


class FakeStreamResponse:
    """Mock streaming response for testing."""

    def __init__(self, lines):
        self.lines = lines

    def iter_lines(self):
        return iter(self.lines)

    def raise_for_status(self):
        pass


def test_streaming_ttft_measurement(monkeypatch):
    """Test that TTFT is measured correctly during streaming."""
    import warmbench.engine as engine_module

    lines = [
        b'data: {"choices": [{"delta": {"content": "Hello"}}]}',
        b'data: {"choices": [{"delta": {"content": " world"}}]}',
        b'data: {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}',
        b'data: [DONE]',
    ]

    def fake_post(*args, **kwargs):
        return FakeStreamResponse(lines)

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )

    result = engine.run_benchmark(
        label="streaming-test",
        prompt="Test prompt",
        max_tokens=100,
        temperature=0.0
    )

    assert result.ttft_ms is not None
    assert result.ttft_ms > 0
    assert result.response_text == "Hello world"
    assert result.completion_tokens == 2


def test_malformed_response_handling(monkeypatch):
    """Test handling of malformed SSE chunks."""
    import warmbench.engine as engine_module

    lines = [
        b'data: {"choices": [{"delta": {"content": "Valid"}}]}',
        b'data: {invalid json}',  # Malformed
        b'data: {"choices": [{"delta": {"content": " after error"}}]}',
        b'data: {"choices": [], "usage": {"completion_tokens": 3}}',
        b'data: [DONE]',
    ]

    def fake_post(*args, **kwargs):
        return FakeStreamResponse(lines)

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )

    result = engine.run_benchmark(
        label="malformed-test",
        prompt="Test prompt",
        max_tokens=100,
        temperature=0.0
    )

    # Should skip malformed chunk and continue
    assert result.error is None
    assert "Valid" in result.response_text
    assert "after error" in result.response_text
    assert result.completion_tokens == 3


def test_endpoint_failure_handling(monkeypatch):
    """Test handling of endpoint failures."""
    import warmbench.engine as engine_module

    def fake_post(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Connection failed")

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )

    result = engine.run_benchmark(
        label="failure-test",
        prompt="Test prompt",
        max_tokens=100,
        temperature=0.0
    )

    assert result.error is not None
    assert "Connection failed" in result.error
    assert result.ttft_ms is None
    assert result.completion_tokens is None


def test_json_export_roundtrip(tmp_path):
    """Test JSON export and read-back."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )

    result = BenchmarkResult(
        label="export-test",
        prompt="Test prompt",
        max_tokens=100,
        temperature=0.0,
        ttft_ms=150.0,
        total_ms=500.0,
        completion_tokens=25,
        completion_tokens_per_sec=50.0,
        response_text="Test response"
    )
    engine.results.append(result)

    output_path = tmp_path / "results.json"
    engine.export_json(str(output_path))

    # Read back and verify
    with open(output_path, 'r') as f:
        data = json.load(f)

    assert len(data) == 1
    assert data[0]["label"] == "export-test"
    assert data[0]["completion_tokens"] == 25
    assert data[0]["ttft_ms"] == 150.0


def test_csv_export_roundtrip(tmp_path):
    """Test CSV export and read-back."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )

    result1 = BenchmarkResult(
        label="result1",
        prompt="prompt1",
        max_tokens=100,
        temperature=0.0,
        completion_tokens=20
    )
    result2 = BenchmarkResult(
        label="result2",
        prompt="prompt2",
        max_tokens=200,
        temperature=0.5,
        completion_tokens=30
    )
    engine.results.append(result1)
    engine.results.append(result2)

    output_path = tmp_path / "results.csv"
    engine.export_csv(str(output_path))

    # Read back and verify
    with open(output_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0]["label"] == "result1"
    assert rows[1]["label"] == "result2"
    assert rows[0]["completion_tokens"] == "20"
    assert rows[1]["completion_tokens"] == "30"


def test_competing_workload_detection(monkeypatch):
    """Test detection of competing GPU workloads."""
    monitor = ResourceMonitor()

    # Mock GPU status to simulate competing workload
    def fake_gpu_status():
        return (1000.0, 50.0)  # 1000 MB free, 50% utilization

    monkeypatch.setattr(monitor, "_get_gpu_status", fake_gpu_status)

    # Record baseline
    baseline = monitor.record_gpu_baseline()
    assert baseline is not None
    assert baseline.gpu_utilization_pct == 50.0

    # Simulate increased utilization (competing workload)
    def fake_gpu_status_high():
        return (800.0, 70.0)  # 800 MB free, 70% utilization

    monkeypatch.setattr(monitor, "_get_gpu_status", fake_gpu_status_high)

    # Check for unexpected increase
    current = monitor.take_snapshot()
    assert monitor.has_unexpected_gpu_increase(current, threshold_pct=10.0) == True

    delta = monitor.detect_gpu_delta(current)
    assert delta["utilization_delta_pct"] == 20.0
    assert delta["vram_free_delta_mb"] == 200.0


def test_gpu_monitoring_unavailable(monkeypatch):
    """Test behavior when GPU monitoring is unavailable."""
    monitor = ResourceMonitor()

    # Mock GPU status to return None (nvidia-smi not found)
    def fake_gpu_status():
        return (None, None)

    monkeypatch.setattr(monitor, "_get_gpu_status", fake_gpu_status)

    snapshot = monitor.take_snapshot()
    assert snapshot.gpu_vram_free_mb is None
    assert snapshot.gpu_utilization_pct is None

    # Baseline should be None when GPU unavailable
    baseline = monitor.record_gpu_baseline()
    assert baseline is None

    # Delta detection should return None without baseline
    delta = monitor.detect_gpu_delta(snapshot)
    assert delta is None


def test_resource_interruption_handling():
    """Test that partial results are preserved on interruption."""
    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model"
    )

    # Simulate partial results before interruption
    result1 = BenchmarkResult(
        label="partial1",
        prompt="prompt1",
        max_tokens=100,
        temperature=0.0,
        completion_tokens=10
    )
    result2 = BenchmarkResult(
        label="partial2",
        prompt="prompt2",
        max_tokens=200,
        temperature=0.0,
        completion_tokens=15
    )
    engine.results.append(result1)
    engine.results.append(result2)

    # Verify results are preserved
    assert len(engine.get_results()) == 2
    assert engine.get_results()[0].label == "partial1"
    assert engine.get_results()[1].label == "partial2"

    # Verify export works with partial results
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        output_path = f.name

    engine.export_json(output_path)

    with open(output_path, 'r') as f:
        data = json.load(f)

    assert len(data) == 2