"""Regression tests for three confirmed WarmBench defects.

Defect 1: competing workload protection — a streaming benchmark must be
interrupted when the external idle state changes mid-stream.
Defect 2: partial result preservation — interrupted streams must still
export accumulated text and timing.
Defect 3: empty response crash — the CLI must not raise TypeError when a
completed stream produced no content (ttft_ms is None).
"""

import argparse
import json
import threading
import time

import pytest

from warmbench.engine import BenchmarkEngine
from warmbench.monitor import ResourceMonitor, ResourceSnapshot


class SlowStreamResponse:
    """Fake streaming response that yields chunks slowly and can mutate
    the external idle-state file mid-stream."""

    def __init__(self, lines, idle_state_file=None, flip_after_chunk=2,
                 chunk_delay=0.2, cancel_event=None):
        self._lines = lines
        self._idle_state_file = idle_state_file
        self._flip_after_chunk = flip_after_chunk
        self._chunk_delay = chunk_delay
        self._cancel_event = cancel_event

    def raise_for_status(self):
        pass

    def iter_lines(self):
        for index, line in enumerate(self._lines):
            time.sleep(self._chunk_delay)
            yield line
            if index == self._flip_after_chunk:
                if self._idle_state_file:
                    # External workload arrives: the assistant is no longer idle.
                    with open(self._idle_state_file, "w") as f:
                        json.dump({"idle": False}, f)
                if self._cancel_event is not None:
                    # Simulate the cancellation signal a monitor would raise
                    # when it observes the non-idle external state.
                    self._cancel_event.set()


def _content_chunk(text):
    payload = {"choices": [{"delta": {"content": text}}]}
    return ("data: " + json.dumps(payload)).encode("utf-8")


def _usage_chunk(tokens):
    payload = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": tokens}}
    return ("data: " + json.dumps(payload)).encode("utf-8")


def test_competing_workload_interrupts_stream(monkeypatch, tmp_path):
    """Defect 1: changing external idle state mid-stream must interrupt
    the benchmark instead of letting it run to completion."""
    import warmbench.engine as engine_module

    idle_file = tmp_path / "idle.json"
    idle_file.write_text(json.dumps({"idle": True}))

    lines = [
        _content_chunk("Hello"),
        _content_chunk(" world"),
        _content_chunk(" and"),
        _content_chunk(" more"),
        _content_chunk(" text"),
        _usage_chunk(5),
        b'data: [DONE]',
    ]

    def fake_post(*args, **kwargs):
        return SlowStreamResponse(
            lines,
            idle_state_file=str(idle_file),
            flip_after_chunk=2,
            chunk_delay=0.2,
        )

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    monitor = ResourceMonitor(idle_state_file=str(idle_file))
    # Background monitor samples the idle state and must flag cancellation
    # once the external state becomes non-idle.
    monitor.start_background_monitoring(0.05)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(
        label="competing-workload",
        prompt="Say something",
        cancel_event=monitor.cancellation_event,
    )

    monitor.stop_background_monitoring()

    # The benchmark must have been interrupted, not completed.
    assert result.error is not None
    assert "interrupt" in result.error.lower()

    # Only the chunks streamed before the idle flip may be present.
    full_text = "Hello world and more text"
    assert result.response_text != full_text
    assert result.response_text in full_text

    assert len(engine.get_results()) == 1


def test_partial_results_preserved_on_interruption(monkeypatch, tmp_path):
    """Defect 2: an interrupted stream must still export the accumulated
    text and timing instead of losing everything."""
    import warmbench.engine as engine_module

    idle_file = tmp_path / "idle.json"
    idle_file.write_text(json.dumps({"idle": True}))

    lines = [
        _content_chunk("Hello"),
        _content_chunk(" world"),
        _content_chunk(" partial"),
        _content_chunk(" stream"),
        _content_chunk(" data"),
        _usage_chunk(4),
        b'data: [DONE]',
    ]

    def fake_post(*args, **kwargs):
        return SlowStreamResponse(
            lines,
            idle_state_file=str(idle_file),
            flip_after_chunk=0,
            chunk_delay=0.2,
            cancel_event=monitor.cancellation_event,
        )

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    monitor = ResourceMonitor(idle_state_file=str(idle_file))
    monitor.start_background_monitoring(0.05)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(
        label="partial-preservation",
        prompt="Say something",
        cancel_event=monitor.cancellation_event,
    )

    monitor.stop_background_monitoring()

    output_path = tmp_path / "partial_results.json"
    engine.export_json(str(output_path))

    with open(output_path, "r") as f:
        data = json.load(f)

    assert len(data) == 1
    exported = data[0]

    # Accumulated text from the chunks received before interruption.
    # The cancellation fires right after the first chunk ("Hello"), so the
    # later chunks (" world", " partial", ...) must NOT be present.
    assert exported["response_text"] is not None
    assert exported["response_text"] == "Hello"
    # Timing must be preserved, not discarded.
    assert exported["ttft_ms"] is not None
    assert exported["ttft_ms"] > 0
    assert exported["total_ms"] is not None
    assert exported["total_ms"] > 0
    # The interruption is recorded, but the partial result survives.
    assert exported["error"] is not None


def test_cli_empty_stream_no_typeerror(monkeypatch, capsys):
    """Defect 3: a completed stream with no content (ttft_ms=None) must not
    crash the CLI with a TypeError."""
    import warmbench.cli as cli_module
    import warmbench.engine as engine_module

    # Completed stream with zero content tokens.
    lines = [
        _usage_chunk(0),
        b'data: [DONE]',
    ]

    def fake_post(*args, **kwargs):
        return SlowStreamResponse(lines, chunk_delay=0.0)

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    class FakeMonitor:
        """Hermetic monitor: preflight passes, no real system sampling."""

        def __init__(self, idle_state_file=None, min_ram_gb=2.0, min_vram_mb=1000.0):
            self.idle_state_file = idle_state_file
            self.cancellation_event = threading.Event()
            self.cancellation_reason = None

        def take_snapshot(self):
            return ResourceSnapshot(
                timestamp=time.time(),
                ram_available_gb=8.0,
                gpu_vram_free_mb=5000.0,
                gpu_utilization_pct=10.0,
            )

        def has_sufficient_resources(self, snapshot, min_ram_gb=2.0, min_vram_mb=1000.0):
            return True

        def record_gpu_baseline(self):
            return None

        def start_background_monitoring(self, interval):
            pass

        def stop_background_monitoring(self, timeout=5.0):
            pass

        def get_samples(self):
            return []

        def detect_gpu_delta(self, snapshot=None):
            return None

        def has_unexpected_gpu_increase(self, snapshot=None, threshold_pct=10.0):
            return False

    monkeypatch.setattr(cli_module, "ResourceMonitor", FakeMonitor)

    args = argparse.Namespace(
        command="benchmark",
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
        api_key=None,
        max_tokens=100,
        temperature=0.0,
        min_ram_gb=2.0,
        min_vram_mb=1000.0,
        monitor_interval=0.6,
        idle_state_file=None,
        output=None,
        dry_run=False,
    )

    # Must not raise TypeError.
    cli_module.cmd_benchmark(args)

    captured = capsys.readouterr()
    assert "TypeError" not in captured.err
    assert "Time to first token" in captured.out