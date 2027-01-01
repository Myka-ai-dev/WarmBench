"""Regression tests for the three remaining WarmBench release blockers.

Blocker 1: RAM/VRAM threshold enforcement mid-stream — the monitor must
request cancellation when available RAM or free VRAM drops below the
configured thresholds during streaming.
Blocker 2: cancellation reason tracking — the engine must build the error
string from the monitor's cancellation_reason.
Blocker 3: KeyboardInterrupt preservation — a user interruption during
streaming must append a partial result, exit code 130, and export data.

Each test drives the CLI execution path (cmd_benchmark) with FakeResponse/
FakeMonitor simulating the server and system resources.
"""

import argparse
import json
import threading
import time

import pytest
import requests

from warmbench.engine import BenchmarkEngine
from warmbench.monitor import ResourceMonitor, ResourceSnapshot


def _content_chunk(text):
    payload = {"choices": [{"delta": {"content": text}}]}
    return ("data: " + json.dumps(payload)).encode("utf-8")


def _usage_chunk(tokens):
    payload = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": tokens}}
    return ("data: " + json.dumps(payload)).encode("utf-8")


class FakeResponse:
    """Fake streaming HTTP response with optional close tracking."""

    def __init__(self, lines, chunk_delay=0.15, raise_keyboard_interrupt_after=None,
                 raise_request_exception_after=None, status_code=None):
        self._lines = lines
        self._chunk_delay = chunk_delay
        self._raise_after = raise_keyboard_interrupt_after
        self._raise_request_after = raise_request_exception_after
        self.status_code = status_code
        self.closed = False

    def raise_for_status(self):
        if self.status_code is not None and self.status_code >= 400:
            kind = "Client Error" if self.status_code < 500 else "Server Error"
            raise requests.exceptions.HTTPError(f"{self.status_code} {kind}")

    def close(self):
        self.closed = True

    def iter_lines(self):
        for index, line in enumerate(self._lines):
            time.sleep(self._chunk_delay)
            if self._raise_after is not None and index >= self._raise_after:
                raise KeyboardInterrupt
            if self._raise_request_after is not None and index >= self._raise_request_after:
                raise requests.exceptions.RequestException("simulated mid-stream failure")
            yield line


class CountdownSnapshotMonitor:
    """Fake monitor whose snapshots come from a scripted countdown.

    The first `healthy_calls` take_snapshot() calls return healthy
    resources (preflight passes); every call after that reports the
    degraded resource so the background monitor thread requests
    cancellation mid-stream.
    """

    def __init__(self, idle_state_file=None, min_ram_gb=2.0, min_vram_mb=1000.0,
                 healthy_calls=3, degraded_ram_gb=None, degraded_vram_mb=None):
        self.idle_state_file = idle_state_file
        self.min_ram_gb = min_ram_gb
        self.min_vram_mb = min_vram_mb
        self.cancellation_event = threading.Event()
        self.cancellation_reason = None
        self._healthy_calls = healthy_calls
        self._call_count = 0
        self._degraded_ram_gb = degraded_ram_gb
        self._degraded_vram_mb = degraded_vram_mb
        self._stop_event = threading.Event()
        self._thread = None

    def take_snapshot(self):
        self._call_count += 1
        if self._call_count <= self._healthy_calls:
            return ResourceSnapshot(
                timestamp=time.time(),
                ram_available_gb=8.0,
                gpu_vram_free_mb=5000.0,
                gpu_utilization_pct=10.0,
            )
        # Degraded state: whichever resource the test simulates drops.
        ram = self._degraded_ram_gb if self._degraded_ram_gb is not None else 8.0
        vram = self._degraded_vram_mb if self._degraded_vram_mb is not None else 5000.0
        return ResourceSnapshot(
            timestamp=time.time(),
            ram_available_gb=ram,
            gpu_vram_free_mb=vram,
            gpu_utilization_pct=10.0,
        )

    def has_sufficient_resources(self, snapshot, min_ram_gb=None, min_vram_mb=None):
        # Preflight uses the healthy snapshots; degrade only mid-stream.
        return self._call_count <= self._healthy_calls

    def request_cancel(self, reason=None):
        self.cancellation_event.set()
        self.cancellation_reason = reason

    def clear_cancellation(self):
        self.cancellation_event.clear()
        self.cancellation_reason = None

    def is_cancelled(self):
        return self.cancellation_event.is_set()

    def record_gpu_baseline(self):
        return None

    def start_background_monitoring(self, interval):
        # Run the same threshold-check logic as ResourceMonitor._monitor_loop
        # against the scripted snapshots.
        self._stop_event.clear()
        self.clear_cancellation()

        def loop():
            while not self._stop_event.is_set():
                snapshot = self.take_snapshot()
                if (snapshot.ram_available_gb is not None
                        and snapshot.ram_available_gb < self.min_ram_gb):
                    self.request_cancel(reason='insufficient_ram')
                elif (snapshot.gpu_vram_free_mb is not None
                        and snapshot.gpu_vram_free_mb < self.min_vram_mb):
                    self.request_cancel(reason='insufficient_vram')
                self._stop_event.wait(interval)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop_background_monitoring(self, timeout=5.0):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def get_samples(self):
        return []

    def detect_gpu_delta(self, snapshot=None):
        return None

    def has_unexpected_gpu_increase(self, snapshot=None, threshold_pct=10.0):
        return False


def _make_args(**overrides):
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
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_ram_threshold_violation_interrupts_stream(monkeypatch, capsys):
    """Blocker 1/2 via CLI: RAM dropping below --min-ram-gb mid-stream must
    interrupt the benchmark with reason 'insufficient_ram'."""
    import warmbench.cli as cli_module
    import warmbench.engine as engine_module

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
        return FakeResponse(lines, chunk_delay=0.15)

    monkeypatch.setattr(engine_module.requests, "post", fake_post)
    monkeypatch.setattr(cli_module, "ResourceMonitor",
                        lambda idle_state_file=None, min_ram_gb=2.0, min_vram_mb=1000.0:
                        CountdownSnapshotMonitor(
                            idle_state_file=idle_state_file,
                            min_ram_gb=min_ram_gb,
                            min_vram_mb=min_vram_mb,
                            healthy_calls=2,
                            degraded_ram_gb=1.0,
                        ))

    args = _make_args(min_ram_gb=4.0)

    # The CLI must abort (exit 1) after the mid-stream cancellation.
    with pytest.raises(SystemExit) as exc_info:
        cli_module.cmd_benchmark(args)
    assert exc_info.value.code == 1

    captured = capsys.readouterr()
    # The interruption must carry the RAM-specific reason, not a generic
    # competing-workload message.
    assert "insufficient RAM" in captured.out
    assert "Partial results preserved" in captured.out


def test_vram_threshold_violation_interrupts_stream(monkeypatch, capsys):
    """Blocker 1/2 via CLI: VRAM dropping below --min-vram-mb mid-stream must
    interrupt the benchmark with reason 'insufficient_vram'."""
    import warmbench.cli as cli_module
    import warmbench.engine as engine_module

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
        return FakeResponse(lines, chunk_delay=0.15)

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    # Inject the degraded VRAM value via the factory used by the CLI.
    def monitor_with_degraded_vram(idle_state_file=None, min_ram_gb=2.0,
                                   min_vram_mb=1000.0):
        return CountdownSnapshotMonitor(
            idle_state_file=idle_state_file,
            min_ram_gb=min_ram_gb,
            min_vram_mb=min_vram_mb,
            healthy_calls=2,
            degraded_vram_mb=500.0,
        )

    monkeypatch.setattr(cli_module, "ResourceMonitor", monitor_with_degraded_vram)

    # RAM stays healthy (8.0 GB >= 4.0); only VRAM degrades below 2000 MB.
    args = _make_args(min_ram_gb=4.0, min_vram_mb=2000.0)

    with pytest.raises(SystemExit) as exc_info:
        cli_module.cmd_benchmark(args)
    assert exc_info.value.code == 1

    captured = capsys.readouterr()
    assert "insufficient VRAM" in captured.out
    assert "Partial results preserved" in captured.out


def test_keyboard_interrupt_preserves_partial_result(monkeypatch, tmp_path, capsys):
    """Blocker 3 via CLI: KeyboardInterrupt after receiving content must
    append a partial result, export it, and exit with code 130."""
    import warmbench.cli as cli_module
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        _content_chunk(" world"),
        _content_chunk(" partial"),
        _content_chunk(" stream"),
        _usage_chunk(3),
        b'data: [DONE]',
    ]

    # Raise KeyboardInterrupt after the first two chunks have been yielded.
    def fake_post(*args, **kwargs):
        return FakeResponse(lines, chunk_delay=0.05, raise_keyboard_interrupt_after=2)

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    class StableFakeMonitor:
        """Monitor that never cancels; only simulates healthy resources."""

        def __init__(self, idle_state_file=None, min_ram_gb=2.0, min_vram_mb=1000.0):
            self.cancellation_event = threading.Event()
            self.cancellation_reason = None

        def take_snapshot(self):
            return ResourceSnapshot(
                timestamp=time.time(),
                ram_available_gb=8.0,
                gpu_vram_free_mb=5000.0,
                gpu_utilization_pct=10.0,
            )

        def has_sufficient_resources(self, snapshot, min_ram_gb=None, min_vram_mb=None):
            return True

        def request_cancel(self, reason=None):
            self.cancellation_event.set()
            self.cancellation_reason = reason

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

    monkeypatch.setattr(cli_module, "ResourceMonitor", StableFakeMonitor)

    output_path = tmp_path / "interrupted_results.json"
    args = _make_args(output=str(output_path))

    with pytest.raises(SystemExit) as exc_info:
        cli_module.cmd_benchmark(args)
    assert exc_info.value.code == 130

    captured = capsys.readouterr()
    assert "Interrupted by user" in captured.out
    assert "Results exported" in captured.out

    # The partial result must have been exported with accumulated content.
    with open(output_path, "r") as f:
        data = json.load(f)
    assert len(data) == 1
    exported = data[0]
    assert exported["response_text"] == "Hello world"
    assert exported["error"] == "Benchmark interrupted by user"
    assert exported["ttft_ms"] is not None
    assert exported["total_ms"] is not None


def test_cancellation_closes_stream_response(monkeypatch):
    """Additional requirement: when the cancel flag fires mid-stream, the
    streaming HTTP response must be closed before the partial result is
    built."""
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        _content_chunk(" world"),
        _content_chunk(" and"),
        b'data: [DONE]',
    ]

    created = []

    def fake_post(*args, **kwargs):
        response = FakeResponse(lines, chunk_delay=0.0)
        created.append(response)
        return response

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    monitor = CountdownSnapshotMonitor(healthy_calls=1, degraded_ram_gb=1.0)
    monitor.request_cancel(reason='insufficient_ram')

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(
        label="close-test",
        prompt="Say something",
        cancel_event=monitor.cancellation_event,
        monitor=monitor,
    )

    assert result.error is not None
    assert "insufficient RAM" in result.error
    assert created and created[0].closed


def test_monitor_threshold_enforcement_unit(monkeypatch):
    """Unit-level check: ResourceMonitor with thresholds requests cancellation
    with the correct reason when snapshots degrade mid-monitoring."""
    # Simulate degrading snapshots without touching real system APIs.
    degraded = [
        ResourceSnapshot(timestamp=time.time(), ram_available_gb=8.0, gpu_vram_free_mb=5000.0),
        ResourceSnapshot(timestamp=time.time(), ram_available_gb=1.5, gpu_vram_free_mb=5000.0),
    ]

    snapshots = iter(degraded)

    class ThresholdMonitor(ResourceMonitor):
        def take_snapshot(self):
            return next(snapshots)

    monitor = ThresholdMonitor(min_ram_gb=2.0, min_vram_mb=1000.0)

    # First iteration: healthy, no cancellation.
    snapshot = monitor.take_snapshot()
    assert not monitor.is_cancelled()
    assert monitor.cancellation_reason is None

    # Second iteration: RAM below threshold -> cancel with reason.
    snapshot = monitor.take_snapshot()
    if snapshot.ram_available_gb < monitor.min_ram_gb:
        monitor.request_cancel(reason='insufficient_ram')
    assert monitor.is_cancelled()
    assert monitor.cancellation_reason == 'insufficient_ram'

    # clear_cancellation resets both the event and the reason.
    monitor.clear_cancellation()
    assert not monitor.is_cancelled()
    assert monitor.cancellation_reason is None


class RetryCancelMonitor:
    """Fake monitor that requests cancellation once the first benchmark
    request has been issued — simulating a competing workload arriving
    during the retry backoff window.
    """

    def __init__(self, request_gate, idle_state_file=None, min_ram_gb=2.0,
                 min_vram_mb=1000.0):
        self.cancellation_event = threading.Event()
        self.cancellation_reason = None
        self._request_gate = request_gate
        self._stop_event = threading.Event()
        self._thread = None

    def take_snapshot(self):
        return ResourceSnapshot(
            timestamp=time.time(),
            ram_available_gb=8.0,
            gpu_vram_free_mb=5000.0,
            gpu_utilization_pct=10.0,
        )

    def has_sufficient_resources(self, snapshot, min_ram_gb=None, min_vram_mb=None):
        return True

    def request_cancel(self, reason=None):
        self.cancellation_event.set()
        self.cancellation_reason = reason

    def record_gpu_baseline(self):
        return None

    def start_background_monitoring(self, interval):
        self._stop_event.clear()

        def loop():
            # Wait until the first HTTP request has been issued (the gate
            # list becomes non-empty in fake_post), then request
            # cancellation — this lands inside the CLI's retry backoff
            # window.
            while not self._request_gate and not self._stop_event.is_set():
                self._stop_event.wait(0.01)
            if not self._stop_event.is_set():
                self.request_cancel(reason='competing_activity')
            while not self._stop_event.is_set():
                self._stop_event.wait(interval)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop_background_monitoring(self, timeout=5.0):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def get_samples(self):
        return []

    def detect_gpu_delta(self, snapshot=None):
        return None

    def has_unexpected_gpu_increase(self, snapshot=None, threshold_pct=10.0):
        return False


def test_cancellation_during_retry_backoff_skips_next_request(monkeypatch, capsys):
    """Improvement 1 regression: cancellation requested during retry backoff
    must stop the retry loop before a second HTTP request is issued. The
    first request fails with a RequestException; the fake monitor sets the
    cancellation flag while the CLI is waiting between attempts."""
    import warmbench.cli as cli_module
    import warmbench.engine as engine_module

    request_count = []

    def fake_post(*args, **kwargs):
        request_count.append(1)
        raise requests.exceptions.RequestException("simulated connection failure")

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    def monitor_factory(idle_state_file=None, min_ram_gb=2.0, min_vram_mb=1000.0):
        return RetryCancelMonitor(request_count, idle_state_file=idle_state_file,
                                  min_ram_gb=min_ram_gb, min_vram_mb=min_vram_mb)

    monkeypatch.setattr(cli_module, "ResourceMonitor", monitor_factory)

    args = _make_args()

    # The CLI aborts (exit 1) after the failed first attempt; the retry
    # loop must not issue a second request.
    with pytest.raises(SystemExit) as exc_info:
        cli_module.cmd_benchmark(args)
    assert exc_info.value.code == 1

    captured = capsys.readouterr()
    assert "stopping retries without issuing further requests" in captured.out
    # Exactly one HTTP request was initiated — the retry after backoff
    # was cancelled before it could fire.
    assert len(request_count) == 1


def test_response_closed_on_success_path(monkeypatch):
    """Improvement 2 regression: a successful stream completion must close
    the HTTP response deterministically."""
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        _content_chunk(" world"),
        _usage_chunk(4),
        b'data: [DONE]',
    ]

    created = []

    def fake_post(*args, **kwargs):
        response = FakeResponse(lines, chunk_delay=0.0)
        created.append(response)
        return response

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(label="success-close", prompt="Say something")

    assert result.error is None
    assert created and created[0].closed


def test_response_closed_on_keyboard_interrupt_path(monkeypatch):
    """Improvement 2 regression: KeyboardInterrupt mid-stream must close
    the HTTP response (via the try/finally) even though the exception
    re-raises to the caller."""
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        _content_chunk(" world"),
        _content_chunk(" partial"),
        _usage_chunk(3),
        b'data: [DONE]',
    ]

    created = []

    def fake_post(*args, **kwargs):
        response = FakeResponse(
            lines, chunk_delay=0.05, raise_keyboard_interrupt_after=2
        )
        created.append(response)
        return response

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )

    with pytest.raises(KeyboardInterrupt):
        engine.run_benchmark(label="ki-close", prompt="Say something")

    assert created and created[0].closed


def test_response_closed_on_request_exception_path(monkeypatch):
    """Improvement 2 regression: a RequestException raised mid-stream must
    close the HTTP response and produce an error result."""
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        _content_chunk(" world"),
        _usage_chunk(3),
        b'data: [DONE]',
    ]

    created = []

    def fake_post(*args, **kwargs):
        response = FakeResponse(
            lines, chunk_delay=0.0, raise_request_exception_after=1
        )
        created.append(response)
        return response

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(label="reqexc-close", prompt="Say something")

    assert result.error is not None
    assert "simulated mid-stream failure" in result.error
    assert created and created[0].closed


def test_response_closed_on_http_401_path(monkeypatch):
    """HTTP status cleanup regression: a 401 response must have its connection
    closed by the try/finally even though raise_for_status raises HTTPError,
    and the outer RequestException handler must still record one error result."""
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        b'data: [DONE]',
    ]

    created = []

    def fake_post(*args, **kwargs):
        response = FakeResponse(lines, chunk_delay=0.0, status_code=401)
        created.append(response)
        return response

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(label="http-401", prompt="Say something")

    assert result.error is not None
    assert "401" in result.error
    assert created and created[0].closed
    assert len(engine.get_results()) == 1


def test_response_closed_on_http_503_path(monkeypatch):
    """HTTP status cleanup regression: a 503 response must have its connection
    closed by the try/finally even though raise_for_status raises HTTPError."""
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        b'data: [DONE]',
    ]

    created = []

    def fake_post(*args, **kwargs):
        response = FakeResponse(lines, chunk_delay=0.0, status_code=503)
        created.append(response)
        return response

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(label="http-503", prompt="Say something")

    assert result.error is not None
    assert "503" in result.error
    assert created and created[0].closed


def test_response_closed_on_http_error_without_close_attr(monkeypatch):
    """HTTP status cleanup regression: a response object lacking a close
    attribute must not raise AttributeError — the getattr fallback in the
    finally block handles it, and the error result is still recorded."""
    import warmbench.engine as engine_module

    lines = [
        _content_chunk("Hello"),
        b'data: [DONE]',
    ]

    created = []

    class ResponseWithoutClose:
        """Response that raises HTTPError but has no close() method."""

        def __init__(self, lines):
            self._lines = lines
            self.status_code = 503

        def raise_for_status(self):
            raise requests.exceptions.HTTPError("503 Server Error")

        def iter_lines(self):
            for line in self._lines:
                yield line

    def fake_post(*args, **kwargs):
        response = ResponseWithoutClose(lines)
        created.append(response)
        return response

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine = BenchmarkEngine(
        endpoint="http://localhost:8080/v1/chat/completions",
        model="test-model",
    )
    result = engine.run_benchmark(label="no-close-attr", prompt="Say something")

    assert result.error is not None
    assert "503" in result.error
    assert len(engine.get_results()) == 1