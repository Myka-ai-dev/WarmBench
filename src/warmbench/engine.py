"""Benchmark engine for WarmBench."""

import json
import threading
import time
import requests
from typing import Optional, List
from dataclasses import dataclass


@dataclass
class BenchmarkResult:
    """Result of a single benchmark request."""
    label: str
    prompt: str
    max_tokens: int
    temperature: float
    ttft_ms: Optional[float] = None
    total_ms: Optional[float] = None
    completion_tokens: Optional[int] = None
    completion_tokens_per_sec: Optional[float] = None
    response_text: Optional[str] = None
    error: Optional[str] = None


class BenchmarkEngine:
    """Run benchmarks against OpenAI-compatible endpoints."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: Optional[str] = None,
        timeout: float = 60.0
    ):
        """Initialize benchmark engine.

        Args:
            endpoint: OpenAI-compatible chat completions endpoint
            model: Model identifier
            api_key: Optional API key for authentication
            timeout: Request timeout in seconds
        """
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.results = []

    def run_benchmark(
        self,
        label: str,
        prompt: str,
        max_tokens: int = 120,
        temperature: float = 0.0,
        dry_run: bool = False,
        cancel_event: Optional[threading.Event] = None,
        monitor: Optional[object] = None
    ) -> BenchmarkResult:
        """Run a single benchmark request.

        Cancellation is cooperative: the cancel flag is checked only when
        the next streamed line arrives. Interruption therefore depends on
        the server continuing to emit stream events — if the server stops
        emitting or the stream completes before the check, cancellation has
        no effect on the run.

        Args:
            label: Human-readable label for this benchmark
            prompt: The prompt to send
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            dry_run: If True, don't actually run the request
            cancel_event: Optional threading.Event; when set, the stream
                loop is interrupted and partial results are preserved
            monitor: Optional ResourceMonitor; when provided, its
                cancellation_reason is used to describe the interruption

        Returns:
            BenchmarkResult with timing and token information
        """
        if dry_run:
            return BenchmarkResult(
                label=label,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                response_text="[DRY RUN - no actual request made]"
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            # Ask the server to report token usage in the final stream chunk
            "stream_options": {"include_usage": True}
        }

        start_time = time.time()
        ttft = None
        response_text = ""
        completion_tokens = None
        interrupted = False

        # Human-readable descriptions for cancellation reasons tracked by
        # the monitor (see ResourceMonitor.cancellation_reason).
        reason_messages = {
            'insufficient_ram': "Benchmark interrupted: insufficient RAM",
            'insufficient_vram': "Benchmark interrupted: insufficient VRAM",
            'competing_activity': "Benchmark interrupted: competing workload detected",
            'user_cancel': "Benchmark interrupted: cancelled by user",
        }
        default_message = ("Benchmark interrupted: competing workload detected "
                           "(external state no longer idle)")

        # Issue the request; connection-level failures produce an error
        # result without a response object to clean up.
        try:
            response = requests.post(
                self.endpoint,
                headers=headers,
                json=payload,
                stream=True,
                timeout=self.timeout
            )
        except requests.exceptions.RequestException as e:
            error_result = BenchmarkResult(
                label=label,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                error=str(e)
            )
            self.results.append(error_result)
            return error_result

        # The streaming section is wrapped in try/finally so the response
        # is closed deterministically on every exit path: successful
        # completion, cooperative-cancellation break, KeyboardInterrupt,
        # RequestException mid-stream, HTTP status errors, and any other
        # uncaught exception.
        try:
            first_token_received = False

            try:
                # Raise status errors inside the inner try so the finally
                # below closes the response before the outer RequestException
                # handler records the error result.
                response.raise_for_status()
                for line in response.iter_lines():
                    # Check the cancellation flag on every streamed line so a
                    # competing workload detected mid-stream interrupts the run.
                    if cancel_event is not None and cancel_event.is_set():
                        interrupted = True
                        break

                    if line:
                        line_str = line.decode('utf-8')
                        if line_str.startswith('data: '):
                            data_str = line_str[6:]
                            if data_str.strip() == '[DONE]':
                                break

                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue

                            # Token count comes from the server's usage field,
                            # not from counting streamed chunks.
                            usage = chunk.get('usage')
                            if usage and usage.get('completion_tokens') is not None:
                                completion_tokens = usage['completion_tokens']

                            if 'choices' in chunk and chunk['choices']:
                                choice = chunk['choices'][0]
                                if 'delta' in choice and 'content' in choice['delta']:
                                    content = choice['delta']['content']
                                    if content:
                                        if not first_token_received:
                                            ttft = (time.time() - start_time) * 1000
                                            first_token_received = True
                                        response_text += content
            except KeyboardInterrupt:
                # Preserve partial results, then re-raise so the CLI can
                # report the interruption and exit with code 130.
                total_time = (time.time() - start_time) * 1000
                user_result = BenchmarkResult(
                    label=label,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    ttft_ms=ttft,
                    total_ms=total_time,
                    completion_tokens=completion_tokens,
                    response_text=response_text,
                    error="Benchmark interrupted by user"
                )
                self.results.append(user_result)
                raise
            finally:
                # Deterministic cleanup: close the streaming response on all
                # exit paths (success, cancellation, KeyboardInterrupt,
                # RequestException, uncaught exceptions) so the connection
                # is never left hanging.
                close_fn = getattr(response, 'close', None)
                if callable(close_fn):
                    close_fn()

            total_time = (time.time() - start_time) * 1000

            if completion_tokens is not None and completion_tokens > 0 and ttft is not None:
                elapsed_after_ttft = (total_time - ttft) / 1000
                if elapsed_after_ttft > 0:
                    completion_tokens_per_sec = completion_tokens / elapsed_after_ttft
                else:
                    completion_tokens_per_sec = None
            else:
                completion_tokens_per_sec = None

            if interrupted:
                # Preserve the accumulated text and timing even though the
                # stream was cut short; record the interruption as the error.
                # (The response has already been closed by the finally block.)
                reason = getattr(monitor, 'cancellation_reason', None)
                error_message = reason_messages.get(reason, default_message)
                result = BenchmarkResult(
                    label=label,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    ttft_ms=ttft,
                    total_ms=total_time,
                    completion_tokens=completion_tokens,
                    completion_tokens_per_sec=completion_tokens_per_sec,
                    response_text=response_text,
                    error=error_message
                )
            else:
                result = BenchmarkResult(
                    label=label,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    ttft_ms=ttft,
                    total_ms=total_time,
                    completion_tokens=completion_tokens,
                    completion_tokens_per_sec=completion_tokens_per_sec,
                    response_text=response_text
                )

            self.results.append(result)
            return result

        except requests.exceptions.RequestException as e:
            error_result = BenchmarkResult(
                label=label,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                error=str(e)
            )
            self.results.append(error_result)
            return error_result

    def get_results(self) -> List[BenchmarkResult]:
        """Get all benchmark results."""
        return self.results

    def clear_results(self):
        """Clear all results."""
        self.results = []

    def export_json(self, filepath: str):
        """Export results to JSON file.

        Args:
            filepath: Path to write JSON file
        """
        results_data = []
        for result in self.results:
            results_data.append({
                "label": result.label,
                "prompt": result.prompt,
                "max_tokens": result.max_tokens,
                "temperature": result.temperature,
                "ttft_ms": result.ttft_ms,
                "total_ms": result.total_ms,
                "completion_tokens": result.completion_tokens,
                "completion_tokens_per_sec": result.completion_tokens_per_sec,
                "response_text": result.response_text,
                "error": result.error
            })

        with open(filepath, 'w') as f:
            json.dump(results_data, f, indent=2)

    def export_csv(self, filepath: str):
        """Export results to CSV file.

        Args:
            filepath: Path to write CSV file
        """
        import csv

        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'label', 'prompt', 'max_tokens', 'temperature',
                'ttft_ms', 'total_ms', 'completion_tokens',
                'completion_tokens_per_sec', 'response_text', 'error'
            ])

            for result in self.results:
                writer.writerow([
                    result.label,
                    result.prompt,
                    result.max_tokens,
                    result.temperature,
                    result.ttft_ms,
                    result.total_ms,
                    result.completion_tokens,
                    result.completion_tokens_per_sec,
                    result.response_text,
                    result.error
                ])