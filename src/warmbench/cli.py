"""CLI interface for WarmBench."""

import argparse
import sys
import time
from warmbench.monitor import ResourceMonitor
from warmbench.engine import BenchmarkEngine

# Retry policy for benchmark requests: exponential backoff
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 2.0


def create_parser():
    """Create argument parser for WarmBench CLI."""
    parser = argparse.ArgumentParser(
        prog='warmbench',
        description='Benchmark your local LLM while keeping your AI assistant responsive'
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Benchmark command
    benchmark_parser = subparsers.add_parser('benchmark', help='Run a benchmark')
    benchmark_parser.add_argument('--endpoint', required=True, help='OpenAI-compatible endpoint URL')
    benchmark_parser.add_argument('--model', required=True, help='Model identifier')
    benchmark_parser.add_argument('--api-key', help='API key for authentication')
    benchmark_parser.add_argument('--max-tokens', type=int, default=120, help='Maximum tokens to generate')
    benchmark_parser.add_argument('--temperature', type=float, default=0.0, help='Sampling temperature')
    benchmark_parser.add_argument('--min-ram-gb', type=float, default=2.0, help='Minimum RAM available (GB)')
    benchmark_parser.add_argument('--min-vram-mb', type=float, default=1000.0, help='Minimum GPU memory available (MB)')
    benchmark_parser.add_argument('--monitor-interval', type=float, default=0.6, help='Seconds between resource samples during background monitoring')
    benchmark_parser.add_argument('--idle-state-file', help='Path to external idle-state JSON file')
    benchmark_parser.add_argument('--output', help='Output file for results (JSON or CSV)')
    benchmark_parser.add_argument('--dry-run', action='store_true', help='Show configuration without running')

    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare baseline and current results')
    compare_parser.add_argument('--baseline', required=True, help='Path to baseline results JSON')
    compare_parser.add_argument('--current', required=True, help='Path to current results JSON')

    return parser


def export_results(engine, output_path):
    """Export engine results to the requested file format."""
    if output_path.endswith('.csv'):
        engine.export_csv(output_path)
    else:
        engine.export_json(output_path)
    print(f"✓ Results exported to {output_path}")


def cmd_benchmark(args):
    """Run benchmark command."""
    if args.dry_run:
        print("=== WARM BENCH DRY RUN ===")
        print(f"Endpoint: {args.endpoint}")
        print(f"Model: {args.model}")
        print(f"Max tokens: {args.max_tokens}")
        print(f"Temperature: {args.temperature}")
        print(f"Min RAM: {args.min_ram_gb} GB")
        print(f"Min VRAM: {args.min_vram_mb} MB")
        print(f"Monitor interval: {args.monitor_interval}s")
        print(f"Idle state file: {args.idle_state_file or 'none'}")
        print(f"Output: {args.output or 'stdout'}")
        print("\n=== DRY RUN COMPLETE ===")
        return

    # Initialize monitor and engine
    monitor = ResourceMonitor(
        idle_state_file=args.idle_state_file,
        min_ram_gb=args.min_ram_gb,
        min_vram_mb=args.min_vram_mb
    )
    engine = BenchmarkEngine(
        endpoint=args.endpoint,
        model=args.model,
        api_key=args.api_key
    )

    # Preflight check
    print("=== PREFLIGHT RESOURCE CHECK ===")
    snapshot = monitor.take_snapshot()
    if snapshot.ram_available_gb is not None:
        print(f"RAM available: {snapshot.ram_available_gb:.2f} GB")
    else:
        print("RAM monitoring: unavailable")
    if snapshot.gpu_vram_free_mb is not None:
        print(f"GPU VRAM free: {snapshot.gpu_vram_free_mb:.0f} MB")
        print(f"GPU utilization: {snapshot.gpu_utilization_pct:.0f}%")
    else:
        print("GPU monitoring: not available (nvidia-smi not found)")

    if not monitor.has_sufficient_resources(snapshot, args.min_ram_gb, args.min_vram_mb):
        print("\n❌ Insufficient resources. Aborting benchmark.")
        sys.exit(1)

    print("✓ Resource check passed\n")

    # Record GPU baseline for attribution before benchmarking starts
    baseline = monitor.record_gpu_baseline()
    if baseline is not None and baseline.gpu_utilization_pct is not None:
        print(f"GPU baseline recorded: {baseline.gpu_utilization_pct:.0f}% utilization\n")

    # Start continuous background monitoring at the requested interval
    try:
        monitor.start_background_monitoring(args.monitor_interval)
    except ValueError as e:
        print(f"❌ Invalid monitor interval: {e}")
        sys.exit(1)

    print("=== RUNNING BENCHMARK ===")
    result = None
    interrupted = False
    cancel_event = monitor.cancellation_event

    try:
        # Run the benchmark with automatic backoff and retries on failure.
        # The monitor's cancellation event interrupts the stream if a
        # competing workload is detected or RAM/VRAM drops below the
        # configured thresholds mid-run. Cancellation is cooperative: the
        # flag is checked per streamed line, so it only fires when the next
        # stream event arrives.
        #
        # The retry loop is also cancellation-aware: the flag is checked
        # before each request is issued and while waiting between attempts,
        # so a cancellation requested during backoff stops the retries
        # immediately without sending another HTTP request.
        for attempt in range(1, MAX_RETRIES + 1):
            # Check cancellation before issuing the request: if the flag was
            # set during the previous backoff, do not retry at all.
            if cancel_event is not None and cancel_event.is_set():
                print("⚠ Cancellation requested during retry backoff — "
                      "stopping retries without issuing further requests.")
                break

            result = engine.run_benchmark(
                label="warmbench-test",
                prompt="Write one sentence about efficient computing.",
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                cancel_event=cancel_event,
                monitor=monitor
            )

            if result.error is None:
                break

            if "interrupted" in (result.error or "").lower():
                # Competing workload detected — do not retry; preserve the
                # partial result and stop.
                print(f"⚠ {result.error}")
                print("  Partial results preserved. Benchmark stopped without retry.")
                break

            if attempt < MAX_RETRIES:
                delay = BACKOFF_BASE_SECONDS ** attempt
                print(f"❌ Attempt {attempt} failed: {result.error}")
                print(f"  Retrying in {delay:.1f}s (automatic backoff)...")
                # Wait on the cancellation event instead of sleeping blindly,
                # so a cancellation arriving during backoff is observed
                # promptly and the retry loop breaks immediately.
                if cancel_event is not None:
                    if cancel_event.wait(delay):
                        print("⚠ Cancellation requested during retry backoff — "
                              "stopping retries without issuing further requests.")
                        break
                else:
                    time.sleep(delay)
            else:
                print(f"❌ Benchmark failed after {MAX_RETRIES} attempts: {result.error}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n⚠ Interrupted by user (KeyboardInterrupt). Preserving partial results.")

    finally:
        monitor.stop_background_monitoring()

    samples = monitor.get_samples()
    print(f"Collected {len(samples)} resource samples during the run "
          f"(interval: {args.monitor_interval}s)")

    # GPU attribution: compare current GPU status against the recorded baseline
    current_snapshot = monitor.take_snapshot()
    delta = monitor.detect_gpu_delta(current_snapshot)
    if delta is not None:
        print(f"GPU attribution: utilization delta {delta['utilization_delta_pct']:+.0f}% "
              f"vs baseline")
        if monitor.has_unexpected_gpu_increase(current_snapshot, threshold_pct=10.0):
            print("⚠ Unexpected GPU utilization increase detected — "
                  "competing workload may be affecting results.")
    else:
        print("GPU attribution: no baseline available (GPU monitoring not available)")

    if interrupted:
        # Preserve partial results even when interrupted
        if args.output and engine.get_results():
            export_results(engine, args.output)
        sys.exit(130)

    if result is None or result.error:
        if args.output and engine.get_results():
            export_results(engine, args.output)
        sys.exit(1)

    # Guard against None timing values: an empty completed stream produces
    # no TTFT, and formatting None with :.0f would raise TypeError.
    if result.ttft_ms is not None:
        print(f"Time to first token: {result.ttft_ms:.0f} ms")
    else:
        print("Time to first token: not measured (no tokens received)")
    if result.total_ms is not None:
        print(f"Total time: {result.total_ms:.0f} ms")
    else:
        print("Total time: not measured")
    if result.completion_tokens is not None:
        print(f"Completion tokens: {result.completion_tokens}")
    else:
        print("Completion tokens: not reported by server")
    if result.completion_tokens_per_sec is not None:
        print(f"Tokens/sec: {result.completion_tokens_per_sec:.1f}")
    else:
        print("Tokens/sec: unavailable")
    print(f"\nResponse: {result.response_text}\n")

    # Export results if requested
    if args.output:
        export_results(engine, args.output)


def cmd_compare(args):
    """Run compare command."""
    import json

    try:
        with open(args.baseline, 'r') as f:
            baseline = json.load(f)

        with open(args.current, 'r') as f:
            current = json.load(f)

        print("=== BENCHMARK COMPARISON ===\n")

        if len(baseline) != len(current):
            print("Warning: baseline and current have different number of results\n")

        for i, (base, curr) in enumerate(zip(baseline, current)):
            print(f"Result {i+1}: {curr.get('label', 'unnamed')}")

            if base.get('ttft_ms') and curr.get('ttft_ms'):
                ttft_diff = curr['ttft_ms'] - base['ttft_ms']
                print(f"  TTFT: {curr['ttft_ms']:.0f} ms ({ttft_diff:+.0f} ms from baseline)")

            if base.get('completion_tokens_per_sec') and curr.get('completion_tokens_per_sec'):
                speed_diff = curr['completion_tokens_per_sec'] - base['completion_tokens_per_sec']
                print(f"  Tokens/sec: {curr['completion_tokens_per_sec']:.1f} ({speed_diff:+.1f} from baseline)")

            print()

    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


def main():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()

    if args.command == 'benchmark':
        cmd_benchmark(args)
    elif args.command == 'compare':
        cmd_compare(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()