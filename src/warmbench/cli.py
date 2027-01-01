"""CLI interface for WarmBench."""

import argparse
import sys
from warmbench.monitor import ResourceMonitor
from warmbench.engine import BenchmarkEngine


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
    benchmark_parser.add_argument('--monitor-interval', type=float, default=0.6, help='Seconds between resource checks')
    benchmark_parser.add_argument('--idle-state-file', help='Path to external idle-state JSON file')
    benchmark_parser.add_argument('--output', help='Output file for results (JSON or CSV)')
    benchmark_parser.add_argument('--dry-run', action='store_true', help='Show configuration without running')
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare baseline and current results')
    compare_parser.add_argument('--baseline', required=True, help='Path to baseline results JSON')
    compare_parser.add_argument('--current', required=True, help='Path to current results JSON')
    
    return parser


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
    monitor = ResourceMonitor(idle_state_file=args.idle_state_file)
    engine = BenchmarkEngine(
        endpoint=args.endpoint,
        model=args.model,
        api_key=args.api_key
    )
    
    # Preflight check
    print("=== PREFLIGHT RESOURCE CHECK ===")
    snapshot = monitor.take_snapshot()
    print(f"RAM available: {snapshot.ram_available_gb:.2f} GB")
    if snapshot.gpu_vram_free_mb is not None:
        print(f"GPU VRAM free: {snapshot.gpu_vram_free_mb:.0f} MB")
        print(f"GPU utilization: {snapshot.gpu_utilization_pct:.0f}%")
    else:
        print("GPU monitoring: not available (nvidia-smi not found)")
    
    if not monitor.has_sufficient_resources(snapshot, args.min_ram_gb, args.min_vram_mb):
        print("\n❌ Insufficient resources. Aborting benchmark.")
        sys.exit(1)
    
    print("✓ Resource check passed\n")
    
    # Run benchmark
    print("=== RUNNING BENCHMARK ===")
    result = engine.run_benchmark(
        label="warmbench-test",
        prompt="Write one sentence about efficient computing.",
        max_tokens=args.max_tokens,
        temperature=args.temperature
    )
    
    if result.error:
        print(f"❌ Benchmark failed: {result.error}")
        sys.exit(1)
    
    print(f"Time to first token: {result.ttft_ms:.0f} ms")
    print(f"Total time: {result.total_ms:.0f} ms")
    print(f"Completion tokens: {result.completion_tokens}")
    print(f"Tokens/sec: {result.completion_tokens_per_sec:.1f}")
    print(f"\nResponse: {result.response_text}\n")
    
    # Export results if requested
    if args.output:
        if args.output.endswith('.csv'):
            engine.export_csv(args.output)
            print(f"✓ Results exported to {args.output}")
        else:
            engine.export_json(args.output)
            print(f"✓ Results exported to {args.output}")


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