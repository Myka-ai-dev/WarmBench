# Benchmark your local LLM while keeping your AI assistant responsive

**Status: Alpha (v0.1.0-alpha)** — This is an early-stage release. The core benchmarking and resource-monitoring functionality is validated, but the API and feature set may evolve. Real-world benchmark validation against production hardware has not yet been performed (see Known Limitations).

WarmBench measures inference performance on shared hardware and aims to avoid disrupting production workloads. A preflight resource check aborts the benchmark immediately when headroom is insufficient; mid-stream cancellation occurs when RAM/VRAM drops below configured thresholds or an external idle-state file reports non-idle (checked per streamed line — cooperative).

## Why WarmBench exists

When you run a local LLM alongside other AI workloads, benchmarking can interfere with production traffic. WarmBench aims to minimize this interference by:

- **Resource awareness**: Monitoring RAM and GPU memory/utilization before and during benchmarks
- **Preflight abort**: Benchmarking stops immediately when resources are insufficient at startup
- **Mid-stream cancellation**: Cancellation is requested when RAM/VRAM drops below configured thresholds or the external idle-state file reports non-idle; the engine checks the flag per streamed line (cooperative — interruption depends on the next stream event arriving)
- **Safe interruption**: Preserving partial results when benchmarks must stop; user interruption (Ctrl+C) exits with code 130
- **OpenAI-compatible**: Works with any endpoint that speaks the OpenAI chat completions API

## Features

- System RAM availability checks (Windows and Linux)
- NVIDIA GPU memory and utilization monitoring
- Configurable resource thresholds
- Optional external workload/idle-state detection
- Preflight resource checks (abort immediately when insufficient)
- Mid-stream cancellation on RAM/VRAM threshold violation or external idle loss
- Exponential retry backoff on request failures (up to 3 attempts; the retry loop is cancellation-aware — if cancellation is requested during backoff, no further HTTP request is issued)
- Deterministic HTTP response cleanup: streaming responses are closed on every exit path (successful completion, cancellation, KeyboardInterrupt, request errors, and unexpected mid-stream exceptions)
- Safe interruption and partial result preservation
- OpenAI-compatible inference endpoints
- Time to first token, tokens per second, request latency
- Baseline performance comparisons
- JSON and CSV result exports
- Dry-run mode

## Installation

```bash
pip install warmbench
```

Or install from source:

```bash
git clone https://github.com/myka-ai-dev/WarmBench.git
cd WarmBench
pip install -e .
```

## Quick start

```bash
# Basic benchmark against a local endpoint
warmbench benchmark --endpoint http://localhost:8080/v1/chat/completions --model my-model

# With resource thresholds
warmbench benchmark --endpoint http://localhost:8080/v1/chat/completions --model my-model --min-ram-gb 2.0 --min-vram-mb 1000

# Dry run to test configuration
warmbench benchmark --endpoint http://localhost:8080/v1/chat/completions --model my-model --dry-run

# Export results
warmbench benchmark --endpoint http://localhost:8080/v1/chat/completions --model my-model --output results.json
```

## CLI examples

### Basic benchmark

```bash
warmbench benchmark \
  --endpoint http://localhost:8080/v1/chat/completions \
  --model llama-3-8b \
  --max-tokens 120 \
  --temperature 0
```

### With resource monitoring

```bash
warmbench benchmark \
  --endpoint http://localhost:8080/v1/chat/completions \
  --model qwen-3-4b \
  --min-ram-gb 3.0 \
  --min-vram-mb 2000 \
  --monitor-interval 0.5 \
  --output benchmark-results.json
```

### Dry run

```bash
warmbench benchmark \
  --endpoint http://localhost:8080/v1/chat/completions \
  --model my-model \
  --dry-run
```

This shows what would be benchmarked without actually running inference.

### Compare baselines

```bash
warmbench compare \
  --baseline baseline-results.json \
  --current current-results.json
```

## Configuration

WarmBench uses command-line arguments for configuration. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--endpoint` | required | OpenAI-compatible chat completions endpoint |
| `--model` | required | Model identifier |
| `--min-ram-gb` | 2.0 | Minimum RAM available (GB) before running |
| `--min-vram-mb` | 1000 | Minimum GPU memory available (MB) |
| `--max-tokens` | 120 | Maximum tokens to generate per request |
| `--temperature` | 0.0 | Sampling temperature |
| `--monitor-interval` | 0.6 | Seconds between resource checks |
| `--output` | stdout | Output file for results (JSON or CSV) |
| `--dry-run` | false | Show configuration without running |

## How resource monitoring works

WarmBench runs a background monitor thread that:

1. **Checks system RAM** using platform-specific APIs (Windows: `GlobalMemoryStatusEx`, Linux: `/proc/meminfo`)
2. **Queries GPU status** via `nvidia-smi` for memory free and utilization percentage
3. **Detects competing workloads** by monitoring external idle-state files
4. **Requests cancellation** when available RAM drops below `--min-ram-gb`, free GPU VRAM drops below `--min-vram-mb`, or the external idle-state file reports non-idle
5. **Preserves partial results** when interruption occurs

The monitor samples every N seconds (configurable via `--monitor-interval`) and maintains a time-series of resource usage.

**Cooperative cancellation semantics**: the cancellation flag is checked per streamed line in the benchmark engine. Interruption therefore depends on the next stream event arriving — if the server stops emitting events or the stream completes before the check, cancellation has no effect on the run. User interruption via Ctrl+C is caught by the CLI, which exports preserved partial results and exits with code 130.

### Workload attribution

WarmBench distinguishes its own benchmark GPU usage from competing workloads by:

- **Baseline comparison**: Recording GPU utilization before benchmark starts
- **Delta detection**: Identifying utilization increases beyond the benchmark's expected contribution
- **External signals**: Optionally checking idle-state files (e.g., gateway status JSON) to detect active competing work

**Limitations**: Without explicit workload attribution, WarmBench cannot perfectly distinguish sources. It uses conservative thresholds and warns post-run when the GPU utilization delta exceeds the configured threshold. WarmBench does not attribute GPU workload automatically based solely on utilization changes.

## Platform support

### Windows

- ✅ System RAM monitoring via `GlobalMemoryStatusEx`
- ✅ GPU monitoring via `nvidia-smi`
- ✅ OpenAI-compatible endpoints

### Linux

- ✅ System RAM monitoring via `/proc/meminfo`
- ✅ GPU monitoring via `nvidia-smi`
- ✅ OpenAI-compatible endpoints

### macOS

- ❌ GPU monitoring not supported (no `nvidia-smi`)
- ✅ System RAM monitoring via `sysctl`
- ✅ OpenAI-compatible endpoints

**Note**: macOS support is experimental. GPU monitoring requires NVIDIA drivers, which are not available on macOS.

## Known limitations

- **GPU monitoring requires NVIDIA drivers**: WarmBench cannot monitor GPU resources without `nvidia-smi` installed
- **Workload attribution is heuristic**: Without explicit signals, WarmBench cannot attribute GPU workload automatically from utilization changes alone; it warns post-run when the delta exceeds a conservative threshold
- **External idle-state detection is optional**: You must configure an idle-state file if your infrastructure provides one
- **Single endpoint only**: WarmBench benchmarks one endpoint at a time (no parallel endpoint comparison)
- **No model loading control**: WarmBench does not load/unload models; it assumes the endpoint is already serving

## Roadmap

### v0.2.0 (planned)

- Multi-endpoint comparison
- Model loading/unloading integration
- Prometheus/Grafana export
- Historical benchmark database
- Automated scheduling (cron-like)
- Notification integration (email, Slack, etc.)

### v0.3.0 (future)

- Distributed benchmarking across multiple machines
- ML-based workload attribution
- Real-time dashboard
- Benchmark result caching and comparison

## Origins

WarmBench was extracted from the development of a privately hosted, always-on personal AI assistant called Myka, where benchmarking inference performance needed to coexist with everyday workloads. The tool emerged from the practical need to measure model performance while minimizing disruption to production traffic.

## License

MIT License. See [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## Support

For issues and questions, please use [GitHub Issues](https://github.com/myka-ai-dev/WarmBench/issues).