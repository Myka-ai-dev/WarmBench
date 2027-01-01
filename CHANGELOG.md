# Changelog

All notable changes to WarmBench will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0-alpha] - 2027-01-01

**Alpha release.** Core benchmarking and resource-monitoring functionality is validated against 45 automated tests. Real-world benchmark validation against production hardware is pending (GPU saturation prevented safe testing at release time).

### Added

- Initial release of WarmBench
- Resource monitoring for system RAM and GPU memory/utilization
- OpenAI-compatible benchmark engine
- CLI interface with benchmark and compare commands
- Dry-run mode for configuration testing
- JSON and CSV result export
- Configurable resource thresholds
- External idle-state detection support
- Preflight resource checks
- Exponential retry backoff on request failures; immediate abort when preflight resources are insufficient; mid-stream cancellation on RAM/VRAM threshold violation or external idle loss
- Platform support for Windows and Linux
- Comprehensive test suite
- Example configurations and results

### Features

- Time to first token measurement
- Tokens per second calculation
- Request latency tracking
- Baseline performance comparison
- Graceful error handling
- Partial result preservation on interruption

### Known Limitations

- GPU monitoring requires NVIDIA drivers (nvidia-smi)
- Workload attribution is heuristic-based
- macOS support is experimental (no GPU monitoring)
- Single endpoint benchmarking only (no parallel comparison)
- No model loading/unloading control

## [Unreleased]

### Planned for v0.2.0

- Multi-endpoint comparison
- Model loading/unloading integration
- Prometheus/Grafana export
- Historical benchmark database
- Automated scheduling
- Notification integration (email, Slack, etc.)

### Planned for v0.3.0

- Distributed benchmarking across multiple machines
- ML-based workload attribution
- Real-time dashboard
- Benchmark result caching and comparison