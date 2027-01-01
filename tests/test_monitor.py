"""Tests for WarmBench resource monitor."""

import time
import pytest
from warmbench.monitor import ResourceMonitor, ResourceSnapshot


def test_resource_snapshot_creation():
    """Test creating a resource snapshot."""
    snapshot = ResourceSnapshot(
        timestamp=1234567890.0,
        ram_available_gb=4.5,
        gpu_vram_free_mb=2000.0,
        gpu_utilization_pct=50.0,
        external_idle=True
    )
    
    assert snapshot.timestamp == 1234567890.0
    assert snapshot.ram_available_gb == 4.5
    assert snapshot.gpu_vram_free_mb == 2000.0
    assert snapshot.gpu_utilization_pct == 50.0
    assert snapshot.external_idle is True


def test_resource_monitor_initialization():
    """Test initializing resource monitor."""
    monitor = ResourceMonitor()
    assert monitor.idle_state_file is None
    assert len(monitor.samples) == 0


def test_resource_monitor_with_idle_file():
    """Test initializing monitor with idle state file."""
    monitor = ResourceMonitor(idle_state_file="/path/to/idle.json")
    assert monitor.idle_state_file == "/path/to/idle.json"


def test_has_sufficient_resources():
    """Test resource sufficiency check."""
    monitor = ResourceMonitor()
    
    # Test with sufficient RAM
    snapshot = ResourceSnapshot(
        timestamp=1234567890.0,
        ram_available_gb=5.0
    )
    assert monitor.has_sufficient_resources(snapshot, min_ram_gb=2.0) == True
    
    # Test with insufficient RAM
    snapshot_low = ResourceSnapshot(
        timestamp=1234567890.0,
        ram_available_gb=1.0
    )
    assert monitor.has_sufficient_resources(snapshot_low, min_ram_gb=2.0) == False


def test_has_sufficient_resources_with_gpu():
    """Test resource check with GPU thresholds."""
    monitor = ResourceMonitor()
    
    # Test with sufficient GPU memory
    snapshot = ResourceSnapshot(
        timestamp=1234567890.0,
        ram_available_gb=5.0,
        gpu_vram_free_mb=2000.0
    )
    assert monitor.has_sufficient_resources(snapshot, min_ram_gb=2.0, min_vram_mb=1000.0) == True
    
    # Test with insufficient GPU memory
    snapshot_low_gpu = ResourceSnapshot(
        timestamp=1234567890.0,
        ram_available_gb=5.0,
        gpu_vram_free_mb=500.0
    )
    assert monitor.has_sufficient_resources(snapshot_low_gpu, min_ram_gb=2.0, min_vram_mb=1000.0) == False


def test_has_sufficient_resources_with_external_idle():
    """Test resource check with external idle state."""
    monitor = ResourceMonitor()
    
    # Test with external idle = True
    snapshot_idle = ResourceSnapshot(
        timestamp=1234567890.0,
        ram_available_gb=5.0,
        external_idle=True
    )
    assert monitor.has_sufficient_resources(snapshot_idle, min_ram_gb=2.0) == True
    
    # Test with external idle = False
    snapshot_busy = ResourceSnapshot(
        timestamp=1234567890.0,
        ram_available_gb=5.0,
        external_idle=False
    )
    assert monitor.has_sufficient_resources(snapshot_busy, min_ram_gb=2.0) == False


def test_add_and_get_samples():
    """Test adding and retrieving samples."""
    monitor = ResourceMonitor()
    
    snapshot1 = ResourceSnapshot(timestamp=1000.0, ram_available_gb=3.0)
    snapshot2 = ResourceSnapshot(timestamp=1001.0, ram_available_gb=4.0)
    
    monitor.add_sample(snapshot1)
    monitor.add_sample(snapshot2)
    
    samples = monitor.get_samples()
    assert len(samples) == 2
    assert samples[0].ram_available_gb == 3.0
    assert samples[1].ram_available_gb == 4.0


def test_clear_samples():
    """Test clearing samples."""
    monitor = ResourceMonitor()
    
    snapshot = ResourceSnapshot(timestamp=1000.0, ram_available_gb=3.0)
    monitor.add_sample(snapshot)
    
    assert len(monitor.get_samples()) == 1
    
    monitor.clear_samples()
    assert len(monitor.get_samples()) == 0


def test_ram_unavailable_returns_none(monkeypatch):
    """RAM detection must degrade gracefully, never fabricate a value like 999 GB."""
    import warmbench.monitor as monitor_module

    def fake_ram():
        raise RuntimeError("memory info unavailable")

    monkeypatch.setattr(monitor_module.ResourceMonitor, "_get_ram_windows", fake_ram)
    # Force the Windows branch
    monkeypatch.setattr(monitor_module.ctypes, "windll", object(), raising=False)

    monitor = ResourceMonitor()
    snapshot = monitor.take_snapshot()
    assert snapshot.ram_available_gb is None


def test_has_sufficient_resources_with_unknown_ram():
    """Unknown RAM availability must be treated conservatively (insufficient)."""
    monitor = ResourceMonitor()
    snapshot = ResourceSnapshot(timestamp=1234567890.0, ram_available_gb=None)
    assert monitor.has_sufficient_resources(snapshot, min_ram_gb=2.0) == False


def test_background_monitoring_collects_samples():
    """Background sampling at an interval must actually populate samples."""
    monitor = ResourceMonitor()
    monitor.start_background_monitoring(0.05)
    assert monitor.is_monitoring()

    time.sleep(0.3)
    monitor.stop_background_monitoring()

    assert not monitor.is_monitoring()
    samples = monitor.get_samples()
    # ~0.3s at 0.05s interval should yield multiple samples
    assert len(samples) >= 2
    assert all(isinstance(s, ResourceSnapshot) for s in samples)


def test_background_monitoring_rejects_non_positive_interval():
    """Non-positive intervals must be rejected."""
    monitor = ResourceMonitor()
    with pytest.raises(ValueError):
        monitor.start_background_monitoring(0)
    with pytest.raises(ValueError):
        monitor.start_background_monitoring(-1.0)


def test_gpu_baseline_and_delta():
    """GPU attribution: baseline recording and delta detection."""
    monitor = ResourceMonitor()

    # No GPU available -> baseline is None, delta is None
    assert monitor.record_gpu_baseline() is None or monitor.gpu_baseline is not None

    # Simulate a baseline and a later snapshot with synthetic GPU data
    monitor.gpu_baseline = ResourceSnapshot(
        timestamp=1000.0,
        ram_available_gb=4.0,
        gpu_vram_free_mb=8000.0,
        gpu_utilization_pct=20.0
    )
    current = ResourceSnapshot(
        timestamp=2000.0,
        ram_available_gb=4.0,
        gpu_vram_free_mb=6000.0,
        gpu_utilization_pct=60.0
    )

    delta = monitor.detect_gpu_delta(current)
    assert delta is not None
    assert delta["utilization_delta_pct"] == 40.0
    assert delta["vram_free_delta_mb"] == 2000.0
    assert monitor.has_unexpected_gpu_increase(current, threshold_pct=10.0) == True
    assert monitor.has_unexpected_gpu_increase(current, threshold_pct=50.0) == False


def test_gpu_delta_without_baseline_returns_none():
    """Delta detection without a recorded baseline must return None."""
    monitor = ResourceMonitor()
    monitor.gpu_baseline = None
    snapshot = ResourceSnapshot(
        timestamp=2000.0,
        ram_available_gb=4.0,
        gpu_vram_free_mb=6000.0,
        gpu_utilization_pct=60.0
    )
    assert monitor.detect_gpu_delta(snapshot) is None
    assert monitor.has_unexpected_gpu_increase(snapshot) == False