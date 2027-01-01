"""Tests for WarmBench resource monitor."""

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