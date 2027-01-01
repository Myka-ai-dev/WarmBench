"""Resource monitoring for WarmBench."""

import ctypes
import json
import subprocess
import threading
import time
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class ResourceSnapshot:
    """Snapshot of system resources at a point in time."""
    timestamp: float
    ram_available_gb: Optional[float]
    gpu_vram_free_mb: Optional[float] = None
    gpu_utilization_pct: Optional[float] = None
    external_idle: Optional[bool] = None


class ResourceMonitor:
    """Monitor system RAM and GPU resources.

    Supports one-shot snapshots as well as continuous background sampling
    at a configurable interval.
    """

    def __init__(
        self,
        idle_state_file: Optional[str] = None,
        min_ram_gb: float = 2.0,
        min_vram_mb: float = 1000.0
    ):
        """Initialize resource monitor.

        Args:
            idle_state_file: Optional path to JSON file with idle state information
            min_ram_gb: Minimum available RAM (GB); mid-stream cancellation
                is requested when available RAM drops below this threshold.
            min_vram_mb: Minimum free GPU VRAM (MB); mid-stream cancellation
                is requested when free VRAM drops below this threshold.
        """
        self.idle_state_file = idle_state_file
        self.min_ram_gb = min_ram_gb
        self.min_vram_mb = min_vram_mb
        self.samples = []
        self.gpu_baseline: Optional[ResourceSnapshot] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        # Thread-safe cancellation flag: set when a competing workload is
        # detected (external state no longer idle), when RAM/VRAM drops
        # below the configured thresholds, or when a caller needs to abort
        # an in-flight benchmark. threading.Event is internally
        # synchronized, so set()/is_set() are safe across threads.
        self._cancellation_event = threading.Event()
        # Reason for the current cancellation: 'insufficient_ram',
        # 'insufficient_vram', 'competing_activity', or 'user_cancel'.
        self._cancellation_reason: Optional[str] = None

    @property
    def cancellation_event(self) -> threading.Event:
        """The cancellation event checked by the benchmark engine."""
        return self._cancellation_event

    @property
    def cancellation_reason(self) -> Optional[str]:
        """Reason for the current cancellation, or None if not cancelled.

        One of: 'insufficient_ram', 'insufficient_vram',
        'competing_activity', 'user_cancel'.
        """
        return self._cancellation_reason

    def request_cancel(self, reason: Optional[str] = None):
        """Flag cancellation in a thread-safe manner.

        Args:
            reason: Optional cancellation reason ('insufficient_ram',
                'insufficient_vram', 'competing_activity', 'user_cancel').
        """
        self._cancellation_event.set()
        self._cancellation_reason = reason

    def clear_cancellation(self):
        """Reset the cancellation flag (thread-safe)."""
        self._cancellation_event.clear()
        self._cancellation_reason = None

    def is_cancelled(self) -> bool:
        """True if cancellation has been requested."""
        return self._cancellation_event.is_set()

    def take_snapshot(self) -> ResourceSnapshot:
        """Take a snapshot of current resource usage.

        Returns:
            ResourceSnapshot with current RAM and GPU status
        """
        timestamp = time.time()

        # Check system RAM (None when unavailable)
        ram_available_gb = self._get_ram_available()

        # Check GPU if available
        gpu_vram_free_mb, gpu_utilization_pct = self._get_gpu_status()

        # Check external idle state if configured
        external_idle = self._check_external_idle()

        return ResourceSnapshot(
            timestamp=timestamp,
            ram_available_gb=ram_available_gb,
            gpu_vram_free_mb=gpu_vram_free_mb,
            gpu_utilization_pct=gpu_utilization_pct,
            external_idle=external_idle
        )

    def _get_ram_available(self) -> Optional[float]:
        """Get available system RAM in GB.

        Returns:
            Available RAM in gigabytes, or None when the information
            cannot be determined (graceful degradation - no fabricated value).
        """
        try:
            if hasattr(ctypes, 'windll'):
                # Windows
                return self._get_ram_windows()
            else:
                # Linux/Unix
                return self._get_ram_linux()
        except Exception:
            # If we can't read RAM, report it as unavailable
            return None

    def _get_ram_windows(self) -> Optional[float]:
        """Get RAM on Windows using GlobalMemoryStatusEx."""
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))

        # Convert bytes to GB
        return stat.ullAvailPhys / (1024 ** 3)

    def _get_ram_linux(self) -> Optional[float]:
        """Get RAM on Linux using /proc/meminfo."""
        try:
            with open('/proc/meminfo', 'r') as f:
                meminfo = f.read()

            # Parse MemAvailable
            for line in meminfo.split('\n'):
                if line.startswith('MemAvailable:'):
                    parts = line.split()
                    kb = int(parts[1])
                    return kb / (1024 ** 2)  # Convert KB to GB

            return None
        except Exception:
            return None

    def _get_gpu_status(self) -> Tuple[Optional[float], Optional[float]]:
        """Get GPU memory free and utilization via nvidia-smi.

        Returns:
            Tuple of (vram_free_mb, utilization_pct) or (None, None) if GPU not available
        """
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=2
            )

            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                if lines:
                    first_line = lines[0]
                    parts = first_line.split(', ')
                    if len(parts) >= 2:
                        vram_free = float(parts[0])
                        utilization = float(parts[1])
                        return vram_free, utilization

            return None, None
        except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
            return None, None

    def _check_external_idle(self) -> Optional[bool]:
        """Check external idle state file if configured.

        Returns:
            True if idle, False if active, None if file not configured or not found
        """
        if not self.idle_state_file:
            return None

        try:
            with open(self.idle_state_file, 'r') as f:
                state = json.load(f)

            # Look for common idle indicators
            if 'idle' in state:
                return bool(state['idle'])
            elif 'status' in state:
                return state['status'] == 'idle'
            elif 'active' in state:
                return not state['active']

            return None
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return None

    def has_sufficient_resources(
        self,
        snapshot: ResourceSnapshot,
        min_ram_gb: float = 2.0,
        min_vram_mb: float = 1000.0
    ) -> bool:
        """Check if a snapshot has sufficient resources.

        Unknown RAM availability is treated conservatively: without a
        measurable RAM reading we cannot confirm headroom, so the check
        fails rather than assuming resources are available.

        Args:
            snapshot: ResourceSnapshot to check
            min_ram_gb: Minimum RAM required (GB)
            min_vram_mb: Minimum GPU memory required (MB)

        Returns:
            True if resources are sufficient
        """
        if snapshot.ram_available_gb is None:
            return False

        if snapshot.ram_available_gb < min_ram_gb:
            return False

        if snapshot.gpu_vram_free_mb is not None and snapshot.gpu_vram_free_mb < min_vram_mb:
            return False

        # Check external idle state if available
        if snapshot.external_idle is not None and not snapshot.external_idle:
            return False

        return True

    def add_sample(self, snapshot: ResourceSnapshot):
        """Add a sample to the time series."""
        self.samples.append(snapshot)

    def get_samples(self) -> list:
        """Get all collected samples."""
        return self.samples

    def clear_samples(self):
        """Clear all samples."""
        self.samples = []

    # --- Continuous background monitoring -------------------------------

    def start_background_monitoring(self, interval: float):
        """Start a background thread that samples resources every `interval` seconds.

        Args:
            interval: Seconds between samples (must be positive)
        """
        if interval <= 0:
            raise ValueError("monitor interval must be positive")

        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return  # already running

        self._stop_event.clear()
        self.clear_cancellation()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True,
            name="warmbench-monitor"
        )
        self._monitor_thread.start()

    def _monitor_loop(self, interval: float):
        """Continuously take snapshots until stopped.

        Cancellation is requested (cooperatively — the engine checks the
        flag per streamed line) when:
        - available RAM drops below `min_ram_gb`,
        - free GPU VRAM drops below `min_vram_mb`,
        - the external idle state becomes non-idle (competing workload).
        """
        while not self._stop_event.is_set():
            snapshot = self.take_snapshot()
            self.add_sample(snapshot)
            if snapshot.ram_available_gb is not None and snapshot.ram_available_gb < self.min_ram_gb:
                self.request_cancel(reason='insufficient_ram')
            elif snapshot.gpu_vram_free_mb is not None and snapshot.gpu_vram_free_mb < self.min_vram_mb:
                self.request_cancel(reason='insufficient_vram')
            elif snapshot.external_idle is False:
                self.request_cancel(reason='competing_activity')
            self._stop_event.wait(interval)

    def stop_background_monitoring(self, timeout: float = 5.0):
        """Stop background monitoring and wait for the thread to finish."""
        self._stop_event.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=timeout)
            self._monitor_thread = None

    def is_monitoring(self) -> bool:
        """True if background monitoring is currently running."""
        return self._monitor_thread is not None and self._monitor_thread.is_alive()

    # --- GPU attribution ------------------------------------------------

    def record_gpu_baseline(self) -> Optional[ResourceSnapshot]:
        """Record the GPU baseline before benchmarking begins.

        Returns:
            The baseline snapshot, or None if GPU monitoring is unavailable.
        """
        snapshot = self.take_snapshot()
        if snapshot.gpu_utilization_pct is None:
            self.gpu_baseline = None
            return None
        self.gpu_baseline = snapshot
        return snapshot

    def detect_gpu_delta(self, snapshot: Optional[ResourceSnapshot] = None) -> Optional[dict]:
        """Compare current GPU status against the recorded baseline.

        Args:
            snapshot: Optional snapshot to compare; defaults to a fresh snapshot.

        Returns:
            Dict with utilization/vram deltas vs baseline, or None when
            no baseline exists or GPU data is unavailable.
        """
        if self.gpu_baseline is None:
            return None

        if snapshot is None:
            snapshot = self.take_snapshot()

        if snapshot.gpu_utilization_pct is None or self.gpu_baseline.gpu_utilization_pct is None:
            return None

        utilization_delta = snapshot.gpu_utilization_pct - self.gpu_baseline.gpu_utilization_pct

        vram_delta = None
        if snapshot.gpu_vram_free_mb is not None and self.gpu_baseline.gpu_vram_free_mb is not None:
            vram_delta = self.gpu_baseline.gpu_vram_free_mb - snapshot.gpu_vram_free_mb

        return {
            "baseline_timestamp": self.gpu_baseline.timestamp,
            "current_timestamp": snapshot.timestamp,
            "utilization_delta_pct": utilization_delta,
            "vram_free_delta_mb": vram_delta,
        }

    def has_unexpected_gpu_increase(
        self,
        snapshot: Optional[ResourceSnapshot] = None,
        threshold_pct: float = 10.0
    ) -> bool:
        """True if GPU utilization rose above baseline by more than the threshold.

        A rising GPU delta during benchmarking suggests competing workloads
        are consuming the GPU; conservative behavior is to flag it.
        """
        delta = self.detect_gpu_delta(snapshot)
        if delta is None:
            return False
        return delta["utilization_delta_pct"] > threshold_pct