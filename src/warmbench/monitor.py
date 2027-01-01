"""Resource monitoring for WarmBench."""

import ctypes
import subprocess
import time
from typing import Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class ResourceSnapshot:
    """Snapshot of system resources at a point in time."""
    timestamp: float
    ram_available_gb: float
    gpu_vram_free_mb: Optional[float] = None
    gpu_utilization_pct: Optional[float] = None
    external_idle: Optional[bool] = None


class ResourceMonitor:
    """Monitor system RAM and GPU resources."""
    
    def __init__(self, idle_state_file: Optional[str] = None):
        """Initialize resource monitor.
        
        Args:
            idle_state_file: Optional path to JSON file with idle state information
        """
        self.idle_state_file = idle_state_file
        self.samples = []
    
    def take_snapshot(self) -> ResourceSnapshot:
        """Take a snapshot of current resource usage.
        
        Returns:
            ResourceSnapshot with current RAM and GPU status
        """
        timestamp = time.time()
        
        # Check system RAM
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
    
    def _get_ram_available(self) -> float:
        """Get available system RAM in GB.
        
        Returns:
            Available RAM in gigabytes
        """
        try:
            if hasattr(ctypes, 'windll'):
                # Windows
                return self._get_ram_windows()
            else:
                # Linux/Unix
                return self._get_ram_linux()
        except Exception as e:
            # If we can't read RAM, assume we have enough
            return 999.0
    
    def _get_ram_windows(self) -> float:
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
    
    def _get_ram_linux(self) -> float:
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
            
            return 999.0
        except Exception:
            return 999.0
    
    def _get_gpu_status(self) -> tuple[Optional[float], Optional[float]]:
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
            import json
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
        
        Args:
            snapshot: ResourceSnapshot to check
            min_ram_gb: Minimum RAM required (GB)
            min_vram_mb: Minimum GPU memory required (MB)
            
        Returns:
            True if resources are sufficient
        """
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
    
    def get_samples(self) -> list[ResourceSnapshot]:
        """Get all collected samples."""
        return self.samples
    
    def clear_samples(self):
        """Clear all samples."""
        self.samples = []