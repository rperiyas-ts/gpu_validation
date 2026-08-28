"""
GPU metrics capture and temperature monitoring.
"""

import time

from .config import GPUMetrics, TestConfig, TemperatureExceeded
from .utils import run_command


def capture_gpu_metrics() -> GPUMetrics:
    """
    Capture current GPU metrics from nvidia-smi.
    
    Returns GPUMetrics with temperature, power, utilization, and memory usage.
    Values are aggregated across all GPUs (max temp/power/util, sum memory).
    """
    metrics = GPUMetrics(timestamp=time.time())
    
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits"
    ])
    
    if rc != 0:
        return metrics
    
    try:
        temps = []
        powers = []
        utils = []
        mem_used = 0.0
        mem_total = 0.0
        
        for line in stdout.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                try:
                    temps.append(float(parts[0]))
                except (ValueError, TypeError):
                    pass
                try:
                    powers.append(float(parts[1]))
                except (ValueError, TypeError):
                    pass
                try:
                    # utilization.gpu may have "N/A" or similar
                    utils.append(float(parts[2]))
                except (ValueError, TypeError):
                    pass
                try:
                    mem_used += float(parts[3]) / 1024  # MiB to GiB
                except (ValueError, TypeError):
                    pass
                try:
                    mem_total += float(parts[4]) / 1024  # MiB to GiB
                except (ValueError, TypeError):
                    pass
        
        if temps:
            metrics.temperature_c = max(temps)
        if powers:
            metrics.power_w = sum(powers)  # Total power across GPUs
        if utils:
            metrics.utilization_pct = max(utils)  # Max utilization
        if mem_used > 0:
            metrics.memory_used_gib = mem_used
        if mem_total > 0:
            metrics.memory_total_gib = mem_total
            
    except Exception:
        pass
    
    return metrics


def merge_peak_metrics(current: GPUMetrics, peak: GPUMetrics | None) -> GPUMetrics:
    """Update peak metrics with maximum values."""
    if peak is None:
        return GPUMetrics(
            timestamp=current.timestamp,
            temperature_c=current.temperature_c,
            power_w=current.power_w,
            utilization_pct=current.utilization_pct,
            memory_used_gib=current.memory_used_gib,
            memory_total_gib=current.memory_total_gib
        )
    
    return GPUMetrics(
        timestamp=current.timestamp,
        temperature_c=max(filter(None, [current.temperature_c, peak.temperature_c]), default=None),
        power_w=max(filter(None, [current.power_w, peak.power_w]), default=None),
        utilization_pct=max(filter(None, [current.utilization_pct, peak.utilization_pct]), default=None),
        memory_used_gib=max(filter(None, [current.memory_used_gib, peak.memory_used_gib]), default=None),
        memory_total_gib=current.memory_total_gib or peak.memory_total_gib
    )


def get_gpu_temperature() -> float | None:
    """Get current GPU temperature from nvidia-smi."""
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits"
    ])
    
    if rc != 0:
        return None
    
    try:
        # Get max temperature across all GPUs
        temps = [float(t.strip()) for t in stdout.strip().split("\n") if t.strip()]
        return max(temps) if temps else None
    except (ValueError, IndexError):
        return None


def check_temperature(config: TestConfig, context: str = "") -> tuple[float | None, bool, str]:
    """
    Check GPU temperature and determine if it's safe to continue.
    
    Returns:
        (temperature, is_critical, status_message)
        - temperature: Current temp in Celsius (or None if unavailable)
        - is_critical: True if temp exceeds critical limit
        - status_message: Human-readable status
    """
    temp = get_gpu_temperature()
    
    if temp is None:
        return None, False, "Temperature unavailable"
    
    context_str = f" ({context})" if context else ""
    
    if temp >= config.critical_temp_limit_c:
        return temp, True, (
            f"CRITICAL: GPU temperature {temp}°C exceeds "
            f"critical limit {config.critical_temp_limit_c}°C{context_str}"
        )
    elif temp >= config.temperature_limit_c:
        return temp, False, (
            f"WARNING: GPU temperature {temp}°C exceeds "
            f"warning threshold {config.temperature_limit_c}°C{context_str}"
        )
    else:
        return temp, False, f"Temperature: {temp}°C{context_str}"


def monitor_temperature(config: TestConfig, context: str = "") -> float | None:
    """
    Monitor temperature and raise TemperatureExceeded if critical.
    
    Call this periodically during long-running tests.
    
    Returns:
        Current temperature (or None if unavailable)
    
    Raises:
        TemperatureExceeded if temp >= critical_temp_limit_c
    """
    temp, is_critical, message = check_temperature(config, context)
    
    if is_critical:
        raise TemperatureExceeded(temp, config.critical_temp_limit_c)
    
    return temp
