#!/usr/bin/env python3
"""
NVIDIA H200 GPU Validation Test Suite

Automated test cases for GPU certification and validation:
1. GPU Detection and Identification
2. Initial Health Status
3. Connectivity and Topology
4. HBM Memory Allocation and Data Integrity
5. Basic Compute Functionality
6. ECC Status Monitoring
7. Stability Under Sustained Load
8. Multi-GPU Communication
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None


# ============================================================
# Configuration
# ============================================================

class TestStatus(Enum):
    NOT_RUN = "Not Run"
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


class CriticalError(Exception):
    """
    Raised when a critical system problem occurs that should stop all tests.
    
    Examples:
    - NVIDIA driver not responding
    - GPU hardware failure detected
    - System out of memory
    - CUDA context corruption
    """
    pass


# ============================================================
# Console Logging - Tee output to file and stdout
# ============================================================

class TeeLogger:
    """Captures stdout/stderr to both console and log file."""
    
    def __init__(self, log_file: Path, stream=None):
        self.terminal = stream or sys.stdout
        self.log_file = open(log_file, 'w', encoding='utf-8')
        self.buffer = io.StringIO()
    
    def write(self, message: str):
        self.terminal.write(message)
        self.log_file.write(message)
        self.buffer.write(message)
        self.log_file.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
    
    def get_contents(self) -> str:
        return self.buffer.getvalue()
    
    def close(self):
        self.log_file.close()


def setup_output_directory(base_dir: Path | None = None) -> Path:
    """Create timestamped output directory for logs and reports.
    
    Returns:
        Path to the created directory (e.g., runs/2026-08-28_11-40-41/)
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    if base_dir is None:
        # Default to 'runs' subdirectory of script location
        base_dir = Path(__file__).parent / "runs"
    else:
        base_dir = Path(base_dir)
    
    output_dir = base_dir / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return output_dir


@dataclass
class GPUMetrics:
    """GPU metrics snapshot."""
    timestamp: float = 0.0
    temperature_c: float | None = None
    power_w: float | None = None
    utilization_pct: float | None = None
    memory_used_gib: float | None = None
    memory_total_gib: float | None = None


@dataclass
class TestResult:
    name: str
    status: TestStatus = TestStatus.NOT_RUN
    details: str = ""
    data: dict = field(default_factory=dict)
    duration: float = 0.0
    setup_passed: bool = True
    teardown_passed: bool = True
    # GPU metrics captured before and after test
    metrics_before: GPUMetrics | None = None
    metrics_after: GPUMetrics | None = None
    metrics_peak: GPUMetrics | None = None  # Peak/max values during test
    metrics_min: GPUMetrics | None = None   # Minimum values during test


@dataclass
class TestConfig:
    expected_gpu_count: int = 1
    expected_gpu_model: str = "H200"
    hbm_test_size_gib: float = 10.0
    hbm_test_passes: int = 1
    hbm_progressive: bool = False  # Run progressive sizes (10 → 50 → 100 GiB)
    hbm_endurance: bool = False  # Run full endurance test (100 GiB × 10 passes)
    stress_duration_minutes: int = 30
    temperature_limit_c: float = 83.0  # Warning threshold
    critical_temp_limit_c: float = 90.0  # Stop test immediately
    power_limit_percent: float = 100.0
    verbose: bool = False


class TemperatureExceeded(Exception):
    """Raised when GPU temperature exceeds critical limit."""
    def __init__(self, temperature: float, limit: float):
        self.temperature = temperature
        self.limit = limit
        super().__init__(
            f"GPU temperature {temperature}°C exceeds critical limit {limit}°C"
        )


# ============================================================
# Utility Functions
# ============================================================

def run_command(cmd: list[str], timeout: int = 60) -> tuple[int, str, str]:
    """Run a command and return (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "Command timed out"
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"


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


def print_header(text: str, char: str = "=", width: int = 70):
    """Print a formatted header."""
    print()
    print(char * width)
    print(text)
    print(char * width)


def print_result(result: TestResult):
    """Print a test result with GPU metrics."""
    status_colors = {
        TestStatus.PASS: "\033[92m",  # Green
        TestStatus.FAIL: "\033[91m",  # Red
        TestStatus.WARN: "\033[93m",  # Yellow
        TestStatus.SKIP: "\033[94m",  # Blue
        TestStatus.NOT_RUN: "\033[90m",  # Gray
        TestStatus.CRITICAL: "\033[95m",  # Magenta
    }
    reset = "\033[0m"
    
    color = status_colors.get(result.status, "")
    print(f"\n{result.name}: {color}{result.status.value}{reset}")
    
    if result.details:
        for line in result.details.split("\n"):
            print(f"  {line}")
    
    if result.duration > 0:
        print(f"  Duration: {result.duration:.2f}s")
    
    # Print GPU metrics if available
    if result.metrics_peak:
        metrics_parts = []
        if result.metrics_peak.temperature_c is not None:
            temp = result.metrics_peak.temperature_c
            temp_color = "\033[92m"  # Green
            if temp > 75:
                temp_color = "\033[93m"  # Yellow
            if temp > 83:
                temp_color = "\033[91m"  # Red
            metrics_parts.append(f"Temp: {temp_color}{temp:.0f}°C{reset}")
        if result.metrics_peak.power_w is not None:
            metrics_parts.append(f"Power: {result.metrics_peak.power_w:.0f}W")
        if result.metrics_peak.utilization_pct is not None:
            metrics_parts.append(f"Util: {result.metrics_peak.utilization_pct:.0f}%")
        if result.metrics_peak.memory_used_gib is not None:
            metrics_parts.append(f"Mem: {result.metrics_peak.memory_used_gib:.1f} GiB")
        
        if metrics_parts:
            print(f"  Peak: {' | '.join(metrics_parts)}")
    
    if not result.setup_passed:
        print(f"  {status_colors[TestStatus.WARN]}Setup: FAILED{reset}")
    if not result.teardown_passed:
        print(f"  {status_colors[TestStatus.WARN]}Teardown: FAILED{reset}")


# ============================================================
# Critical System Health Check
# ============================================================

def check_system_health() -> tuple[bool, str]:
    """
    Check if the system is healthy enough to continue testing.
    
    Returns:
        (is_healthy, error_message)
    
    Raises:
        CriticalError if system is in unrecoverable state
    """
    # Check nvidia-smi is responding
    rc, stdout, stderr = run_command(["nvidia-smi", "-L"], timeout=30)
    
    if rc != 0:
        if "driver" in stderr.lower() or "failed" in stderr.lower():
            raise CriticalError(
                f"NVIDIA driver not responding: {stderr}"
            )
        return False, f"nvidia-smi failed: {stderr}"
    
    # Check for Xid errors (GPU hardware errors)
    rc, stdout, stderr = run_command([
        "nvidia-smi", "-q", "-d", "PAGE_RETIREMENT"
    ], timeout=30)
    
    if rc == 0 and "Pending" in stdout:
        # Check if there are pending page retirements (serious HW issue)
        if "Yes" in stdout.split("Pending")[1][:50]:
            raise CriticalError(
                "GPU has pending page retirements - hardware issue detected"
            )
    
    # Check CUDA context if torch is available
    if torch is not None and torch.cuda.is_available():
        try:
            # Simple CUDA operation to verify context is healthy
            test_tensor = torch.zeros(1, device="cuda")
            del test_tensor
            torch.cuda.synchronize()
        except RuntimeError as e:
            error_msg = str(e).lower()
            if "out of memory" in error_msg:
                raise CriticalError(
                    f"GPU out of memory - cannot continue: {e}"
                )
            if "device-side assert" in error_msg:
                raise CriticalError(
                    f"CUDA device-side assertion - GPU context corrupted: {e}"
                )
            if "illegal memory access" in error_msg:
                raise CriticalError(
                    f"CUDA illegal memory access - GPU context corrupted: {e}"
                )
            return False, f"CUDA error: {e}"
    
    return True, ""


# ============================================================
# Test Setup and Teardown
# ============================================================

def default_setup(config: TestConfig) -> tuple[bool, str]:
    """
    Default setup for all tests.
    
    Returns:
        (success, error_message)
    """
    try:
        # Verify basic system health
        is_healthy, error = check_system_health()
        if not is_healthy:
            return False, error
        
        # Clear any previous CUDA errors
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        return True, ""
    
    except CriticalError:
        raise  # Re-raise critical errors
    except Exception as e:
        return False, f"Setup error: {e}"


def default_teardown(config: TestConfig) -> tuple[bool, str]:
    """
    Default teardown for all tests.
    
    Returns:
        (success, error_message)
    """
    try:
        # Force garbage collection
        import gc
        gc.collect()
        
        # Clear CUDA cache
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Brief pause to allow GPU to stabilize
        time.sleep(0.5)
        
        return True, ""
    
    except Exception as e:
        return False, f"Teardown error: {e}"


def run_test_with_setup_teardown(
    test_func,
    config: TestConfig,
    setup_func=None,
    teardown_func=None
) -> TestResult:
    """
    Run a test with setup and teardown, handling errors appropriately.
    
    - Normal test failures: Returns FAIL result, allows other tests to continue
    - Critical errors: Raises CriticalError to stop all testing
    - Captures GPU metrics (temp, power, utilization) before and after test
    """
    setup_func = setup_func or default_setup
    teardown_func = teardown_func or default_teardown
    
    result = TestResult(name=test_func.__name__)
    
    # Capture metrics before test
    metrics_before = capture_gpu_metrics()
    
    # Setup phase
    try:
        setup_ok, setup_error = setup_func(config)
        if not setup_ok:
            result.setup_passed = False
            result.status = TestStatus.FAIL
            result.details = f"Setup failed: {setup_error}"
            result.metrics_before = metrics_before
            result.metrics_after = capture_gpu_metrics()
            return result
    except CriticalError:
        raise
    except Exception as e:
        result.setup_passed = False
        result.status = TestStatus.FAIL
        result.details = f"Setup exception: {e}"
        result.metrics_before = metrics_before
        result.metrics_after = capture_gpu_metrics()
        return result
    
    # Test execution phase
    try:
        result = test_func(config)
        result.setup_passed = True
    except CriticalError:
        raise
    except KeyboardInterrupt:
        result.status = TestStatus.FAIL
        result.details = "Test interrupted by user"
    except Exception as e:
        result.status = TestStatus.FAIL
        result.details = f"Test exception: {e}"
    
    # Capture metrics after test
    metrics_after = capture_gpu_metrics()
    
    # Store metrics in result
    result.metrics_before = metrics_before
    result.metrics_after = metrics_after
    
    # Calculate peak (max) metrics from before/after (approximation)
    # For tests that track their own peak values, merge with result.data
    peak_temp = max(filter(None, [
        metrics_before.temperature_c,
        metrics_after.temperature_c,
        result.data.get("max_temp")
    ]), default=None)
    peak_power = max(filter(None, [
        metrics_before.power_w,
        metrics_after.power_w,
        result.data.get("max_power")
    ]), default=None)
    peak_util = max(filter(None, [
        metrics_before.utilization_pct,
        metrics_after.utilization_pct,
        result.data.get("max_util")
    ]), default=None)
    peak_mem = max(filter(None, [
        metrics_before.memory_used_gib,
        metrics_after.memory_used_gib,
        result.data.get("max_mem")
    ]), default=None)
    
    result.metrics_peak = GPUMetrics(
        timestamp=metrics_after.timestamp,
        temperature_c=peak_temp,
        power_w=peak_power,
        utilization_pct=peak_util,
        memory_used_gib=peak_mem,
        memory_total_gib=metrics_after.memory_total_gib
    )
    
    # Calculate min metrics from before/after
    # For tests that track their own min values, merge with result.data
    min_temp = min(filter(None, [
        metrics_before.temperature_c,
        metrics_after.temperature_c,
        result.data.get("min_temp")
    ]), default=None)
    min_power = min(filter(None, [
        metrics_before.power_w,
        metrics_after.power_w,
        result.data.get("min_power")
    ]), default=None)
    min_util = min(filter(None, [
        metrics_before.utilization_pct,
        metrics_after.utilization_pct,
        result.data.get("min_util")
    ]), default=None)
    min_mem = min(filter(None, [
        metrics_before.memory_used_gib,
        metrics_after.memory_used_gib,
        result.data.get("min_mem")
    ]), default=None)
    
    result.metrics_min = GPUMetrics(
        timestamp=metrics_before.timestamp,
        temperature_c=min_temp,
        power_w=min_power,
        utilization_pct=min_util,
        memory_used_gib=min_mem,
        memory_total_gib=metrics_before.memory_total_gib
    )
    
    # Teardown phase (always runs unless critical error)
    try:
        teardown_ok, teardown_error = teardown_func(config)
        result.teardown_passed = teardown_ok
        if not teardown_ok:
            if result.details:
                result.details += f"\nTeardown failed: {teardown_error}"
            else:
                result.details = f"Teardown failed: {teardown_error}"
    except CriticalError:
        raise
    except Exception as e:
        result.teardown_passed = False
        if result.details:
            result.details += f"\nTeardown exception: {e}"
        else:
            result.details = f"Teardown exception: {e}"
    
    return result


# ============================================================
# Test 1: GPU Detection and Identification
# ============================================================

def test_gpu_detection(config: TestConfig) -> TestResult:
    """
    Verify all NVIDIA GPUs are detected and correctly identified.
    
    Steps:
    1. Run nvidia-smi -L
    2. Run nvidia-smi
    3. Record GPU count, model, UUID, driver version and memory
    
    Pass criteria:
    - All expected GPUs are detected
    - Model matches expected (e.g., H200)
    - GPU count matches server configuration
    - No driver communication errors
    """
    result = TestResult(name="GPU Detection and Identification")
    start = time.time()
    details = []
    
    # Run nvidia-smi -L to list GPUs
    rc, stdout, stderr = run_command(["nvidia-smi", "-L"])
    
    if rc != 0:
        result.status = TestStatus.FAIL
        result.details = f"nvidia-smi -L failed: {stderr}"
        return result
    
    # Parse GPU list
    gpu_lines = [l for l in stdout.strip().split("\n") if l.startswith("GPU")]
    gpu_count = len(gpu_lines)
    
    details.append(f"Detected GPUs: {gpu_count}")
    for line in gpu_lines:
        details.append(f"  {line}")
    
    result.data["gpu_count"] = gpu_count
    result.data["gpu_list"] = gpu_lines
    
    # Check GPU count
    if gpu_count != config.expected_gpu_count:
        result.status = TestStatus.FAIL
        details.append(
            f"ERROR: Expected {config.expected_gpu_count} GPU(s), "
            f"found {gpu_count}"
        )
        result.details = "\n".join(details)
        return result
    
    # Get detailed GPU info
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        "--query-gpu=index,name,uuid,driver_version,memory.total",
        "--format=csv,noheader"
    ])
    
    if rc != 0:
        result.status = TestStatus.FAIL
        result.details = f"nvidia-smi query failed: {stderr}"
        return result
    
    # Parse and validate
    model_match = True
    for line in stdout.strip().split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            idx, name, uuid, driver, memory = parts[:5]
            details.append(f"GPU {idx}: {name}")
            details.append(f"  UUID: {uuid}")
            details.append(f"  Driver: {driver}")
            details.append(f"  Memory: {memory}")
            
            if config.expected_gpu_model not in name:
                model_match = False
                details.append(
                    f"  WARNING: Expected '{config.expected_gpu_model}' "
                    f"in model name"
                )
    
    result.data["driver_version"] = driver
    
    if not model_match:
        result.status = TestStatus.WARN
    else:
        result.status = TestStatus.PASS
    
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 2: Initial Health Status
# ============================================================

def test_health_status(config: TestConfig) -> TestResult:
    """
    Verify the initial health status of each GPU.
    
    Steps:
    1. Run nvidia-smi -q
    2. Review temperature, clocks, power, memory and error information
    3. Record any warnings
    
    Pass criteria:
    - All GPUs return health information successfully
    - No critical errors or abnormal hardware status
    """
    result = TestResult(name="Initial Health Status")
    start = time.time()
    details = []
    warnings = []
    
    query = (
        "index,name,temperature.gpu,temperature.memory,"
        "clocks.current.graphics,clocks.current.memory,"
        "power.draw,power.limit,"
        "memory.used,memory.total,"
        "ecc.errors.corrected.aggregate.total,"
        "ecc.errors.uncorrected.aggregate.total"
    )
    
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits"
    ])
    
    if rc != 0:
        result.status = TestStatus.FAIL
        result.details = f"nvidia-smi query failed: {stderr}"
        return result
    
    gpu_health = []
    
    for line in stdout.strip().split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 12:
            continue
        
        try:
            gpu_data = {
                "index": int(parts[0]),
                "name": parts[1],
                "temp_gpu": float(parts[2]) if parts[2] != "[N/A]" else None,
                "temp_mem": float(parts[3]) if parts[3] != "[N/A]" else None,
                "clock_graphics": int(parts[4]) if parts[4] != "[N/A]" else None,
                "clock_memory": int(parts[5]) if parts[5] != "[N/A]" else None,
                "power_draw": float(parts[6]) if parts[6] != "[N/A]" else None,
                "power_limit": float(parts[7]) if parts[7] != "[N/A]" else None,
                "mem_used": float(parts[8]) if parts[8] != "[N/A]" else None,
                "mem_total": float(parts[9]) if parts[9] != "[N/A]" else None,
                "ecc_corrected": int(parts[10]) if parts[10] != "[N/A]" else 0,
                "ecc_uncorrected": int(parts[11]) if parts[11] != "[N/A]" else 0,
            }
            gpu_health.append(gpu_data)
        except (ValueError, IndexError) as e:
            warnings.append(f"Failed to parse GPU data: {e}")
            continue
        
        details.append(f"GPU {gpu_data['index']}: {gpu_data['name']}")
        
        if gpu_data["temp_gpu"] is not None:
            details.append(f"  Temperature (GPU): {gpu_data['temp_gpu']}°C")
            if gpu_data["temp_gpu"] > config.temperature_limit_c:
                warnings.append(
                    f"GPU {gpu_data['index']}: Temperature "
                    f"{gpu_data['temp_gpu']}°C exceeds limit "
                    f"{config.temperature_limit_c}°C"
                )
        
        if gpu_data["temp_mem"] is not None:
            details.append(f"  Temperature (HBM): {gpu_data['temp_mem']}°C")
        
        if gpu_data["power_draw"] is not None:
            details.append(
                f"  Power: {gpu_data['power_draw']:.1f}W / "
                f"{gpu_data['power_limit']:.1f}W"
            )
        
        if gpu_data["mem_total"] is not None:
            details.append(
                f"  Memory: {gpu_data['mem_used']:.0f} MiB / "
                f"{gpu_data['mem_total']:.0f} MiB"
            )
        
        details.append(
            f"  ECC Corrected: {gpu_data['ecc_corrected']}, "
            f"Uncorrected: {gpu_data['ecc_uncorrected']}"
        )
        
        if gpu_data["ecc_uncorrected"] > 0:
            warnings.append(
                f"GPU {gpu_data['index']}: Has "
                f"{gpu_data['ecc_uncorrected']} uncorrected ECC errors"
            )
    
    result.data["gpu_health"] = gpu_health
    
    if warnings:
        result.status = TestStatus.WARN
        details.append("\nWarnings:")
        details.extend([f"  - {w}" for w in warnings])
    else:
        result.status = TestStatus.PASS
    
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 3: Connectivity and Topology
# ============================================================

def test_topology(config: TestConfig) -> TestResult:
    """
    Verify GPU connectivity and topology.
    
    Steps:
    1. Run nvidia-smi topo -m
    2. Run nvidia-smi nvlink --status
    3. Verify PCIe/NVLink connections against expected topology
    
    Pass criteria:
    - PCIe/NVLink topology matches expected hardware configuration
    - Expected links are active
    - No unexpected missing connections
    """
    result = TestResult(name="GPU Connectivity and Topology")
    start = time.time()
    details = []
    warnings = []
    
    # Get topology matrix
    rc, stdout, stderr = run_command(["nvidia-smi", "topo", "-m"])
    
    if rc != 0:
        result.status = TestStatus.FAIL
        result.details = f"nvidia-smi topo -m failed: {stderr}"
        return result
    
    details.append("GPU Topology Matrix:")
    for line in stdout.strip().split("\n")[:15]:  # Limit output
        details.append(f"  {line}")
    
    result.data["topology_matrix"] = stdout
    
    # Check NVLink status (if available)
    rc, stdout, stderr = run_command(["nvidia-smi", "nvlink", "--status"])
    
    if rc == 0 and stdout.strip():
        details.append("\nNVLink Status:")
        
        # Parse NVLink info
        nvlink_active = 0
        nvlink_inactive = 0
        
        for line in stdout.strip().split("\n"):
            if "Link" in line and ":" in line:
                details.append(f"  {line.strip()}")
                if "active" in line.lower():
                    nvlink_active += 1
                elif "inactive" in line.lower():
                    nvlink_inactive += 1
        
        result.data["nvlink_active"] = nvlink_active
        result.data["nvlink_inactive"] = nvlink_inactive
        
        if nvlink_inactive > 0:
            warnings.append(f"{nvlink_inactive} NVLink(s) inactive")
    else:
        details.append("\nNVLink: Not available or not applicable")
    
    # Check PCIe info
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        "--query-gpu=index,pcie.link.gen.current,pcie.link.width.current",
        "--format=csv,noheader"
    ])
    
    if rc == 0:
        details.append("\nPCIe Configuration:")
        for line in stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                details.append(
                    f"  GPU {parts[0]}: Gen{parts[1]} x{parts[2]}"
                )
    
    if warnings:
        result.status = TestStatus.WARN
        details.append("\nWarnings:")
        details.extend([f"  - {w}" for w in warnings])
    else:
        result.status = TestStatus.PASS
    
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 4: HBM Memory Allocation and Data Integrity
# ============================================================

def get_gpu_status() -> dict | None:
    """Get comprehensive GPU status from nvidia-smi."""
    query = (
        "memory.total,"
        "memory.used,"
        "memory.free,"
        "temperature.gpu,"
        "power.draw,"
        "power.limit,"
        "utilization.gpu,"
        "ecc.errors.corrected.aggregate.total,"
        "ecc.errors.uncorrected.aggregate.total"
    )
    
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits"
    ])
    
    if rc != 0:
        return None
    
    try:
        values = [x.strip() for x in stdout.strip().split(",")]
        return {
            "memory_total": float(values[0]) if values[0] != "[N/A]" else None,
            "memory_used": float(values[1]) if values[1] != "[N/A]" else None,
            "memory_free": float(values[2]) if values[2] != "[N/A]" else None,
            "temperature": float(values[3]) if values[3] != "[N/A]" else None,
            "power": float(values[4]) if values[4] != "[N/A]" else None,
            "power_limit": float(values[5]) if values[5] != "[N/A]" else None,
            "gpu_util": float(values[6]) if values[6] != "[N/A]" else None,
            "ecc_corrected": int(values[7]) if values[7] != "[N/A]" else 0,
            "ecc_uncorrected": int(values[8]) if values[8] != "[N/A]" else 0,
        }
    except (ValueError, IndexError):
        return None


def format_gpu_status(label: str, status: dict | None) -> list[str]:
    """Format GPU status for output."""
    lines = [f"\n{label}:"]
    
    if status is None:
        lines.append("  GPU status unavailable")
        return lines
    
    if status["memory_total"] is not None:
        lines.append(
            f"  HBM: {status['memory_used']:.0f} / "
            f"{status['memory_total']:.0f} MiB "
            f"({status['memory_free']:.0f} MiB free)"
        )
    
    if status["temperature"] is not None:
        lines.append(f"  Temperature: {status['temperature']:.1f}°C")
    
    if status["power"] is not None:
        lines.append(
            f"  Power: {status['power']:.1f}W / "
            f"{status['power_limit']:.1f}W"
        )
    
    if status["gpu_util"] is not None:
        lines.append(f"  GPU Utilization: {status['gpu_util']:.0f}%")
    
    lines.append(
        f"  ECC: Corrected={status['ecc_corrected']}, "
        f"Uncorrected={status['ecc_uncorrected']}"
    )
    
    return lines


def run_hbm_pattern_test(
    size_gib: float,
    passes: int,
    config: TestConfig
) -> tuple[bool, list[str], dict]:
    """
    Run HBM pattern test for a specific size.
    
    Returns:
        (passed, details_lines, data_dict)
    """
    details = []
    data = {
        "size_gib": size_gib,
        "passes": passes,
        "patterns_tested": 0,
        "patterns_passed": 0,
        "write_bandwidth_avg": 0.0,
        "read_bandwidth_avg": 0.0,
    }
    
    # Test patterns - use signed int32 equivalents to avoid overflow
    # PyTorch int32 is signed, so we convert hex values to their signed representation
    # 0xFFFFFFFF = -1, 0xAAAAAAAA = -1431655766, 0x55555555 = 1431655765
    patterns = {
        "ZERO": 0,
        "ONES": -1,  # 0xFFFFFFFF in signed int32
        "AA": -1431655766,  # 0xAAAAAAAA in signed int32
        "55": 0x55555555,  # Fits in signed int32
    }
    
    # Display values for output (original hex)
    pattern_display = {
        "ZERO": "0x00000000",
        "ONES": "0xFFFFFFFF",
        "AA": "0xAAAAAAAA",
        "55": "0x55555555",
    }
    
    size_bytes = int(size_gib * 1024 * 1024 * 1024)
    elements = size_bytes // 4
    
    # Check available memory
    free_mem, total_mem = torch.cuda.mem_get_info()
    available_gib = free_mem / (1024 ** 3)
    
    details.append(f"\n{'=' * 60}")
    details.append(f"HBM TEST: {size_gib:.1f} GiB × {passes} passes")
    details.append(f"{'=' * 60}")
    details.append(f"Requested: {size_gib:.2f} GiB")
    details.append(f"Available: {available_gib:.2f} GiB")
    
    # Safety check (1 GiB margin)
    if size_bytes > free_mem - (1 * 1024 ** 3):
        details.append(
            f"SKIP: Requested {size_gib:.1f} GiB exceeds available "
            f"{available_gib:.1f} GiB (need 1 GiB margin)"
        )
        return True, details, data  # Skip but don't fail
    
    # Get initial status
    initial_status = get_gpu_status()
    details.extend(format_gpu_status("Initial GPU Status", initial_status))
    
    initial_ecc = {
        "corrected": initial_status["ecc_corrected"] if initial_status else 0,
        "uncorrected": initial_status["ecc_uncorrected"] if initial_status else 0,
    }
    
    # Allocate memory
    details.append(f"\nAllocating {size_gib:.1f} GiB...")
    
    try:
        alloc_start = time.time()
        gpu_memory = torch.empty(elements, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        alloc_time = time.time() - alloc_start
        details.append(f"Allocation: PASS ({alloc_time:.2f}s)")
    except RuntimeError as e:
        details.append(f"Allocation: FAIL - {e}")
        return False, details, data
    
    # Status after allocation
    after_alloc_status = get_gpu_status()
    details.extend(format_gpu_status("Status After Allocation", after_alloc_status))
    
    # Pattern tests
    all_passed = True
    write_bandwidths = []
    read_bandwidths = []
    
    try:
        for test_pass in range(1, passes + 1):
            details.append(f"\n--- Pass {test_pass}/{passes} ---")
            
            for name, pattern in patterns.items():
                data["patterns_tested"] += 1
                
                # Write phase
                write_start = time.time()
                gpu_memory.fill_(pattern)
                torch.cuda.synchronize()
                write_time = time.time() - write_start
                
                write_bw = size_bytes / write_time / (1024 ** 4)  # TiB/s
                write_bandwidths.append(write_bw)
                
                # Read/verify phase - use chunked verification to avoid OOM
                # Don't create a full comparison tensor, verify in chunks
                read_start = time.time()
                errors = 0
                chunk_size = 256 * 1024 * 1024  # 256M elements = 1 GiB chunks
                
                for i in range(0, elements, chunk_size):
                    end_idx = min(i + chunk_size, elements)
                    chunk_errors = torch.count_nonzero(
                        gpu_memory[i:end_idx] != pattern
                    ).item()
                    errors += chunk_errors
                    if chunk_errors > 0:
                        break  # Early exit on error
                
                torch.cuda.synchronize()
                read_time = time.time() - read_start
                
                read_bw = size_bytes / read_time / (1024 ** 4)  # TiB/s
                read_bandwidths.append(read_bw)
                
                if errors == 0:
                    data["patterns_passed"] += 1
                    details.append(
                        f"  {name} ({pattern_display[name]}): PASS | "
                        f"Write: {write_bw:.2f} TiB/s | "
                        f"Read: {read_bw:.2f} TiB/s"
                    )
                else:
                    details.append(
                        f"  {name} ({pattern_display[name]}): FAIL | "
                        f"{errors:,} mismatched elements"
                    )
                    all_passed = False
            
            # Periodic temperature and status check
            if test_pass % 2 == 0 or passes == 1:
                # Check temperature - raises TemperatureExceeded if critical
                temp = monitor_temperature(config, f"pass {test_pass}/{passes}")
                
                mid_status = get_gpu_status()
                if mid_status and mid_status["temperature"]:
                    details.append(
                        f"  [Status: {mid_status['temperature']:.0f}°C, "
                        f"{mid_status['power']:.0f}W]"
                    )
                    
                    if mid_status["temperature"] > config.temperature_limit_c:
                        details.append(
                            f"  WARNING: Temperature {mid_status['temperature']:.0f}°C "
                            f"exceeds warning threshold {config.temperature_limit_c:.0f}°C"
                        )
    
    except TemperatureExceeded as e:
        details.append(f"\nCRITICAL: {e}")
        details.append("Test stopped due to overheating.")
        all_passed = False
        raise  # Re-raise to stop all tests
    
    except KeyboardInterrupt:
        details.append("\nTest interrupted by user")
        all_passed = False
    
    except Exception as e:
        details.append(f"\nPattern test error: {e}")
        all_passed = False
    
    finally:
        # Cleanup
        del gpu_memory
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        details.append("\nHBM memory released.")
    
    # Calculate average bandwidths
    if write_bandwidths:
        data["write_bandwidth_avg"] = sum(write_bandwidths) / len(write_bandwidths)
    if read_bandwidths:
        data["read_bandwidth_avg"] = sum(read_bandwidths) / len(read_bandwidths)
    
    # Bandwidth summary
    if write_bandwidths and read_bandwidths:
        details.append(
            f"\nBandwidth Summary:"
            f"\n  Write: {data['write_bandwidth_avg']:.2f} TiB/s (avg)"
            f"\n  Read:  {data['read_bandwidth_avg']:.2f} TiB/s (avg)"
        )
    
    # Final status
    time.sleep(1)  # Brief pause for GPU to stabilize
    final_status = get_gpu_status()
    details.extend(format_gpu_status("Final GPU Status", final_status))
    
    # ECC comparison
    final_ecc = {
        "corrected": final_status["ecc_corrected"] if final_status else 0,
        "uncorrected": final_status["ecc_uncorrected"] if final_status else 0,
    }
    
    ecc_delta_corrected = final_ecc["corrected"] - initial_ecc["corrected"]
    ecc_delta_uncorrected = final_ecc["uncorrected"] - initial_ecc["uncorrected"]
    
    data["ecc_delta_corrected"] = ecc_delta_corrected
    data["ecc_delta_uncorrected"] = ecc_delta_uncorrected
    
    details.append(
        f"\nECC Comparison:"
        f"\n  Corrected:   {initial_ecc['corrected']} → {final_ecc['corrected']} "
        f"(Δ {ecc_delta_corrected:+d})"
        f"\n  Uncorrected: {initial_ecc['uncorrected']} → {final_ecc['uncorrected']} "
        f"(Δ {ecc_delta_uncorrected:+d})"
    )
    
    if ecc_delta_uncorrected > 0:
        details.append("ERROR: New uncorrectable ECC errors detected!")
        all_passed = False
    
    if ecc_delta_corrected > 0:
        details.append("WARNING: New correctable ECC errors detected")
    
    # Coverage calculation
    total_coverage_bytes = size_gib * passes * len(patterns) * 2  # write + read
    details.append(
        f"\nCoverage: {size_gib:.0f} GiB × {passes} passes × "
        f"{len(patterns)} patterns = ~{total_coverage_bytes:.0f} GiB traffic"
    )
    
    return all_passed, details, data


def test_hbm_memory(config: TestConfig) -> TestResult:
    """
    Verify GPU HBM memory allocation and data integrity.
    
    Modes:
    - Standard: Single size test (--hbm-size, --hbm-passes)
    - Progressive: Tests 10 → 50 → 100 GiB incrementally (--hbm-progressive)
    - Endurance: 100 GiB × 10 passes = ~4 TB coverage (--hbm-endurance)
    
    Steps:
    1. Record initial memory and ECC status
    2. Allocate HBM memory region
    3. Write test patterns with timing
    4. Read back and verify with timing
    5. Monitor temperature/power during test
    6. Compare ECC errors before/after
    7. Release allocated memory
    
    Pass criteria:
    - Memory allocation succeeds
    - Written data matches data read back
    - No data corruption occurs
    - No new uncorrectable memory errors
    - Temperature stays within limits
    """
    result = TestResult(name="HBM Memory Allocation and Data Integrity")
    start = time.time()
    all_details = []
    all_data = {}
    
    if torch is None:
        result.status = TestStatus.SKIP
        result.details = "PyTorch not installed. Run: pip install torch"
        return result
    
    if not torch.cuda.is_available():
        result.status = TestStatus.SKIP
        result.details = "CUDA not available"
        return result
    
    # Display GPU info
    all_details.append(f"GPU: {torch.cuda.get_device_name(0)}")
    all_details.append(f"CUDA Version: {torch.version.cuda}")
    
    free_mem, total_mem = torch.cuda.mem_get_info()
    total_gib = total_mem / (1024**3)
    free_gib = free_mem / (1024**3)
    
    all_details.append(
        f"HBM: {total_gib:.2f} GiB total, "
        f"{free_gib:.2f} GiB free"
    )
    
    # Calculate max usable HBM (leave 5 GiB margin for CUDA runtime + safety)
    max_test_gib = free_gib - 5.0
    if max_test_gib < 5:
        result.status = TestStatus.SKIP
        result.details = f"Insufficient free HBM: {free_gib:.1f} GiB (need at least 10 GiB)"
        return result
    
    all_details.append(f"Max testable: {max_test_gib:.1f} GiB (with 5 GiB margin)")
    
    # Determine test mode with dynamic sizing based on available HBM
    if config.hbm_endurance:
        # Endurance mode: use ~70% of HBM × 10 passes
        endurance_size = min(100.0, max_test_gib * 0.7)
        endurance_size = max(10.0, int(endurance_size / 10) * 10)  # Round to 10 GiB
        test_sizes = [(endurance_size, 10)]
        coverage_tb = endurance_size * 10 * 4 / 1024  # patterns × size
        all_details.append(f"\nMode: ENDURANCE ({endurance_size:.0f} GiB × 10 passes)")
        all_details.append(f"Expected coverage: ~{coverage_tb:.1f} TB pattern write/read")
    
    elif config.hbm_progressive:
        # Progressive mode: build sizes based on available HBM
        # Target: 10% → 40% → 70% of max testable
        progressive_sizes = []
        
        # Small test (10% or 10 GiB minimum)
        small = max(10.0, min(max_test_gib * 0.1, 20.0))
        small = int(small / 5) * 5  # Round to 5 GiB
        progressive_sizes.append((small, 1))
        
        # Medium test (40% of max)
        medium = max_test_gib * 0.4
        medium = int(medium / 10) * 10  # Round to 10 GiB
        if medium > small:
            progressive_sizes.append((medium, 1))
        
        # Large test (70% of max)
        large = max_test_gib * 0.7
        large = int(large / 10) * 10  # Round to 10 GiB
        if large > medium:
            progressive_sizes.append((large, 1))
        
        test_sizes = progressive_sizes
        size_str = " → ".join(f"{s:.0f}" for s, _ in test_sizes)
        all_details.append(f"\nMode: PROGRESSIVE ({size_str} GiB)")
    
    else:
        # Standard mode: use config values, but cap to max testable
        test_size = min(config.hbm_test_size_gib, max_test_gib)
        if test_size < config.hbm_test_size_gib:
            all_details.append(
                f"\nNote: Requested {config.hbm_test_size_gib:.0f} GiB but only "
                f"{max_test_gib:.1f} GiB available. Using {test_size:.0f} GiB."
            )
        test_sizes = [(test_size, config.hbm_test_passes)]
        all_details.append(
            f"\nMode: STANDARD ({test_size:.0f} GiB × "
            f"{config.hbm_test_passes} passes)"
        )
    
    # Run tests
    overall_pass = True
    total_patterns_tested = 0
    total_patterns_passed = 0
    
    for size_gib, passes in test_sizes:
        passed, details, data = run_hbm_pattern_test(size_gib, passes, config)
        all_details.extend(details)
        all_data[f"{size_gib}g_{passes}p"] = data
        
        total_patterns_tested += data["patterns_tested"]
        total_patterns_passed += data["patterns_passed"]
        
        if not passed:
            overall_pass = False
            # In progressive mode, stop on failure
            if config.hbm_progressive:
                all_details.append(
                    f"\nProgressive test stopped: {size_gib:.0f} GiB failed"
                )
                break
    
    # Summary
    all_details.append(f"\n{'=' * 60}")
    all_details.append("HBM TEST SUMMARY")
    all_details.append(f"{'=' * 60}")
    all_details.append(
        f"Patterns: {total_patterns_passed}/{total_patterns_tested} passed"
    )
    
    # Aggregate bandwidth stats
    write_bws = [d.get("write_bandwidth_avg", 0) for d in all_data.values() if d.get("write_bandwidth_avg")]
    read_bws = [d.get("read_bandwidth_avg", 0) for d in all_data.values() if d.get("read_bandwidth_avg")]
    
    if write_bws:
        all_details.append(f"Avg Write Bandwidth: {sum(write_bws)/len(write_bws):.2f} TiB/s")
    if read_bws:
        all_details.append(f"Avg Read Bandwidth: {sum(read_bws)/len(read_bws):.2f} TiB/s")
    
    result.data = all_data
    result.data["patterns_tested"] = total_patterns_tested
    result.data["patterns_passed"] = total_patterns_passed
    
    result.status = TestStatus.PASS if overall_pass else TestStatus.FAIL
    result.details = "\n".join(all_details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 5: Basic Compute Functionality
# ============================================================

def test_compute(config: TestConfig) -> TestResult:
    """
    Verify basic GPU compute functionality and correctness.
    
    Steps:
    1. Run a basic CUDA vector addition workload
    2. Compare GPU result with expected result
    3. Run a matrix multiplication/GEMM workload
    4. Optionally execute FP32 and FP16/BF16 workloads
    
    Pass criteria:
    - CUDA workloads complete successfully
    - GPU results match expected results within tolerance
    - No CUDA or driver errors
    - Temperature stays within limits
    """
    result = TestResult(name="Basic Compute Functionality")
    start = time.time()
    details = []
    
    if torch is None:
        result.status = TestStatus.SKIP
        result.details = "PyTorch not installed"
        return result
    
    if not torch.cuda.is_available():
        result.status = TestStatus.SKIP
        result.details = "CUDA not available"
        return result
    
    all_passed = True
    
    # Initial temperature check
    temp, is_critical, temp_msg = check_temperature(config, "compute start")
    details.append(f"Initial {temp_msg}")
    if is_critical:
        raise TemperatureExceeded(temp, config.critical_temp_limit_c)
    
    # Test 1: Vector Addition (FP32)
    details.append("\nVector Addition (FP32, N=1M):")
    try:
        n = 1_000_000
        a = torch.rand(n, dtype=torch.float32, device="cuda")
        b = torch.rand(n, dtype=torch.float32, device="cuda")
        
        c_gpu = a + b
        torch.cuda.synchronize()
        
        # Verify on CPU
        c_cpu = a.cpu() + b.cpu()
        
        max_diff = torch.max(torch.abs(c_gpu.cpu() - c_cpu)).item()
        
        if max_diff < 1e-6:
            details.append(f"  PASS (max diff: {max_diff:.2e})")
        else:
            details.append(f"  FAIL (max diff: {max_diff:.2e})")
            all_passed = False
        
        del a, b, c_gpu, c_cpu
        torch.cuda.empty_cache()
    
    except TemperatureExceeded:
        raise
    except Exception as e:
        details.append(f"  FAIL: {e}")
        all_passed = False
    
    # Temperature check
    monitor_temperature(config, "after vector add")
    
    # Test 2: Matrix Multiplication (FP32)
    details.append("\nMatrix Multiplication (FP32, 2048x2048):")
    try:
        m, n, k = 2048, 2048, 2048
        a = torch.rand(m, k, dtype=torch.float32, device="cuda")
        b = torch.rand(k, n, dtype=torch.float32, device="cuda")
        
        start_mm = time.time()
        c_gpu = torch.mm(a, b)
        torch.cuda.synchronize()
        mm_time = time.time() - start_mm
        
        # Calculate TFLOPS
        flops = 2 * m * n * k
        tflops = flops / mm_time / 1e12
        
        # Verify sample - FP32 GEMM tolerance must account for
        # accumulated rounding errors over 2048 multiply-adds
        c_cpu = torch.mm(a.cpu(), b.cpu())
        max_diff = torch.max(torch.abs(c_gpu.cpu() - c_cpu)).item()
        
        # Relative error check - max_diff / max_value
        max_val = torch.max(torch.abs(c_cpu)).item()
        rel_error = max_diff / max_val if max_val > 0 else max_diff
        
        # FP32 tolerance: 1e-2 relative error is acceptable for large GEMM
        if rel_error < 1e-2:
            details.append(
                f"  PASS (max diff: {max_diff:.2e}, rel: {rel_error:.2e}, "
                f"{tflops:.2f} TFLOPS)"
            )
        else:
            details.append(f"  FAIL (max diff: {max_diff:.2e}, rel: {rel_error:.2e})")
            all_passed = False
        
        del a, b, c_gpu, c_cpu
        torch.cuda.empty_cache()
    
    except TemperatureExceeded:
        raise
    except Exception as e:
        details.append(f"  FAIL: {e}")
        all_passed = False
    
    # Temperature check
    temp = monitor_temperature(config, "after FP32 GEMM")
    details.append(f"  [Temperature: {temp}°C]" if temp else "")
    
    # Test 3: Matrix Multiplication (FP16)
    details.append("\nMatrix Multiplication (FP16, 4096x4096):")
    try:
        m, n, k = 4096, 4096, 4096
        a = torch.rand(m, k, dtype=torch.float16, device="cuda")
        b = torch.rand(k, n, dtype=torch.float16, device="cuda")
        
        start_mm = time.time()
        c_gpu = torch.mm(a, b)
        torch.cuda.synchronize()
        mm_time = time.time() - start_mm
        
        flops = 2 * m * n * k
        tflops = flops / mm_time / 1e12
        
        details.append(f"  PASS ({tflops:.2f} TFLOPS)")
        
        del a, b, c_gpu
        torch.cuda.empty_cache()
    
    except TemperatureExceeded:
        raise
    except Exception as e:
        details.append(f"  FAIL: {e}")
        all_passed = False
    
    # Temperature check
    temp = monitor_temperature(config, "after FP16 GEMM")
    details.append(f"  [Temperature: {temp}°C]" if temp else "")
    
    # Test 4: BF16 (if supported)
    details.append("\nMatrix Multiplication (BF16, 4096x4096):")
    try:
        if torch.cuda.is_bf16_supported():
            m, n, k = 4096, 4096, 4096
            a = torch.rand(m, k, dtype=torch.bfloat16, device="cuda")
            b = torch.rand(k, n, dtype=torch.bfloat16, device="cuda")
            
            start_mm = time.time()
            c_gpu = torch.mm(a, b)
            torch.cuda.synchronize()
            mm_time = time.time() - start_mm
            
            flops = 2 * m * n * k
            tflops = flops / mm_time / 1e12
            
            details.append(f"  PASS ({tflops:.2f} TFLOPS)")
            
            del a, b, c_gpu
            torch.cuda.empty_cache()
        else:
            details.append("  SKIP (BF16 not supported)")
    
    except TemperatureExceeded:
        raise
    except Exception as e:
        details.append(f"  FAIL: {e}")
        all_passed = False
    
    # Final temperature
    temp, _, temp_msg = check_temperature(config, "compute end")
    details.append(f"\nFinal {temp_msg}")
    
    result.status = TestStatus.PASS if all_passed else TestStatus.FAIL
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 6: ECC Status Monitoring
# ============================================================

def test_ecc_status(config: TestConfig) -> TestResult:
    """
    Verify ECC status before and after workload execution.
    
    Steps:
    1. Run nvidia-smi -q -d ECC
    2. Record correctable and uncorrectable ECC counts
    3. Run memory and/or compute workload
    4. Run nvidia-smi -q -d ECC again
    5. Compare pre-test and post-test values
    
    Pass criteria:
    - No new uncorrectable ECC errors observed
    - Correctable ECC changes evaluated per acceptance criteria
    """
    result = TestResult(name="ECC Status Monitoring")
    start = time.time()
    details = []
    
    # Get initial ECC status
    rc, stdout, stderr = run_command(["nvidia-smi", "-q", "-d", "ECC"])
    
    if rc != 0:
        result.status = TestStatus.FAIL
        result.details = f"nvidia-smi ECC query failed: {stderr}"
        return result
    
    # Parse ECC info
    def parse_ecc_output(output: str) -> dict:
        ecc_data = {
            "corrected_volatile": 0,
            "uncorrected_volatile": 0,
            "corrected_aggregate": 0,
            "uncorrected_aggregate": 0,
        }
        
        lines = output.split("\n")
        section = ""
        
        for line in lines:
            line = line.strip()
            if "Volatile" in line:
                section = "volatile"
            elif "Aggregate" in line:
                section = "aggregate"
            elif "Correctable" in line and ":" in line:
                try:
                    val = int(line.split(":")[-1].strip())
                    if section == "volatile":
                        ecc_data["corrected_volatile"] = val
                    else:
                        ecc_data["corrected_aggregate"] = val
                except ValueError:
                    pass
            elif "Uncorrectable" in line and ":" in line:
                try:
                    val = int(line.split(":")[-1].strip())
                    if section == "volatile":
                        ecc_data["uncorrected_volatile"] = val
                    else:
                        ecc_data["uncorrected_aggregate"] = val
                except ValueError:
                    pass
        
        return ecc_data
    
    initial_ecc = parse_ecc_output(stdout)
    
    details.append("Initial ECC Status:")
    details.append(
        f"  Volatile   - Corrected: {initial_ecc['corrected_volatile']}, "
        f"Uncorrected: {initial_ecc['uncorrected_volatile']}"
    )
    details.append(
        f"  Aggregate  - Corrected: {initial_ecc['corrected_aggregate']}, "
        f"Uncorrected: {initial_ecc['uncorrected_aggregate']}"
    )
    
    # Run a brief workload
    if torch is not None and torch.cuda.is_available():
        details.append("\nRunning brief memory/compute workload...")
        
        try:
            # Memory stress - use float32 to avoid int overflow issues
            size = min(
                int(1 * 1024 * 1024 * 1024 // 4),  # 1 GiB worth of elements
                torch.cuda.mem_get_info()[0] // 4 - 256 * 1024 * 1024
            )
            
            data = torch.empty(size, dtype=torch.float32, device="cuda")
            data.fill_(1.0)
            torch.cuda.synchronize()
            
            # Compute
            a = torch.rand(1024, 1024, device="cuda")
            for _ in range(10):
                a = torch.mm(a, a)
            torch.cuda.synchronize()
            
            del data, a
            torch.cuda.empty_cache()
            
            details.append("  Workload completed")
        
        except Exception as e:
            details.append(f"  Workload error: {e}")
    
    # Get final ECC status
    rc, stdout, stderr = run_command(["nvidia-smi", "-q", "-d", "ECC"])
    
    if rc != 0:
        result.status = TestStatus.WARN
        details.append(f"\nFailed to get final ECC status: {stderr}")
        result.details = "\n".join(details)
        return result
    
    final_ecc = parse_ecc_output(stdout)
    
    details.append("\nFinal ECC Status:")
    details.append(
        f"  Volatile   - Corrected: {final_ecc['corrected_volatile']}, "
        f"Uncorrected: {final_ecc['uncorrected_volatile']}"
    )
    details.append(
        f"  Aggregate  - Corrected: {final_ecc['corrected_aggregate']}, "
        f"Uncorrected: {final_ecc['uncorrected_aggregate']}"
    )
    
    # Calculate deltas
    delta_corrected = (
        final_ecc["corrected_aggregate"] -
        initial_ecc["corrected_aggregate"]
    )
    delta_uncorrected = (
        final_ecc["uncorrected_aggregate"] -
        initial_ecc["uncorrected_aggregate"]
    )
    
    details.append(f"\nDelta - Corrected: +{delta_corrected}, "
                   f"Uncorrected: +{delta_uncorrected}")
    
    result.data["delta_corrected"] = delta_corrected
    result.data["delta_uncorrected"] = delta_uncorrected
    
    if delta_uncorrected > 0:
        result.status = TestStatus.FAIL
        details.append("ERROR: New uncorrectable ECC errors detected!")
    elif delta_corrected > 0:
        result.status = TestStatus.WARN
        details.append("WARNING: New correctable ECC errors detected")
    else:
        result.status = TestStatus.PASS
    
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 7: Stability Under Sustained Load
# ============================================================

def test_stability(config: TestConfig) -> TestResult:
    """
    Verify GPU stability under sustained high utilization.
    
    Steps:
    1. Record baseline temperature, power, clocks, ECC and error status
    2. Run sustained high-load workload (configurable duration)
    3. Monitor utilization, temperature, power and clocks
    4. Check for failures, resets, Xid errors and ECC errors
    
    Pass criteria:
    - GPU remains stable throughout test
    - No crash, hang, unexpected reset or driver failure
    - Temperature and power remain within limits
    - No new critical/Xid or uncorrectable ECC errors
    """
    result = TestResult(name="Stability Under Sustained Load")
    start = time.time()
    details = []
    
    if torch is None:
        result.status = TestStatus.SKIP
        result.details = "PyTorch not installed"
        return result
    
    if not torch.cuda.is_available():
        result.status = TestStatus.SKIP
        result.details = "CUDA not available"
        return result
    
    duration_seconds = config.stress_duration_minutes * 60
    
    details.append(
        f"Running stress test for {config.stress_duration_minutes} minutes..."
    )
    details.append(
        f"Temperature limits: Warning={config.temperature_limit_c}°C, "
        f"Critical={config.critical_temp_limit_c}°C"
    )
    
    # Initial temperature check
    temp, is_critical, temp_msg = check_temperature(config, "stress start")
    details.append(f"Initial: {temp_msg}")
    if is_critical:
        raise TemperatureExceeded(temp, config.critical_temp_limit_c)
    
    # Get baseline status
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,ecc.errors.uncorrected.aggregate.total",
        "--format=csv,noheader,nounits"
    ])
    
    baseline = {"temp": 0, "power": 0, "ecc": 0}
    if rc == 0:
        parts = [p.strip() for p in stdout.strip().split(",")]
        if len(parts) >= 3:
            try:
                baseline["temp"] = float(parts[0])
                baseline["power"] = float(parts[1])
                baseline["ecc"] = int(parts[2])
            except ValueError:
                pass
    
    details.append(
        f"Baseline - Temp: {baseline['temp']}°C, "
        f"Power: {baseline['power']}W, "
        f"ECC Uncorrected: {baseline['ecc']}"
    )
    
    # Run stress workload
    max_temp = baseline["temp"]
    max_power = baseline["power"]
    max_util = 0
    errors_detected = False
    critical_temp_hit = False
    iteration = 0
    
    try:
        # Allocate GPU memory for stress
        free_mem = torch.cuda.mem_get_info()[0]
        alloc_size = int(free_mem * 0.8)  # Use 80% of free memory
        elements = alloc_size // 4
        
        stress_data = torch.empty(elements, dtype=torch.float32, device="cuda")
        
        # Matrices for compute stress
        m_size = 4096
        a = torch.rand(m_size, m_size, dtype=torch.float16, device="cuda")
        b = torch.rand(m_size, m_size, dtype=torch.float16, device="cuda")
        
        stress_start = time.time()
        last_check = stress_start
        
        while time.time() - stress_start < duration_seconds:
            # Compute stress
            c = torch.mm(a, b)
            torch.cuda.synchronize()
            
            # Memory stress
            stress_data.fill_(iteration % 256)
            torch.cuda.synchronize()
            
            iteration += 1
            
            # Monitor every ~5 seconds
            current_time = time.time()
            if current_time - last_check >= 5:
                last_check = current_time
                
                # Get temperature and check critical limit
                temp = get_gpu_temperature()
                
                if temp is not None:
                    max_temp = max(max_temp, temp)
                    
                    # CRITICAL: Stop if temperature exceeds 90°C
                    if temp >= config.critical_temp_limit_c:
                        critical_temp_hit = True
                        details.append(
                            f"\n  CRITICAL: Temperature {temp}°C exceeds "
                            f"critical limit {config.critical_temp_limit_c}°C!"
                        )
                        details.append("  Test stopped to prevent hardware damage.")
                        break
                    
                    # Warning threshold
                    if temp > config.temperature_limit_c:
                        errors_detected = True
                
                # Get power and utilization
                rc, stdout, stderr = run_command([
                    "nvidia-smi",
                    "--query-gpu=power.draw,utilization.gpu",
                    "--format=csv,noheader,nounits"
                ])
                
                power = 0
                util = 0
                if rc == 0:
                    try:
                        parts = [p.strip() for p in stdout.strip().split(",")]
                        if len(parts) >= 1:
                            power = float(parts[0])
                            max_power = max(max_power, power)
                        if len(parts) >= 2:
                            util = float(parts[1])
                            max_util = max(max_util, util)
                    except ValueError:
                        pass
                
                elapsed = current_time - stress_start
                remaining = duration_seconds - elapsed
                
                temp_color = "\033[92m"  # Green
                if temp and temp > config.temperature_limit_c:
                    temp_color = "\033[93m"  # Yellow
                if temp and temp > config.critical_temp_limit_c - 5:
                    temp_color = "\033[91m"  # Red
                
                # Color utilization based on level
                util_color = "\033[92m"  # Green for high utilization (good for stress test)
                if util < 50:
                    util_color = "\033[93m"  # Yellow for low utilization
                if util < 20:
                    util_color = "\033[91m"  # Red for very low utilization
                
                print(
                    f"\r  Progress: {elapsed:.0f}s / {duration_seconds}s | "
                    f"Temp: {temp_color}{temp}°C\033[0m | "
                    f"Power: {power:.0f}W | "
                    f"Util: {util_color}{util:.0f}%\033[0m | "
                    f"Remaining: {remaining:.0f}s    ",
                    end="",
                    flush=True
                )
        
        print()  # New line after progress
        
        del stress_data, a, b, c
        torch.cuda.empty_cache()
    
    except TemperatureExceeded as e:
        details.append(f"\n  CRITICAL: {e}")
        raise  # Re-raise to stop all tests
    
    except KeyboardInterrupt:
        details.append("\n  Test interrupted by user")
        errors_detected = True
    
    except Exception as e:
        details.append(f"\n  Error during stress test: {e}")
        errors_detected = True
    
    # Get final status
    rc, stdout, stderr = run_command([
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,ecc.errors.uncorrected.aggregate.total",
        "--format=csv,noheader,nounits"
    ])
    
    final = {"temp": 0, "power": 0, "ecc": 0}
    if rc == 0:
        parts = [p.strip() for p in stdout.strip().split(",")]
        if len(parts) >= 3:
            try:
                final["temp"] = float(parts[0])
                final["power"] = float(parts[1])
                final["ecc"] = int(parts[2])
            except ValueError:
                pass
    
    ecc_delta = final["ecc"] - baseline["ecc"]
    
    details.append(
        f"\nResults:"
        f"\n  Max Temperature: {max_temp}°C"
        f"\n  Max Power: {max_power}W"
        f"\n  Max Utilization: {max_util:.0f}%"
        f"\n  ECC Delta: +{ecc_delta}"
        f"\n  Iterations: {iteration}"
    )
    
    result.data["max_temp"] = max_temp
    result.data["max_power"] = max_power
    result.data["max_util"] = max_util
    result.data["ecc_delta"] = ecc_delta
    result.data["iterations"] = iteration
    
    if ecc_delta > 0:
        errors_detected = True
        details.append("ERROR: New uncorrectable ECC errors during stress!")
    
    if max_temp > config.temperature_limit_c:
        errors_detected = True
        details.append(
            f"WARNING: Max temperature {max_temp}°C exceeded "
            f"warning threshold {config.temperature_limit_c}°C"
        )
    
    # If critical temp was hit, raise to stop all tests
    if critical_temp_hit:
        result.status = TestStatus.CRITICAL
        result.details = "\n".join(details)
        result.duration = time.time() - start
        raise TemperatureExceeded(max_temp, config.critical_temp_limit_c)
    
    result.status = TestStatus.FAIL if errors_detected else TestStatus.PASS
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 8: Multi-GPU Communication
# ============================================================

def test_multi_gpu(config: TestConfig) -> TestResult:
    """
    Verify communication and workload operation across multiple GPUs.
    
    Steps:
    1. Run nvidia-smi topo -m
    2. Verify all GPUs are visible
    3. Run inter-GPU communication or collective workload
    4. Monitor GPU utilization and errors
    5. Check NVLink status after completion
    
    Pass criteria:
    - All GPUs participate successfully
    - Inter-GPU communication completes without errors
    - Expected NVLink paths remain operational
    - No GPU/Xid errors reported
    """
    result = TestResult(name="Multi-GPU Communication")
    start = time.time()
    details = []
    
    if torch is None:
        result.status = TestStatus.SKIP
        result.details = "PyTorch not installed"
        return result
    
    if not torch.cuda.is_available():
        result.status = TestStatus.SKIP
        result.details = "CUDA not available"
        return result
    
    gpu_count = torch.cuda.device_count()
    
    if gpu_count < 2:
        result.status = TestStatus.SKIP
        result.details = f"Single GPU detected ({gpu_count}). Multi-GPU test requires 2+ GPUs."
        return result
    
    details.append(f"Detected {gpu_count} GPUs")
    details.append(
        f"Temperature limits: Warning={config.temperature_limit_c}°C, "
        f"Critical={config.critical_temp_limit_c}°C"
    )
    
    # Initial temperature check for all GPUs
    for gpu_id in range(gpu_count):
        try:
            rc, stdout, _ = run_command([
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
                f"-i={gpu_id}"
            ])
            if rc == 0:
                temp = float(stdout.strip())
                if temp >= config.critical_temp_limit_c:
                    raise TemperatureExceeded(temp, config.critical_temp_limit_c)
                details.append(f"  GPU {gpu_id}: {temp}°C")
        except (ValueError, TemperatureExceeded):
            raise
        except Exception:
            pass
    
    # List all GPUs
    for i in range(gpu_count):
        name = torch.cuda.get_device_name(i)
        details.append(f"  GPU {i}: {name}")
    
    all_passed = True
    
    # Test peer-to-peer access
    details.append("\nPeer-to-Peer Access Matrix:")
    p2p_matrix = []
    
    for src in range(gpu_count):
        row = []
        for dst in range(gpu_count):
            if src == dst:
                row.append("-")
            else:
                can_access = torch.cuda.can_device_access_peer(src, dst)
                row.append("Y" if can_access else "N")
        p2p_matrix.append(row)
        details.append(f"  GPU {src}: {' '.join(row)}")
    
    # Test data transfer between GPUs
    details.append("\nInter-GPU Data Transfer Test:")
    
    try:
        size = 100 * 1024 * 1024 // 4  # 100 MB
        
        for src in range(gpu_count):
            for dst in range(gpu_count):
                if src == dst:
                    continue
                
                # Check temperature before each transfer
                monitor_temperature(config, f"GPU{src}->GPU{dst} transfer")
                
                # Create tensor on source GPU
                with torch.cuda.device(src):
                    data_src = torch.rand(size, dtype=torch.float32, device=f"cuda:{src}")
                
                # Transfer to destination GPU
                start_transfer = time.time()
                data_dst = data_src.to(f"cuda:{dst}")
                torch.cuda.synchronize()
                transfer_time = time.time() - start_transfer
                
                # Verify
                data_back = data_dst.to(f"cuda:{src}")
                torch.cuda.synchronize()
                
                match = torch.allclose(data_src, data_back)
                bandwidth = (size * 4) / transfer_time / (1024 ** 3)
                
                if match:
                    details.append(
                        f"  GPU {src} -> GPU {dst}: "
                        f"PASS ({bandwidth:.2f} GB/s)"
                    )
                else:
                    details.append(f"  GPU {src} -> GPU {dst}: FAIL (data mismatch)")
                    all_passed = False
                
                del data_src, data_dst, data_back
        
        torch.cuda.empty_cache()
    
    except TemperatureExceeded:
        raise  # Re-raise to stop all tests
    
    except Exception as e:
        details.append(f"  Transfer test failed: {e}")
        all_passed = False
    
    # Simple multi-GPU workload
    details.append("\nMulti-GPU Compute Test:")
    
    try:
        results = []
        
        for i in range(gpu_count):
            # Check temperature before compute on each GPU
            monitor_temperature(config, f"GPU{i} compute")
            
            with torch.cuda.device(i):
                a = torch.rand(2048, 2048, device=f"cuda:{i}")
                b = torch.rand(2048, 2048, device=f"cuda:{i}")
                c = torch.mm(a, b)
                torch.cuda.synchronize()
                results.append(c.sum().item())
                del a, b, c
        
        torch.cuda.empty_cache()
        details.append(f"  All {gpu_count} GPUs computed successfully")
    
    except TemperatureExceeded:
        raise  # Re-raise to stop all tests
    
    except Exception as e:
        details.append(f"  Multi-GPU compute failed: {e}")
        all_passed = False
    
    result.status = TestStatus.PASS if all_passed else TestStatus.FAIL
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test 9: HBM Bandwidth Benchmark
# ============================================================

# Theoretical peak bandwidth by GPU model (in TiB/s)
HBM_THEORETICAL_PEAK = {
    "H200": 4.8,      # HBM3e
    "H100 SXM": 3.35, # HBM3
    "H100 PCIe": 2.0, # HBM3
    "H100": 3.35,     # Default to SXM
    "A100 SXM": 2.0,  # HBM2e
    "A100 PCIe": 1.55,# HBM2e
    "A100": 2.0,      # Default to SXM
    "L40": 0.864,     # GDDR6
    "L4": 0.3,        # GDDR6
}

def get_theoretical_peak_bandwidth(gpu_name: str) -> float:
    """Get theoretical peak bandwidth for a GPU model."""
    gpu_upper = gpu_name.upper()
    for model, bw in HBM_THEORETICAL_PEAK.items():
        if model.upper() in gpu_upper:
            return bw
    # Default fallback
    return 3.0


def test_hbm_bandwidth(config: TestConfig) -> TestResult:
    """
    Measure raw HBM memory bandwidth and compare against theoretical peak.
    
    Steps:
    1. Allocate two large buffers (each ~40% of HBM)
    2. Measure write bandwidth using tensor.fill_() or tensor.copy_()
    3. Measure read bandwidth using tensor.clone()
    4. Measure copy bandwidth (device-to-device)
    5. Compare against theoretical peak for GPU model
    
    Pass criteria:
    - Write bandwidth >= 70% of theoretical peak
    - Read bandwidth >= 70% of theoretical peak
    - No CUDA errors during benchmark
    """
    result = TestResult(name="HBM Bandwidth Benchmark")
    start = time.time()
    details = []
    
    if torch is None:
        result.status = TestStatus.SKIP
        result.details = "PyTorch not installed"
        return result
    
    if not torch.cuda.is_available():
        result.status = TestStatus.SKIP
        result.details = "CUDA not available"
        return result
    
    # GPU info
    gpu_name = torch.cuda.get_device_name(0)
    details.append(f"GPU: {gpu_name}")
    details.append(f"CUDA Version: {torch.version.cuda}")
    
    free_mem, total_mem = torch.cuda.mem_get_info()
    total_gib = total_mem / (1024**3)
    free_gib = free_mem / (1024**3)
    details.append(f"HBM: {total_gib:.1f} GiB total, {free_gib:.1f} GiB free")
    
    # Get theoretical peak
    theoretical_peak = get_theoretical_peak_bandwidth(gpu_name)
    details.append(f"Theoretical Peak: {theoretical_peak:.2f} TiB/s")
    
    # Minimum acceptable percentage of theoretical peak
    min_threshold_pct = 70.0
    details.append(f"Pass Threshold: {min_threshold_pct:.0f}% of peak")
    
    # Calculate buffer size (use 40% of free memory for each buffer)
    buffer_size_bytes = int(free_mem * 0.4)
    buffer_size_gib = buffer_size_bytes / (1024**3)
    num_elements = buffer_size_bytes // 4  # float32 = 4 bytes
    
    details.append(f"\nBuffer Size: {buffer_size_gib:.1f} GiB")
    
    # Number of iterations for timing
    warmup_iterations = 3
    measure_iterations = 10
    
    all_passed = True
    bandwidths = {}
    
    try:
        # Allocate buffers
        details.append("\nAllocating buffers...")
        buf_a = torch.empty(num_elements, dtype=torch.float32, device="cuda")
        buf_b = torch.empty(num_elements, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        details.append("  Allocation: OK")
        
        # ============================================================
        # Write Bandwidth Test (using fill_)
        # ============================================================
        details.append("\nWrite Bandwidth Test:")
        
        # Warmup
        for _ in range(warmup_iterations):
            buf_a.fill_(1.0)
            torch.cuda.synchronize()
        
        # Measure
        torch.cuda.synchronize()
        write_start = time.perf_counter()
        for _ in range(measure_iterations):
            buf_a.fill_(1.0)
            torch.cuda.synchronize()
        write_end = time.perf_counter()
        
        write_time = (write_end - write_start) / measure_iterations
        write_bandwidth_tib = (buffer_size_bytes / (1024**4)) / write_time
        write_pct = (write_bandwidth_tib / theoretical_peak) * 100
        bandwidths["write"] = write_bandwidth_tib
        
        write_status = "PASS" if write_pct >= min_threshold_pct else "FAIL"
        if write_pct < min_threshold_pct:
            all_passed = False
        
        details.append(f"  Bandwidth: {write_bandwidth_tib:.2f} TiB/s ({write_pct:.1f}% of peak) [{write_status}]")
        
        # ============================================================
        # Read Bandwidth Test (using clone)
        # ============================================================
        details.append("\nRead Bandwidth Test:")
        
        # Warmup
        for _ in range(warmup_iterations):
            buf_b = buf_a.clone()
            torch.cuda.synchronize()
        
        # Measure
        torch.cuda.synchronize()
        read_start = time.perf_counter()
        for _ in range(measure_iterations):
            buf_b = buf_a.clone()
            torch.cuda.synchronize()
        read_end = time.perf_counter()
        
        read_time = (read_end - read_start) / measure_iterations
        # clone() involves both read and write, so effective read BW is half
        # But we report the full operation bandwidth
        read_bandwidth_tib = (buffer_size_bytes / (1024**4)) / read_time
        read_pct = (read_bandwidth_tib / theoretical_peak) * 100
        bandwidths["read"] = read_bandwidth_tib
        
        read_status = "PASS" if read_pct >= min_threshold_pct else "FAIL"
        if read_pct < min_threshold_pct:
            all_passed = False
        
        details.append(f"  Bandwidth: {read_bandwidth_tib:.2f} TiB/s ({read_pct:.1f}% of peak) [{read_status}]")
        
        # ============================================================
        # Copy Bandwidth Test (device-to-device)
        # ============================================================
        details.append("\nCopy Bandwidth Test (D2D):")
        
        # Warmup
        for _ in range(warmup_iterations):
            buf_b.copy_(buf_a)
            torch.cuda.synchronize()
        
        # Measure
        torch.cuda.synchronize()
        copy_start = time.perf_counter()
        for _ in range(measure_iterations):
            buf_b.copy_(buf_a)
            torch.cuda.synchronize()
        copy_end = time.perf_counter()
        
        copy_time = (copy_end - copy_start) / measure_iterations
        # copy_ involves read from src + write to dst
        copy_bandwidth_tib = (buffer_size_bytes / (1024**4)) / copy_time
        copy_pct = (copy_bandwidth_tib / theoretical_peak) * 100
        bandwidths["copy"] = copy_bandwidth_tib
        
        details.append(f"  Bandwidth: {copy_bandwidth_tib:.2f} TiB/s ({copy_pct:.1f}% of peak)")
        
        # Cleanup
        del buf_a, buf_b
        torch.cuda.empty_cache()
        
        # ============================================================
        # Summary
        # ============================================================
        details.append("\n" + "=" * 50)
        details.append("BANDWIDTH SUMMARY")
        details.append("=" * 50)
        details.append(f"  Write:  {bandwidths['write']:.2f} TiB/s ({(bandwidths['write']/theoretical_peak)*100:.1f}%)")
        details.append(f"  Read:   {bandwidths['read']:.2f} TiB/s ({(bandwidths['read']/theoretical_peak)*100:.1f}%)")
        details.append(f"  Copy:   {bandwidths['copy']:.2f} TiB/s ({(bandwidths['copy']/theoretical_peak)*100:.1f}%)")
        details.append(f"  Peak:   {theoretical_peak:.2f} TiB/s (theoretical)")
        
        # Store data for HTML report
        result.data["write_bandwidth"] = bandwidths["write"]
        result.data["read_bandwidth"] = bandwidths["read"]
        result.data["copy_bandwidth"] = bandwidths["copy"]
        result.data["theoretical_peak"] = theoretical_peak
        result.data["write_pct"] = (bandwidths["write"] / theoretical_peak) * 100
        result.data["read_pct"] = (bandwidths["read"] / theoretical_peak) * 100
        
    except TemperatureExceeded:
        raise
    
    except Exception as e:
        details.append(f"\nError during bandwidth test: {e}")
        all_passed = False
    
    result.status = TestStatus.PASS if all_passed else TestStatus.FAIL
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result


# ============================================================
# Test Runner
# ============================================================

def run_all_tests(config: TestConfig, selected_tests: list[int] = None):
    """
    Run all or selected tests and return results.
    
    - Each test runs with setup/teardown
    - Normal test failures: continue to next test
    - Critical system errors: stop all testing immediately
    
    Returns:
        tuple: (exit_code, results, start_time, end_time, critical_error_message)
    """
    
    start_time = datetime.now()
    
    all_tests = [
        (1, "GPU Detection", test_gpu_detection),
        (2, "Health Status", test_health_status),
        (3, "Topology", test_topology),
        (4, "HBM Memory", test_hbm_memory),
        (5, "Compute", test_compute),
        (6, "ECC Status", test_ecc_status),
        (7, "Stability", test_stability),
        (8, "Multi-GPU", test_multi_gpu),
        (9, "HBM Bandwidth", test_hbm_bandwidth),
    ]
    
    if selected_tests:
        tests = [(i, n, f) for i, n, f in all_tests if i in selected_tests]
    else:
        tests = all_tests
    
    results = []
    critical_error_occurred = False
    critical_error_message = ""
    
    print_header("NVIDIA GPU VALIDATION TEST SUITE")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Tests to run: {len(tests)}")
    print(f"Temperature limits: Warning={config.temperature_limit_c}°C, Critical={config.critical_temp_limit_c}°C")
    print(f"Stress test duration: {config.stress_duration_minutes} minutes ({config.stress_duration_minutes * 60} seconds)")
    
    # Initial system health check
    print("\nPerforming initial system health check...")
    try:
        is_healthy, error = check_system_health()
        if is_healthy:
            print("  System health: OK")
        else:
            print(f"  System health: WARNING - {error}")
        
        # Initial temperature check
        temp, is_critical, temp_msg = check_temperature(config, "initial")
        print(f"  {temp_msg}")
        if is_critical:
            print("\nAborting test suite due to critical temperature.")
            end_time = datetime.now()
            return (1, results, start_time, end_time, temp_msg)
            
    except CriticalError as e:
        print(f"  System health: CRITICAL - {e}")
        print("\nAborting test suite due to critical system error.")
        end_time = datetime.now()
        return (1, results, start_time, end_time, str(e))
    
    # Run tests
    for test_id, test_name, test_func in tests:
        print_header(f"Test {test_id}: {test_name}", char="-")
        
        # Pre-test temperature check
        temp, is_critical, temp_msg = check_temperature(config, "pre-test")
        if is_critical:
            critical_error_occurred = True
            critical_error_message = temp_msg
            
            result = TestResult(
                name=test_name,
                status=TestStatus.CRITICAL,
                details=f"CRITICAL: {temp_msg}\n\nTest suite halted due to overheating."
            )
            results.append(result)
            print_result(result)
            
            print()
            print("\033[91m" + "=" * 70 + "\033[0m")
            print("\033[91mCRITICAL TEMPERATURE - STOPPING ALL TESTS\033[0m")
            print("\033[91m" + "=" * 70 + "\033[0m")
            print(f"\nGPU temperature: {temp}°C (limit: {config.critical_temp_limit_c}°C)")
            print("Allow GPU to cool down before running tests again.")
            break
        
        try:
            # Run test with setup and teardown
            result = run_test_with_setup_teardown(
                test_func,
                config,
                setup_func=default_setup,
                teardown_func=default_teardown
            )
        
        except TemperatureExceeded as e:
            # Temperature exceeded - stop all testing
            critical_error_occurred = True
            critical_error_message = str(e)
            
            result = TestResult(
                name=test_name,
                status=TestStatus.CRITICAL,
                details=f"CRITICAL: {e}\n\nTest suite halted due to overheating."
            )
            results.append(result)
            print_result(result)
            
            print()
            print("\033[91m" + "=" * 70 + "\033[0m")
            print("\033[91mCRITICAL TEMPERATURE - STOPPING ALL TESTS\033[0m")
            print("\033[91m" + "=" * 70 + "\033[0m")
            print(f"\nGPU temperature: {e.temperature}°C (limit: {e.limit}°C)")
            print("Allow GPU to cool down before running tests again.")
            break
            
        except CriticalError as e:
            # Critical error - stop all testing
            critical_error_occurred = True
            critical_error_message = str(e)
            
            result = TestResult(
                name=test_name,
                status=TestStatus.CRITICAL,
                details=f"CRITICAL ERROR: {e}\n\nTest suite halted."
            )
            results.append(result)
            print_result(result)
            
            print()
            print("\033[91m" + "=" * 70 + "\033[0m")
            print("\033[91mCRITICAL SYSTEM ERROR - STOPPING ALL TESTS\033[0m")
            print("\033[91m" + "=" * 70 + "\033[0m")
            print(f"\nReason: {critical_error_message}")
            print("\nRemaining tests will not be executed.")
            break
        
        except KeyboardInterrupt:
            result = TestResult(
                name=test_name,
                status=TestStatus.FAIL,
                details="Test interrupted by user (Ctrl+C)"
            )
            results.append(result)
            print_result(result)
            
            print("\n\033[93mTest suite interrupted by user.\033[0m")
            break
        
        except Exception as e:
            # Non-critical error - log and continue
            result = TestResult(
                name=test_name,
                status=TestStatus.FAIL,
                details=f"Unexpected error: {e}"
            )
        
        results.append(result)
        print_result(result)
        
        # Post-test health check (non-blocking)
        if config.verbose:
            try:
                is_healthy, _ = check_system_health()
                if not is_healthy:
                    print("  Post-test health check: WARNING")
            except CriticalError as e:
                critical_error_occurred = True
                critical_error_message = str(e)
                print(f"\n\033[91mCritical error detected after test: {e}\033[0m")
                print("Stopping remaining tests.")
                break
    
    # Mark remaining tests as not run if we stopped early
    executed_count = len(results)
    for test_id, test_name, test_func in tests[executed_count:]:
        results.append(TestResult(
            name=test_name,
            status=TestStatus.NOT_RUN,
            details="Test not executed due to early termination"
        ))
    
    # Summary
    print_header("TEST SUMMARY")
    
    passed = sum(1 for r in results if r.status == TestStatus.PASS)
    failed = sum(1 for r in results if r.status == TestStatus.FAIL)
    warned = sum(1 for r in results if r.status == TestStatus.WARN)
    skipped = sum(1 for r in results if r.status == TestStatus.SKIP)
    critical = sum(1 for r in results if r.status == TestStatus.CRITICAL)
    not_run = sum(1 for r in results if r.status == TestStatus.NOT_RUN)
    
    print(f"Total: {len(results)}")
    print(f"  PASS:     {passed}")
    print(f"  FAIL:     {failed}")
    print(f"  WARN:     {warned}")
    print(f"  SKIP:     {skipped}")
    print(f"  CRITICAL: {critical}")
    print(f"  NOT RUN:  {not_run}")
    
    # Print GPU metrics summary
    peak_temp = None
    peak_power = None
    peak_util = None
    peak_mem = None
    
    for result in results:
        if result.metrics_peak:
            if result.metrics_peak.temperature_c is not None:
                peak_temp = max(filter(None, [peak_temp, result.metrics_peak.temperature_c]), default=None)
            if result.metrics_peak.power_w is not None:
                peak_power = max(filter(None, [peak_power, result.metrics_peak.power_w]), default=None)
            if result.metrics_peak.utilization_pct is not None:
                peak_util = max(filter(None, [peak_util, result.metrics_peak.utilization_pct]), default=None)
            if result.metrics_peak.memory_used_gib is not None:
                peak_mem = max(filter(None, [peak_mem, result.metrics_peak.memory_used_gib]), default=None)
    
    if any([peak_temp, peak_power, peak_util, peak_mem]):
        print()
        print("GPU Metrics (Peak):")
        if peak_temp is not None:
            temp_color = "\033[92m"  # Green
            if peak_temp > 75:
                temp_color = "\033[93m"  # Yellow
            if peak_temp > 83:
                temp_color = "\033[91m"  # Red
            print(f"  Temperature: {temp_color}{peak_temp:.0f}°C\033[0m")
        if peak_power is not None:
            print(f"  Power:       {peak_power:.0f}W")
        if peak_util is not None:
            print(f"  Utilization: {peak_util:.0f}%")
        if peak_mem is not None:
            print(f"  Memory:      {peak_mem:.1f} GiB")
    
    print()
    for result in results:
        status_str = result.status.value.ljust(8)
        setup_status = "" if result.setup_passed else " [setup failed]"
        teardown_status = "" if result.teardown_passed else " [teardown failed]"
        print(f"  [{status_str}] {result.name}{setup_status}{teardown_status}")
    
    end_time = datetime.now()
    
    print()
    if critical > 0:
        print("\033[91mOVERALL: CRITICAL FAILURE\033[0m")
        print(f"Critical error: {critical_error_message}")
        return (2, results, start_time, end_time, critical_error_message)
    elif failed > 0:
        print("OVERALL: FAIL")
        return (1, results, start_time, end_time, None)
    elif warned > 0:
        print("OVERALL: PASS (with warnings)")
        return (0, results, start_time, end_time, None)
    else:
        print("OVERALL: PASS")
        return (0, results, start_time, end_time, None)


# ============================================================
# HTML Report Generation
# ============================================================

def generate_html_report(
    results: list,
    config: TestConfig,
    output_file: str,
    start_time: datetime,
    end_time: datetime,
    critical_error: str = None
):
    """Generate an HTML report of test results."""
    
    # Count statuses
    passed = sum(1 for r in results if r.status == TestStatus.PASS)
    failed = sum(1 for r in results if r.status == TestStatus.FAIL)
    warned = sum(1 for r in results if r.status == TestStatus.WARN)
    skipped = sum(1 for r in results if r.status == TestStatus.SKIP)
    critical = sum(1 for r in results if r.status == TestStatus.CRITICAL)
    not_run = sum(1 for r in results if r.status == TestStatus.NOT_RUN)
    
    total_duration = (end_time - start_time).total_seconds()
    
    # Determine overall status
    if critical > 0:
        overall_status = "CRITICAL"
        overall_color = "#dc3545"
    elif failed > 0:
        overall_status = "FAIL"
        overall_color = "#dc3545"
    elif warned > 0:
        overall_status = "PASS (with warnings)"
        overall_color = "#ffc107"
    else:
        overall_status = "PASS"
        overall_color = "#28a745"
    
    # Status colors
    status_colors = {
        TestStatus.PASS: "#28a745",
        TestStatus.FAIL: "#dc3545",
        TestStatus.WARN: "#ffc107",
        TestStatus.SKIP: "#6c757d",
        TestStatus.CRITICAL: "#dc3545",
        TestStatus.NOT_RUN: "#6c757d",
    }
    
    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GPU Validation Report - {start_time.strftime('%Y-%m-%d %H:%M')}</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .header h1 {{
            font-size: 2em;
            margin-bottom: 10px;
        }}
        .header .subtitle {{
            opacity: 0.8;
            font-size: 1.1em;
        }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }}
        .summary-card {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .summary-card h3 {{
            font-size: 0.9em;
            color: #666;
            text-transform: uppercase;
            margin-bottom: 5px;
        }}
        .summary-card .value {{
            font-size: 2em;
            font-weight: bold;
        }}
        .overall-status {{
            background: white;
            border-radius: 10px;
            padding: 25px;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            border-left: 5px solid {overall_color};
        }}
        .overall-status h2 {{
            color: {overall_color};
            font-size: 1.5em;
        }}
        .config-section {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .config-section h2 {{
            margin-bottom: 15px;
            color: #333;
        }}
        .config-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 10px;
        }}
        .config-item {{
            padding: 10px;
            background: #f8f9fa;
            border-radius: 5px;
        }}
        .config-item label {{
            font-size: 0.8em;
            color: #666;
            display: block;
        }}
        .config-item span {{
            font-weight: 600;
        }}
        .results-section {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .results-section h2 {{
            margin-bottom: 20px;
        }}
        .test-result {{
            border: 1px solid #e9ecef;
            border-radius: 8px;
            margin-bottom: 15px;
            overflow: hidden;
        }}
        .test-header {{
            padding: 15px 20px;
            background: #f8f9fa;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
        }}
        .test-header:hover {{
            background: #e9ecef;
        }}
        .test-name {{
            font-weight: 600;
            font-size: 1.1em;
        }}
        .test-status {{
            padding: 5px 15px;
            border-radius: 20px;
            color: white;
            font-weight: 600;
            font-size: 0.9em;
        }}
        .test-meta {{
            font-size: 0.85em;
            color: #666;
            margin-top: 5px;
        }}
        .test-details {{
            padding: 20px;
            background: #fafafa;
            border-top: 1px solid #e9ecef;
            font-family: 'Consolas', 'Monaco', monospace;
            font-size: 0.9em;
            white-space: pre-wrap;
            overflow-x: auto;
        }}
        .status-pass {{ background-color: #28a745; }}
        .status-fail {{ background-color: #dc3545; }}
        .status-warn {{ background-color: #ffc107; color: #333; }}
        .status-skip {{ background-color: #6c757d; }}
        .status-critical {{ background-color: #dc3545; }}
        .status-not-run {{ background-color: #6c757d; }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.9em;
        }}
        .critical-alert {{
            background: #dc3545;
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .critical-alert h3 {{
            margin-bottom: 10px;
        }}
        @media (max-width: 768px) {{
            .summary-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>NVIDIA GPU Validation Test Report</h1>
            <div class="subtitle">
                Generated: {end_time.strftime('%Y-%m-%d %H:%M:%S')}
            </div>
        </div>
'''
    
    # Critical error alert
    if critical_error:
        html += f'''
        <div class="critical-alert">
            <h3>⚠️ Critical Error</h3>
            <p>{critical_error}</p>
        </div>
'''
    
    # Overall status
    html += f'''
        <div class="overall-status">
            <h2>Overall Result: {overall_status}</h2>
            <p>Duration: {total_duration:.1f} seconds</p>
        </div>

        <div class="summary-grid">
            <div class="summary-card">
                <h3>Total Tests</h3>
                <div class="value">{len(results)}</div>
            </div>
            <div class="summary-card">
                <h3>Passed</h3>
                <div class="value" style="color: #28a745;">{passed}</div>
            </div>
            <div class="summary-card">
                <h3>Failed</h3>
                <div class="value" style="color: #dc3545;">{failed}</div>
            </div>
            <div class="summary-card">
                <h3>Warnings</h3>
                <div class="value" style="color: #ffc107;">{warned}</div>
            </div>
            <div class="summary-card">
                <h3>Skipped</h3>
                <div class="value" style="color: #6c757d;">{skipped}</div>
            </div>
            <div class="summary-card">
                <h3>Critical</h3>
                <div class="value" style="color: #dc3545;">{critical}</div>
            </div>
        </div>

        <div class="config-section">
            <h2>Test Configuration</h2>
            <div class="config-grid">
                <div class="config-item">
                    <label>Expected GPU Count</label>
                    <span>{config.expected_gpu_count}</span>
                </div>
                <div class="config-item">
                    <label>Expected GPU Model</label>
                    <span>{config.expected_gpu_model}</span>
                </div>
                <div class="config-item">
                    <label>HBM Test Size</label>
                    <span>{config.hbm_test_size_gib} GiB</span>
                </div>
                <div class="config-item">
                    <label>HBM Test Passes</label>
                    <span>{config.hbm_test_passes}</span>
                </div>
                <div class="config-item">
                    <label>HBM Progressive</label>
                    <span>{'Yes' if config.hbm_progressive else 'No'}</span>
                </div>
                <div class="config-item">
                    <label>HBM Endurance</label>
                    <span>{'Yes' if config.hbm_endurance else 'No'}</span>
                </div>
                <div class="config-item">
                    <label>Stress Duration</label>
                    <span>{config.stress_duration_minutes} min</span>
                </div>
                <div class="config-item">
                    <label>Warning Temp</label>
                    <span>{config.temperature_limit_c}°C</span>
                </div>
                <div class="config-item">
                    <label>Critical Temp</label>
                    <span>{config.critical_temp_limit_c}°C</span>
                </div>
            </div>
        </div>
'''
    
    # Calculate overall peak metrics across all tests
    peak_temp = None
    peak_power = None
    peak_util = None
    peak_mem = None
    mem_total = None
    
    for result in results:
        if result.metrics_peak:
            if result.metrics_peak.temperature_c is not None:
                peak_temp = max(filter(None, [peak_temp, result.metrics_peak.temperature_c]), default=None)
            if result.metrics_peak.power_w is not None:
                peak_power = max(filter(None, [peak_power, result.metrics_peak.power_w]), default=None)
            if result.metrics_peak.utilization_pct is not None:
                peak_util = max(filter(None, [peak_util, result.metrics_peak.utilization_pct]), default=None)
            if result.metrics_peak.memory_used_gib is not None:
                peak_mem = max(filter(None, [peak_mem, result.metrics_peak.memory_used_gib]), default=None)
            if result.metrics_peak.memory_total_gib is not None:
                mem_total = result.metrics_peak.memory_total_gib
    
    # Build metrics summary cards
    temp_color = "#28a745"
    if peak_temp and peak_temp > 75:
        temp_color = "#ffc107"
    if peak_temp and peak_temp > 83:
        temp_color = "#dc3545"
    
    html += f'''
        <div class="config-section">
            <h2>GPU Metrics Summary</h2>
            <div class="summary-grid">
                <div class="summary-card">
                    <h3>🌡️ Peak Temperature</h3>
                    <div class="value" style="color: {temp_color};">{f"{peak_temp:.0f}°C" if peak_temp else "N/A"}</div>
                </div>
                <div class="summary-card">
                    <h3>⚡ Peak Power</h3>
                    <div class="value">{f"{peak_power:.0f}W" if peak_power else "N/A"}</div>
                </div>
                <div class="summary-card">
                    <h3>📊 Peak Utilization</h3>
                    <div class="value">{f"{peak_util:.0f}%" if peak_util else "N/A"}</div>
                </div>
                <div class="summary-card">
                    <h3>💾 Peak Memory</h3>
                    <div class="value">{f"{peak_mem:.1f} / {mem_total:.0f} GiB" if peak_mem and mem_total else ("N/A" if not peak_mem else f"{peak_mem:.1f} GiB")}</div>
                </div>
            </div>
        </div>

        <div class="results-section">
            <h2>Test Results</h2>
'''
    
    # Test results
    test_names = {
        "GPU Detection": 1,
        "Health Status": 2,
        "Topology": 3,
        "HBM Memory": 4,
        "Compute": 5,
        "ECC Status": 6,
        "Stability": 7,
        "Multi-GPU": 8,
    }
    
    for i, result in enumerate(results, 1):
        status_class = f"status-{result.status.value.lower().replace(' ', '-')}"
        
        # Escape HTML in details
        details_escaped = (result.details or "No details available").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        setup_badge = "" if result.setup_passed else '<span style="color: #dc3545; margin-left: 10px;">[Setup Failed]</span>'
        teardown_badge = "" if result.teardown_passed else '<span style="color: #dc3545; margin-left: 10px;">[Teardown Failed]</span>'
        
        # Build metrics display for header (peak only)
        metrics_html = ""
        if result.metrics_peak:
            metrics_parts = []
            if result.metrics_peak.temperature_c is not None:
                temp = result.metrics_peak.temperature_c
                temp_color = "#28a745"  # Green
                if temp > 75:
                    temp_color = "#ffc107"  # Yellow
                if temp > 83:
                    temp_color = "#dc3545"  # Red
                metrics_parts.append(f'<span style="color: {temp_color};">🌡️ {temp:.0f}°C</span>')
            if result.metrics_peak.power_w is not None:
                metrics_parts.append(f'⚡ {result.metrics_peak.power_w:.0f}W')
            if result.metrics_peak.utilization_pct is not None:
                metrics_parts.append(f'📊 {result.metrics_peak.utilization_pct:.0f}%')
            if result.metrics_peak.memory_used_gib is not None:
                metrics_parts.append(f'💾 {result.metrics_peak.memory_used_gib:.1f} GiB')
            if metrics_parts:
                metrics_html = f' | {" | ".join(metrics_parts)}'
        
        # Build detailed metrics table with min/max/peak
        metrics_table_html = ""
        if result.metrics_peak or result.metrics_min:
            def get_val(metrics, attr, fmt=".0f"):
                if metrics and getattr(metrics, attr) is not None:
                    val = getattr(metrics, attr)
                    return f"{val:{fmt}}"
                return "-"
            
            def get_temp_style(metrics):
                if metrics and metrics.temperature_c is not None:
                    temp = metrics.temperature_c
                    if temp > 83:
                        return "color: #dc3545; font-weight: bold;"
                    if temp > 75:
                        return "color: #ffc107;"
                return ""
            
            metrics_table_html = f'''
                <div style="margin: 10px 0; padding: 10px; background: #f8f9fa; border-radius: 4px;">
                    <strong>📊 Metrics (Min / Max / Peak)</strong>
                    <table style="width: 100%; margin-top: 8px; border-collapse: collapse; font-size: 13px;">
                        <thead>
                            <tr style="background: #e9ecef;">
                                <th style="padding: 6px; text-align: left; border: 1px solid #dee2e6;">Metric</th>
                                <th style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">Min</th>
                                <th style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">Max</th>
                                <th style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">Peak</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td style="padding: 6px; border: 1px solid #dee2e6;">🌡️ Temperature (°C)</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'temperature_c')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6; {get_temp_style(result.metrics_peak)}">{get_val(result.metrics_peak, 'temperature_c')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6; {get_temp_style(result.metrics_peak)}">{get_val(result.metrics_peak, 'temperature_c')}</td>
                            </tr>
                            <tr>
                                <td style="padding: 6px; border: 1px solid #dee2e6;">⚡ Power (W)</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'power_w')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'power_w')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'power_w')}</td>
                            </tr>
                            <tr>
                                <td style="padding: 6px; border: 1px solid #dee2e6;">📊 Utilization (%)</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'utilization_pct')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'utilization_pct')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'utilization_pct')}</td>
                            </tr>
                            <tr>
                                <td style="padding: 6px; border: 1px solid #dee2e6;">💾 Memory (GiB)</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'memory_used_gib', '.1f')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'memory_used_gib', '.1f')}</td>
                                <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'memory_used_gib', '.1f')}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
'''
        
        # Logs section with collapsible details
        logs_html = f'''
            <div style="margin-top: 10px;">
                <div style="cursor: pointer; padding: 8px; background: #e9ecef; border-radius: 4px; font-weight: bold;" 
                     onclick="var content = this.nextElementSibling; content.style.display = content.style.display === 'none' ? 'block' : 'none'; this.querySelector('span').textContent = content.style.display === 'none' ? '▶' : '▼';">
                    <span>▶</span> 📋 Test Logs
                </div>
                <div style="display: none; margin-top: 8px; padding: 10px; background: #f8f9fa; border-radius: 4px; border-left: 3px solid #007bff;">
                    <pre style="margin: 0; white-space: pre-wrap; word-wrap: break-word; font-family: 'Consolas', 'Monaco', monospace; font-size: 12px; line-height: 1.4;">{details_escaped}</pre>
                </div>
            </div>
'''
        
        html += f'''
            <div class="test-result">
                <div class="test-header" onclick="var details = this.parentElement.querySelector('.test-details'); details.style.display = details.style.display === 'none' ? 'block' : 'none';">
                    <div>
                        <div class="test-name">Test {i}: {result.name}{setup_badge}{teardown_badge}</div>
                        <div class="test-meta">Duration: {result.duration:.2f}s{metrics_html}</div>
                    </div>
                    <span class="test-status {status_class}">{result.status.value}</span>
                </div>
                <div class="test-details" style="display: none;">
                    {metrics_table_html}
                    {logs_html}
                </div>
            </div>
'''
    
    # Add detailed metrics table with min/max
    html += '''
        </div>

        <div class="config-section">
            <h2>Detailed Metrics by Test (Min / Max)</h2>
            <table style="width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px;">
                <thead>
                    <tr style="background: #f5f5f5;">
                        <th style="padding: 10px; text-align: left; border-bottom: 2px solid #ddd;" rowspan="2">Test</th>
                        <th style="padding: 10px; text-align: right; border-bottom: 2px solid #ddd;" rowspan="2">Duration</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Temp (°C)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Power (W)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Utilization (%)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Memory (GiB)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 2px solid #ddd;" rowspan="2">Status</th>
                    </tr>
                    <tr style="background: #f5f5f5;">
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                    </tr>
                </thead>
                <tbody>
'''
    
    for i, result in enumerate(results, 1):
        status_color = status_colors.get(result.status, "#6c757d")
        
        # Helper to get metric value
        def get_metric(metrics, attr, fmt=".0f"):
            if metrics and getattr(metrics, attr) is not None:
                return f"{getattr(metrics, attr):{fmt}}"
            return "-"
        
        # Get min values
        temp_min = get_metric(result.metrics_min, 'temperature_c')
        power_min = get_metric(result.metrics_min, 'power_w')
        util_min = get_metric(result.metrics_min, 'utilization_pct')
        mem_min = get_metric(result.metrics_min, 'memory_used_gib', '.1f')
        
        # Get max values
        temp_max = get_metric(result.metrics_peak, 'temperature_c')
        power_max = get_metric(result.metrics_peak, 'power_w')
        util_max = get_metric(result.metrics_peak, 'utilization_pct')
        mem_max = get_metric(result.metrics_peak, 'memory_used_gib', '.1f')
        
        # Temperature max styling
        temp_max_style = ""
        if result.metrics_peak and result.metrics_peak.temperature_c is not None:
            temp = result.metrics_peak.temperature_c
            if temp > 83:
                temp_max_style = "color: #dc3545; font-weight: bold;"
            elif temp > 75:
                temp_max_style = "color: #ffc107;"
        
        html += f'''
                    <tr>
                        <td style="padding: 8px; border-bottom: 1px solid #ddd;">{i}. {result.name}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{result.duration:.2f}s</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{temp_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd; {temp_max_style}">{temp_max}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{power_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{power_max}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{util_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{util_max}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{mem_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{mem_max}</td>
                        <td style="padding: 8px; text-align: center; border-bottom: 1px solid #ddd; color: {status_color}; font-weight: bold;">{result.status.value}</td>
                    </tr>
'''
    
    html += '''
                </tbody>
            </table>
        </div>

        <div class="config-section">
            <h2>📋 Full Execution Logs</h2>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                <p style="color: #666; margin: 0;">Click on test headers to expand/collapse detailed logs.</p>
                <div>
                    <button onclick="document.querySelectorAll('.log-content').forEach(el => el.style.display = 'block')" 
                            style="padding: 6px 12px; margin-right: 8px; cursor: pointer; border: 1px solid #ddd; border-radius: 4px; background: #f8f9fa;">
                        📂 Expand All
                    </button>
                    <button onclick="document.querySelectorAll('.log-content').forEach(el => el.style.display = 'none')" 
                            style="padding: 6px 12px; cursor: pointer; border: 1px solid #ddd; border-radius: 4px; background: #f8f9fa;">
                        📁 Collapse All
                    </button>
                </div>
            </div>
'''
    
    for i, result in enumerate(results, 1):
        status_color = status_colors.get(result.status, "#6c757d")
        details_escaped = (result.details or "No details available").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        # Build metrics info for log header
        metrics_info = ""
        if result.metrics_before and result.metrics_before.timestamp:
            start_ts = datetime.fromtimestamp(result.metrics_before.timestamp).strftime("%H:%M:%S")
            metrics_info += f" | Started: {start_ts}"
        if result.metrics_after and result.metrics_after.timestamp:
            end_ts = datetime.fromtimestamp(result.metrics_after.timestamp).strftime("%H:%M:%S")
            metrics_info += f" | Ended: {end_ts}"
        
        # Build before/after metrics comparison
        metrics_comparison = ""
        if result.metrics_before or result.metrics_after:
            metrics_comparison = "\n\n--- GPU Metrics ---"
            if result.metrics_before:
                mb = result.metrics_before
                metrics_comparison += f"\nBefore: Temp={mb.temperature_c or 'N/A'}°C, Power={mb.power_w or 'N/A'}W, Util={mb.utilization_pct or 'N/A'}%, Mem={f'{mb.memory_used_gib:.1f}' if mb.memory_used_gib else 'N/A'} GiB"
            if result.metrics_after:
                ma = result.metrics_after
                metrics_comparison += f"\nAfter:  Temp={ma.temperature_c or 'N/A'}°C, Power={ma.power_w or 'N/A'}W, Util={ma.utilization_pct or 'N/A'}%, Mem={f'{ma.memory_used_gib:.1f}' if ma.memory_used_gib else 'N/A'} GiB"
            if result.metrics_peak:
                mp = result.metrics_peak
                metrics_comparison += f"\nPeak:   Temp={mp.temperature_c or 'N/A'}°C, Power={mp.power_w or 'N/A'}W, Util={mp.utilization_pct or 'N/A'}%, Mem={f'{mp.memory_used_gib:.1f}' if mp.memory_used_gib else 'N/A'} GiB"
        
        metrics_comparison_escaped = metrics_comparison.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        html += f'''
            <div style="margin-bottom: 10px; border: 1px solid #e9ecef; border-radius: 8px; overflow: hidden;">
                <div style="background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); padding: 12px 15px; cursor: pointer; display: flex; justify-content: space-between; align-items: center;" 
                     onclick="var el = this.nextElementSibling; el.style.display = el.style.display === 'none' ? 'block' : 'none';">
                    <div>
                        <strong>Test {i}: {result.name}</strong>
                        <span style="color: #666; font-size: 0.9em;">{metrics_info}</span>
                    </div>
                    <span style="background: {status_color}; color: white; padding: 3px 12px; border-radius: 12px; font-size: 0.85em;">{result.status.value}</span>
                </div>
                <div class="log-content" style="display: none; padding: 15px; background: #1e1e1e; color: #d4d4d4; font-family: 'Consolas', 'Monaco', 'Courier New', monospace; font-size: 0.85em; white-space: pre-wrap; overflow-x: auto; max-height: 500px; overflow-y: auto;">Duration: {result.duration:.2f}s

{details_escaped}{metrics_comparison_escaped}</div>
            </div>
'''
    
    html += '''
        </div>

        <div class="footer">
            <p>GPU Validation Suite - Generated automatically</p>
        </div>
    </div>
</body>
</html>
'''
    
    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"\nHTML report saved to: {output_file}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="NVIDIA GPU Validation Test Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Test IDs:
  1  GPU Detection and Identification
  2  Initial Health Status
  3  Connectivity and Topology
  4  HBM Memory Allocation and Data Integrity
  5  Basic Compute Functionality
  6  ECC Status Monitoring
  7  Stability Under Sustained Load
  8  Multi-GPU Communication
  9  HBM Bandwidth Benchmark

HBM Test Modes:
  Standard:    --hbm-size 10 --hbm-passes 1    (default)
  Progressive: --hbm-progressive               (10 -> 50 -> 100 GiB)
  Endurance:   --hbm-endurance                 (100 GiB × 10 passes = ~4 TB)

Output Structure:
  By default, each run creates a timestamped directory under ./runs/
  Example: runs/2026-08-28_11-40-41/
    - console.log    # Full console output
    - report.html    # HTML test report
    - summary.json   # Machine-readable summary
    - test_logs/     # Individual test details

Examples:
  python gpu_validation_suite.py                       # Run all tests
  python gpu_validation_suite.py --tests 1 2 3         # Run specific tests
  python gpu_validation_suite.py --tests 4 --hbm-progressive  # Progressive HBM
  python gpu_validation_suite.py --tests 4 --hbm-endurance    # Endurance HBM
  python gpu_validation_suite.py --hbm-size 64 --hbm-passes 5 # Custom HBM
  python gpu_validation_suite.py --stress-minutes 60   # 1-hour stress test
  python gpu_validation_suite.py --output-dir /path/to/logs   # Custom output dir
  python gpu_validation_suite.py --no-logs -o report.html     # No timestamp dir
"""
    )
    
    parser.add_argument(
        "--tests", "-t",
        type=int,
        nargs="+",
        choices=[1, 2, 3, 4, 5, 6, 7, 8, 9],
        help="Test IDs to run (default: all)"
    )
    
    parser.add_argument(
        "--gpu-count",
        type=int,
        default=1,
        help="Expected GPU count (default: 1)"
    )
    
    parser.add_argument(
        "--gpu-model",
        type=str,
        default="H200",
        help="Expected GPU model substring (default: H200)"
    )
    
    parser.add_argument(
        "--hbm-size",
        type=float,
        default=10.0,
        help="HBM test allocation size in GiB (default: 10)"
    )
    
    parser.add_argument(
        "--hbm-passes",
        type=int,
        default=1,
        help="Number of HBM test passes (default: 1)"
    )
    
    parser.add_argument(
        "--hbm-progressive",
        action="store_true",
        help="Progressive HBM test: 10 -> 50 -> 100 GiB"
    )
    
    parser.add_argument(
        "--hbm-endurance",
        action="store_true",
        help="Endurance HBM test: ~70%% HBM × 10 passes (default when running all tests)"
    )
    
    parser.add_argument(
        "--stress-minutes",
        type=int,
        default=30,
        help="Stress test duration in minutes (default: 30)"
    )
    
    parser.add_argument(
        "--temp-limit",
        type=float,
        default=83.0,
        help="Warning temperature limit in Celsius (default: 83)"
    )
    
    parser.add_argument(
        "--critical-temp",
        type=float,
        default=90.0,
        help="Critical temperature - stops ALL tests immediately (default: 90)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output HTML report file (e.g., report.html). Ignored if --output-dir is used."
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Base directory for timestamped output (default: ./runs). Creates runs/<timestamp>/ with console.log and report.html"
    )
    
    parser.add_argument(
        "--no-logs",
        action="store_true",
        help="Disable automatic log directory creation (use --output for HTML only)"
    )
    
    args = parser.parse_args()
    
    # When running full suite (all tests), use endurance mode by default for HBM test
    # This provides maximum coverage for certification scenarios
    hbm_endurance = args.hbm_endurance
    if args.tests is None and not args.hbm_progressive:
        # Running all tests - default to endurance mode unless progressive is specified
        hbm_endurance = True
    
    # Setup output directory and logging (default behavior)
    output_dir = None
    tee_stdout = None
    tee_stderr = None
    
    if not args.no_logs:
        base_dir = Path(args.output_dir) if args.output_dir else None
        output_dir = setup_output_directory(base_dir)
        
        # Setup console logging
        console_log = output_dir / "console.log"
        tee_stdout = TeeLogger(console_log, sys.stdout)
        sys.stdout = tee_stdout
        
        # Also capture stderr to a separate file
        stderr_log = output_dir / "stderr.log"
        tee_stderr = TeeLogger(stderr_log, sys.stderr)
        sys.stderr = tee_stderr
        
        print(f"={'='*59}")
        print(f"GPU Validation Suite - Run Started")
        print(f"Output Directory: {output_dir}")
        print(f"={'='*59}")
        print()
    
    config = TestConfig(
        expected_gpu_count=args.gpu_count,
        expected_gpu_model=args.gpu_model,
        hbm_test_size_gib=args.hbm_size,
        hbm_test_passes=args.hbm_passes,
        hbm_progressive=args.hbm_progressive,
        hbm_endurance=hbm_endurance,
        stress_duration_minutes=args.stress_minutes,
        temperature_limit_c=args.temp_limit,
        critical_temp_limit_c=args.critical_temp,
        verbose=args.verbose,
    )
    
    exit_code, results, start_time, end_time, critical_error = run_all_tests(config, args.tests)
    
    # Generate HTML report
    html_output_file = None
    if output_dir:
        # Auto-generate HTML report in the output directory
        html_output_file = output_dir / "report.html"
    elif args.output:
        html_output_file = args.output
    
    if html_output_file:
        generate_html_report(
            results=results,
            config=config,
            output_file=str(html_output_file),
            start_time=start_time,
            end_time=end_time,
            critical_error=critical_error
        )
    
    # Save individual test logs if output directory is used
    if output_dir:
        test_logs_dir = output_dir / "test_logs"
        test_logs_dir.mkdir(exist_ok=True)
        
        for result in results:
            test_name_safe = re.sub(r'[^\w\-_]', '_', result.name)
            test_log_file = test_logs_dir / f"{test_name_safe}.log"
            with open(test_log_file, 'w', encoding='utf-8') as f:
                f.write(f"Test: {result.name}\n")
                f.write(f"Status: {result.status.value}\n")
                f.write(f"Duration: {result.duration:.2f}s\n")
                f.write(f"Setup Passed: {result.setup_passed}\n")
                f.write(f"Teardown Passed: {result.teardown_passed}\n")
                f.write(f"\n{'='*40}\n")
                f.write(f"Details:\n{result.details}\n")
                f.write(f"\n{'='*40}\n")
                f.write(f"Data: {json.dumps(result.data, indent=2, default=str)}\n")
        
        # Save run summary
        summary_file = output_dir / "summary.json"
        summary = {
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": (end_time - start_time).total_seconds(),
            "exit_code": exit_code,
            "critical_error": critical_error,
            "tests_run": len(results),
            "tests_passed": sum(1 for r in results if r.status == TestStatus.PASS),
            "tests_failed": sum(1 for r in results if r.status == TestStatus.FAIL),
            "tests_skipped": sum(1 for r in results if r.status == TestStatus.SKIP),
            "config": {
                "expected_gpu_count": config.expected_gpu_count,
                "expected_gpu_model": config.expected_gpu_model,
                "hbm_test_size_gib": config.hbm_test_size_gib,
                "hbm_test_passes": config.hbm_test_passes,
                "stress_duration_minutes": config.stress_duration_minutes,
            },
            "results": [
                {
                    "name": r.name,
                    "status": r.status.value,
                    "duration": r.duration,
                }
                for r in results
            ]
        }
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"Run Complete - Output saved to: {output_dir}")
        print(f"  - Console log: {output_dir / 'console.log'}")
        print(f"  - HTML report: {output_dir / 'report.html'}")
        print(f"  - Test logs:   {test_logs_dir}/")
        print(f"  - Summary:     {summary_file}")
        print(f"{'='*60}")
    
    # Cleanup logging
    if tee_stdout:
        sys.stdout = tee_stdout.terminal
        tee_stdout.close()
    if tee_stderr:
        sys.stderr = tee_stderr.terminal
        tee_stderr.close()
    
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
