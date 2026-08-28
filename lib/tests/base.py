"""
GPU Validation Test Functions

This module contains all 9 test cases for GPU validation.
"""

import gc
import time

try:
    import torch
except ImportError:
    torch = None

from ..config import (
    TestStatus,
    TestConfig,
    TestResult,
    TemperatureExceeded,
)
from ..utils import run_command
from ..metrics import (
    check_temperature,
    monitor_temperature,
)


# ============================================================
# Test 1: GPU Detection and Identification
# ============================================================

def test_gpu_detection(config: TestConfig) -> TestResult:
    """
    Verify all NVIDIA GPUs are detected and correctly identified.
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
    for line in stdout.strip().split("\n")[:15]:
        details.append(f"  {line}")
    
    result.data["topology_matrix"] = stdout
    
    # Check NVLink status
    rc, stdout, stderr = run_command(["nvidia-smi", "nvlink", "--status"])
    
    if rc == 0 and stdout.strip():
        details.append("\nNVLink Status:")
        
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
                details.append(f"  GPU {parts[0]}: Gen{parts[1]} x{parts[2]}")
    
    if warnings:
        result.status = TestStatus.WARN
        details.append("\nWarnings:")
        details.extend([f"  - {w}" for w in warnings])
    else:
        result.status = TestStatus.PASS
    
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result
