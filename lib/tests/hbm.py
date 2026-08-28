"""
HBM Memory Tests - Test 4 and Test 9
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
from ..metrics import monitor_temperature


# ============================================================
# Helper Functions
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
    """Run HBM pattern test for a specific size."""
    details = []
    data = {
        "size_gib": size_gib,
        "passes": passes,
        "patterns_tested": 0,
        "patterns_passed": 0,
        "write_bandwidth_avg": 0.0,
        "read_bandwidth_avg": 0.0,
    }
    
    # Test patterns
    patterns = {
        "ZERO": 0,
        "ONES": -1,
        "AA": -1431655766,
        "55": 0x55555555,
    }
    
    pattern_display = {
        "ZERO": "0x00000000",
        "ONES": "0xFFFFFFFF",
        "AA": "0xAAAAAAAA",
        "55": "0x55555555",
    }
    
    size_bytes = int(size_gib * 1024 * 1024 * 1024)
    elements = size_bytes // 4
    
    free_mem, total_mem = torch.cuda.mem_get_info()
    available_gib = free_mem / (1024 ** 3)
    
    details.append(f"\n{'=' * 60}")
    details.append(f"HBM TEST: {size_gib:.1f} GiB × {passes} passes")
    details.append(f"{'=' * 60}")
    details.append(f"Requested: {size_gib:.2f} GiB")
    details.append(f"Available: {available_gib:.2f} GiB")
    
    if size_bytes > free_mem - (1 * 1024 ** 3):
        details.append(f"SKIP: Requested {size_gib:.1f} GiB exceeds available")
        return True, details, data
    
    initial_status = get_gpu_status()
    details.extend(format_gpu_status("Initial GPU Status", initial_status))
    
    initial_ecc = {
        "corrected": initial_status["ecc_corrected"] if initial_status else 0,
        "uncorrected": initial_status["ecc_uncorrected"] if initial_status else 0,
    }
    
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
    
    after_alloc_status = get_gpu_status()
    details.extend(format_gpu_status("Status After Allocation", after_alloc_status))
    
    all_passed = True
    write_bandwidths = []
    read_bandwidths = []
    
    try:
        for test_pass in range(1, passes + 1):
            details.append(f"\n--- Pass {test_pass}/{passes} ---")
            
            for name, pattern in patterns.items():
                data["patterns_tested"] += 1
                
                write_start = time.time()
                gpu_memory.fill_(pattern)
                torch.cuda.synchronize()
                write_time = time.time() - write_start
                
                write_bw = size_bytes / write_time / (1024 ** 4)
                write_bandwidths.append(write_bw)
                
                read_start = time.time()
                errors = 0
                chunk_size = 256 * 1024 * 1024
                
                for i in range(0, elements, chunk_size):
                    end_idx = min(i + chunk_size, elements)
                    chunk_errors = torch.count_nonzero(
                        gpu_memory[i:end_idx] != pattern
                    ).item()
                    errors += chunk_errors
                    if chunk_errors > 0:
                        break
                
                torch.cuda.synchronize()
                read_time = time.time() - read_start
                
                read_bw = size_bytes / read_time / (1024 ** 4)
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
            
            if test_pass % 2 == 0 or passes == 1:
                temp = monitor_temperature(config, f"pass {test_pass}/{passes}")
                mid_status = get_gpu_status()
                if mid_status and mid_status["temperature"]:
                    details.append(
                        f"  [Status: {mid_status['temperature']:.0f}°C, "
                        f"{mid_status['power']:.0f}W]"
                    )
    
    except TemperatureExceeded as e:
        details.append(f"\nCRITICAL: {e}")
        raise
    
    except KeyboardInterrupt:
        details.append("\nTest interrupted by user")
        all_passed = False
    
    except Exception as e:
        details.append(f"\nPattern test error: {e}")
        all_passed = False
    
    finally:
        del gpu_memory
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        details.append("\nHBM memory released.")
    
    if write_bandwidths:
        data["write_bandwidth_avg"] = sum(write_bandwidths) / len(write_bandwidths)
    if read_bandwidths:
        data["read_bandwidth_avg"] = sum(read_bandwidths) / len(read_bandwidths)
    
    if write_bandwidths and read_bandwidths:
        details.append(
            f"\nBandwidth Summary:"
            f"\n  Write: {data['write_bandwidth_avg']:.2f} TiB/s (avg)"
            f"\n  Read:  {data['read_bandwidth_avg']:.2f} TiB/s (avg)"
        )
    
    time.sleep(1)
    final_status = get_gpu_status()
    details.extend(format_gpu_status("Final GPU Status", final_status))
    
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
    
    total_coverage_bytes = size_gib * passes * len(patterns) * 2
    details.append(
        f"\nCoverage: {size_gib:.0f} GiB × {passes} passes × "
        f"{len(patterns)} patterns = ~{total_coverage_bytes:.0f} GiB traffic"
    )
    
    return all_passed, details, data


# ============================================================
# Test 4: HBM Memory Allocation and Data Integrity
# ============================================================

def test_hbm_memory(config: TestConfig) -> TestResult:
    """
    Verify GPU HBM memory allocation and data integrity.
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
    
    all_details.append(f"GPU: {torch.cuda.get_device_name(0)}")
    all_details.append(f"CUDA Version: {torch.version.cuda}")
    
    free_mem, total_mem = torch.cuda.mem_get_info()
    total_gib = total_mem / (1024**3)
    free_gib = free_mem / (1024**3)
    
    all_details.append(f"HBM: {total_gib:.2f} GiB total, {free_gib:.2f} GiB free")
    
    max_test_gib = free_gib - 5.0
    if max_test_gib < 5:
        result.status = TestStatus.SKIP
        result.details = f"Insufficient free HBM: {free_gib:.1f} GiB"
        return result
    
    all_details.append(f"Max testable: {max_test_gib:.1f} GiB (with 5 GiB margin)")
    
    if config.hbm_endurance:
        endurance_size = min(100.0, max_test_gib * 0.7)
        endurance_size = max(10.0, int(endurance_size / 10) * 10)
        test_sizes = [(endurance_size, 10)]
        all_details.append(f"\nMode: ENDURANCE ({endurance_size:.0f} GiB × 10 passes)")
    
    elif config.hbm_progressive:
        progressive_sizes = []
        small = max(10.0, min(max_test_gib * 0.1, 20.0))
        small = int(small / 5) * 5
        progressive_sizes.append((small, 1))
        
        medium = max_test_gib * 0.4
        medium = int(medium / 10) * 10
        if medium > small:
            progressive_sizes.append((medium, 1))
        
        large = max_test_gib * 0.7
        large = int(large / 10) * 10
        if large > medium:
            progressive_sizes.append((large, 1))
        
        test_sizes = progressive_sizes
        size_str = " → ".join(f"{s:.0f}" for s, _ in test_sizes)
        all_details.append(f"\nMode: PROGRESSIVE ({size_str} GiB)")
    
    else:
        test_size = min(config.hbm_test_size_gib, max_test_gib)
        if test_size < config.hbm_test_size_gib:
            all_details.append(f"\nNote: Using {test_size:.0f} GiB (requested {config.hbm_test_size_gib:.0f})")
        test_sizes = [(test_size, config.hbm_test_passes)]
        all_details.append(f"\nMode: STANDARD ({test_size:.0f} GiB × {config.hbm_test_passes} passes)")
    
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
            if config.hbm_progressive:
                all_details.append(f"\nProgressive test stopped: {size_gib:.0f} GiB failed")
                break
    
    all_details.append(f"\n{'=' * 60}")
    all_details.append("HBM TEST SUMMARY")
    all_details.append(f"{'=' * 60}")
    all_details.append(f"Patterns: {total_patterns_passed}/{total_patterns_tested} passed")
    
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
# Test 9: HBM Bandwidth Benchmark
# ============================================================

HBM_THEORETICAL_PEAK = {
    "H200": 4.8,
    "H100 SXM": 3.35,
    "H100 PCIe": 2.0,
    "H100": 3.35,
    "A100 SXM": 2.0,
    "A100 PCIe": 1.55,
    "A100": 2.0,
    "L40": 0.864,
    "L4": 0.3,
}


def get_theoretical_peak_bandwidth(gpu_name: str) -> float:
    """Get theoretical peak bandwidth for a GPU model."""
    gpu_upper = gpu_name.upper()
    for model, bw in HBM_THEORETICAL_PEAK.items():
        if model.upper() in gpu_upper:
            return bw
    return 3.0


def test_hbm_bandwidth(config: TestConfig) -> TestResult:
    """
    Measure raw HBM memory bandwidth and compare against theoretical peak.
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
    
    gpu_name = torch.cuda.get_device_name(0)
    details.append(f"GPU: {gpu_name}")
    details.append(f"CUDA Version: {torch.version.cuda}")
    
    free_mem, total_mem = torch.cuda.mem_get_info()
    total_gib = total_mem / (1024**3)
    free_gib = free_mem / (1024**3)
    details.append(f"HBM: {total_gib:.1f} GiB total, {free_gib:.1f} GiB free")
    
    theoretical_peak = get_theoretical_peak_bandwidth(gpu_name)
    details.append(f"Theoretical Peak: {theoretical_peak:.2f} TiB/s")
    
    min_threshold_pct = 70.0
    details.append(f"Pass Threshold: {min_threshold_pct:.0f}% of peak")
    
    buffer_size_bytes = int(free_mem * 0.4)
    buffer_size_gib = buffer_size_bytes / (1024**3)
    num_elements = buffer_size_bytes // 4
    
    details.append(f"\nBuffer Size: {buffer_size_gib:.1f} GiB")
    
    warmup_iterations = 3
    measure_iterations = 10
    
    all_passed = True
    bandwidths = {}
    
    try:
        details.append("\nAllocating buffers...")
        buf_a = torch.empty(num_elements, dtype=torch.float32, device="cuda")
        buf_b = torch.empty(num_elements, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        details.append("  Allocation: OK")
        
        # Write Bandwidth Test
        details.append("\nWrite Bandwidth Test:")
        
        for _ in range(warmup_iterations):
            buf_a.fill_(1.0)
            torch.cuda.synchronize()
        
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
        
        # Read Bandwidth Test
        details.append("\nRead Bandwidth Test:")
        
        for _ in range(warmup_iterations):
            buf_b = buf_a.clone()
            torch.cuda.synchronize()
        
        torch.cuda.synchronize()
        read_start = time.perf_counter()
        for _ in range(measure_iterations):
            buf_b = buf_a.clone()
            torch.cuda.synchronize()
        read_end = time.perf_counter()
        
        read_time = (read_end - read_start) / measure_iterations
        read_bandwidth_tib = (buffer_size_bytes / (1024**4)) / read_time
        read_pct = (read_bandwidth_tib / theoretical_peak) * 100
        bandwidths["read"] = read_bandwidth_tib
        
        read_status = "PASS" if read_pct >= min_threshold_pct else "FAIL"
        if read_pct < min_threshold_pct:
            all_passed = False
        
        details.append(f"  Bandwidth: {read_bandwidth_tib:.2f} TiB/s ({read_pct:.1f}% of peak) [{read_status}]")
        
        # Copy Bandwidth Test
        details.append("\nCopy Bandwidth Test (D2D):")
        
        for _ in range(warmup_iterations):
            buf_b.copy_(buf_a)
            torch.cuda.synchronize()
        
        torch.cuda.synchronize()
        copy_start = time.perf_counter()
        for _ in range(measure_iterations):
            buf_b.copy_(buf_a)
            torch.cuda.synchronize()
        copy_end = time.perf_counter()
        
        copy_time = (copy_end - copy_start) / measure_iterations
        copy_bandwidth_tib = (buffer_size_bytes / (1024**4)) / copy_time
        copy_pct = (copy_bandwidth_tib / theoretical_peak) * 100
        bandwidths["copy"] = copy_bandwidth_tib
        
        details.append(f"  Bandwidth: {copy_bandwidth_tib:.2f} TiB/s ({copy_pct:.1f}% of peak)")
        
        del buf_a, buf_b
        torch.cuda.empty_cache()
        
        # Summary
        details.append("\n" + "=" * 50)
        details.append("BANDWIDTH SUMMARY")
        details.append("=" * 50)
        details.append(f"  Write:  {bandwidths['write']:.2f} TiB/s ({(bandwidths['write']/theoretical_peak)*100:.1f}%)")
        details.append(f"  Read:   {bandwidths['read']:.2f} TiB/s ({(bandwidths['read']/theoretical_peak)*100:.1f}%)")
        details.append(f"  Copy:   {bandwidths['copy']:.2f} TiB/s ({(bandwidths['copy']/theoretical_peak)*100:.1f}%)")
        details.append(f"  Peak:   {theoretical_peak:.2f} TiB/s (theoretical)")
        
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
