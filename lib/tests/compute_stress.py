"""
Compute and Stress Tests - Tests 5, 6, 7, 8
"""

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
    get_gpu_temperature,
)


# ============================================================
# Test 5: Basic Compute Functionality
# ============================================================

def test_compute(config: TestConfig) -> TestResult:
    """
    Verify basic GPU compute functionality and correctness.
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
        
        flops = 2 * m * n * k
        tflops = flops / mm_time / 1e12
        
        c_cpu = torch.mm(a.cpu(), b.cpu())
        max_diff = torch.max(torch.abs(c_gpu.cpu() - c_cpu)).item()
        max_val = torch.max(torch.abs(c_cpu)).item()
        rel_error = max_diff / max_val if max_val > 0 else max_diff
        
        if rel_error < 1e-2:
            details.append(f"  PASS (max diff: {max_diff:.2e}, rel: {rel_error:.2e}, {tflops:.2f} TFLOPS)")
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
    
    temp = monitor_temperature(config, "after FP16 GEMM")
    details.append(f"  [Temperature: {temp}°C]" if temp else "")
    
    # Test 4: BF16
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
    """
    result = TestResult(name="ECC Status Monitoring")
    start = time.time()
    details = []
    
    rc, stdout, stderr = run_command(["nvidia-smi", "-q", "-d", "ECC"])
    
    if rc != 0:
        result.status = TestStatus.FAIL
        result.details = f"nvidia-smi ECC query failed: {stderr}"
        return result
    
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
    details.append(f"  Volatile   - Corrected: {initial_ecc['corrected_volatile']}, Uncorrected: {initial_ecc['uncorrected_volatile']}")
    details.append(f"  Aggregate  - Corrected: {initial_ecc['corrected_aggregate']}, Uncorrected: {initial_ecc['uncorrected_aggregate']}")
    
    if torch is not None and torch.cuda.is_available():
        details.append("\nRunning brief memory/compute workload...")
        
        try:
            size = min(
                int(1 * 1024 * 1024 * 1024 // 4),
                torch.cuda.mem_get_info()[0] // 4 - 256 * 1024 * 1024
            )
            
            data = torch.empty(size, dtype=torch.float32, device="cuda")
            data.fill_(1.0)
            torch.cuda.synchronize()
            
            a = torch.rand(1024, 1024, device="cuda")
            for _ in range(10):
                a = torch.mm(a, a)
            torch.cuda.synchronize()
            
            del data, a
            torch.cuda.empty_cache()
            
            details.append("  Workload completed")
        
        except Exception as e:
            details.append(f"  Workload error: {e}")
    
    rc, stdout, stderr = run_command(["nvidia-smi", "-q", "-d", "ECC"])
    
    if rc != 0:
        result.status = TestStatus.WARN
        details.append(f"\nFailed to get final ECC status: {stderr}")
        result.details = "\n".join(details)
        return result
    
    final_ecc = parse_ecc_output(stdout)
    
    details.append("\nFinal ECC Status:")
    details.append(f"  Volatile   - Corrected: {final_ecc['corrected_volatile']}, Uncorrected: {final_ecc['uncorrected_volatile']}")
    details.append(f"  Aggregate  - Corrected: {final_ecc['corrected_aggregate']}, Uncorrected: {final_ecc['uncorrected_aggregate']}")
    
    delta_corrected = final_ecc["corrected_aggregate"] - initial_ecc["corrected_aggregate"]
    delta_uncorrected = final_ecc["uncorrected_aggregate"] - initial_ecc["uncorrected_aggregate"]
    
    details.append(f"\nDelta - Corrected: +{delta_corrected}, Uncorrected: +{delta_uncorrected}")
    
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
    
    details.append(f"Running stress test for {config.stress_duration_minutes} minutes...")
    details.append(f"Temperature limits: Warning={config.temperature_limit_c}°C, Critical={config.critical_temp_limit_c}°C")
    
    temp, is_critical, temp_msg = check_temperature(config, "stress start")
    details.append(f"Initial: {temp_msg}")
    if is_critical:
        raise TemperatureExceeded(temp, config.critical_temp_limit_c)
    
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
    
    details.append(f"Baseline - Temp: {baseline['temp']}°C, Power: {baseline['power']}W, ECC Uncorrected: {baseline['ecc']}")
    
    max_temp = baseline["temp"]
    max_power = baseline["power"]
    max_util = 0
    errors_detected = False
    critical_temp_hit = False
    iteration = 0
    
    try:
        free_mem = torch.cuda.mem_get_info()[0]
        alloc_size = int(free_mem * 0.8)
        elements = alloc_size // 4
        
        stress_data = torch.empty(elements, dtype=torch.float32, device="cuda")
        
        m_size = 4096
        a = torch.rand(m_size, m_size, dtype=torch.float16, device="cuda")
        b = torch.rand(m_size, m_size, dtype=torch.float16, device="cuda")
        
        stress_start = time.time()
        last_check = stress_start
        
        while time.time() - stress_start < duration_seconds:
            c = torch.mm(a, b)
            torch.cuda.synchronize()
            
            stress_data.fill_(iteration % 256)
            torch.cuda.synchronize()
            
            iteration += 1
            
            current_time = time.time()
            if current_time - last_check >= 5:
                last_check = current_time
                
                temp = get_gpu_temperature()
                
                if temp is not None:
                    max_temp = max(max_temp, temp)
                    
                    if temp >= config.critical_temp_limit_c:
                        critical_temp_hit = True
                        details.append(f"\n  CRITICAL: Temperature {temp}°C exceeds limit!")
                        break
                    
                    if temp > config.temperature_limit_c:
                        errors_detected = True
                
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
                
                print(
                    f"\r  Progress: {elapsed:.0f}s / {duration_seconds}s | "
                    f"Temp: {temp}°C | Power: {power:.0f}W | Util: {util:.0f}% | "
                    f"Remaining: {remaining:.0f}s    ",
                    end="", flush=True
                )
        
        print()
        
        del stress_data, a, b, c
        torch.cuda.empty_cache()
    
    except TemperatureExceeded as e:
        details.append(f"\n  CRITICAL: {e}")
        raise
    
    except KeyboardInterrupt:
        details.append("\n  Test interrupted by user")
        errors_detected = True
    
    except Exception as e:
        details.append(f"\n  Error during stress test: {e}")
        errors_detected = True
    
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
        details.append(f"WARNING: Max temperature {max_temp}°C exceeded threshold")
    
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
    details.append(f"Temperature limits: Warning={config.temperature_limit_c}°C, Critical={config.critical_temp_limit_c}°C")
    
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
    
    for i in range(gpu_count):
        name = torch.cuda.get_device_name(i)
        details.append(f"  GPU {i}: {name}")
    
    all_passed = True
    
    # Peer-to-peer access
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
    
    # Data transfer test
    details.append("\nInter-GPU Data Transfer Test:")
    
    try:
        size = 100 * 1024 * 1024 // 4
        
        for src in range(gpu_count):
            for dst in range(gpu_count):
                if src == dst:
                    continue
                
                monitor_temperature(config, f"GPU{src}->GPU{dst} transfer")
                
                with torch.cuda.device(src):
                    data_src = torch.rand(size, dtype=torch.float32, device=f"cuda:{src}")
                
                start_transfer = time.time()
                data_dst = data_src.to(f"cuda:{dst}")
                torch.cuda.synchronize()
                transfer_time = time.time() - start_transfer
                
                data_back = data_dst.to(f"cuda:{src}")
                torch.cuda.synchronize()
                
                match = torch.allclose(data_src, data_back)
                bandwidth = (size * 4) / transfer_time / (1024 ** 3)
                
                if match:
                    details.append(f"  GPU {src} -> GPU {dst}: PASS ({bandwidth:.2f} GB/s)")
                else:
                    details.append(f"  GPU {src} -> GPU {dst}: FAIL (data mismatch)")
                    all_passed = False
                
                del data_src, data_dst, data_back
        
        torch.cuda.empty_cache()
    
    except TemperatureExceeded:
        raise
    
    except Exception as e:
        details.append(f"  Transfer test failed: {e}")
        all_passed = False
    
    # Multi-GPU compute
    details.append("\nMulti-GPU Compute Test:")
    
    try:
        results = []
        
        for i in range(gpu_count):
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
        raise
    
    except Exception as e:
        details.append(f"  Multi-GPU compute failed: {e}")
        all_passed = False
    
    result.status = TestStatus.PASS if all_passed else TestStatus.FAIL
    result.details = "\n".join(details)
    result.duration = time.time() - start
    return result
