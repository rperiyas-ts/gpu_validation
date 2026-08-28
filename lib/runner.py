"""
Test runner and execution framework.
"""

import gc
import time
from datetime import datetime

try:
    import torch
except ImportError:
    torch = None

from .config import (
    TestStatus,
    TestConfig,
    TestResult,
    GPUMetrics,
    CriticalError,
    TemperatureExceeded,
)
from .utils import run_command, print_header, print_result
from .metrics import capture_gpu_metrics, check_temperature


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


def run_all_tests(config: TestConfig, selected_tests: list[int] = None):
    """
    Run all or selected tests and return results.
    
    - Each test runs with setup/teardown
    - Normal test failures: continue to next test
    - Critical system errors: stop all testing immediately
    
    Returns:
        tuple: (exit_code, results, start_time, end_time, critical_error_message)
    """
    # Import tests here to avoid circular imports
    from .tests import all_tests as test_list
    
    start_time = datetime.now()
    
    if selected_tests:
        tests = [(i, n, f) for i, n, f in test_list if i in selected_tests]
    else:
        tests = test_list
    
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
