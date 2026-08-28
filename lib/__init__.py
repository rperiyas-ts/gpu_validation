"""
GPU Validation Suite Library

Organized modules for NVIDIA GPU validation testing.
"""

from .config import (
    TestStatus,
    TestConfig,
    TestResult,
    GPUMetrics,
    CriticalError,
    TemperatureExceeded,
)

from .utils import (
    TeeLogger,
    setup_output_directory,
    run_command,
    print_header,
    print_result,
)

from .metrics import (
    capture_gpu_metrics,
    merge_peak_metrics,
    get_gpu_temperature,
    check_temperature,
    monitor_temperature,
)

from .runner import (
    check_system_health,
    default_setup,
    default_teardown,
    run_test_with_setup_teardown,
    run_all_tests,
)

from .report import generate_html_report

from .tests import all_tests

__all__ = [
    # Config
    "TestStatus",
    "TestConfig", 
    "TestResult",
    "GPUMetrics",
    "CriticalError",
    "TemperatureExceeded",
    # Utils
    "TeeLogger",
    "setup_output_directory",
    "run_command",
    "print_header",
    "print_result",
    # Metrics
    "capture_gpu_metrics",
    "merge_peak_metrics",
    "get_gpu_temperature",
    "check_temperature",
    "monitor_temperature",
    # Runner
    "check_system_health",
    "default_setup",
    "default_teardown",
    "run_test_with_setup_teardown",
    "run_all_tests",
    # Report
    "generate_html_report",
    # Tests
    "all_tests",
]
