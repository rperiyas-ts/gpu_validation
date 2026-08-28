"""
Configuration classes and data types for GPU Validation Suite.
"""

from dataclasses import dataclass, field
from enum import Enum


class TestStatus(Enum):
    """Test result status."""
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


class TemperatureExceeded(Exception):
    """Raised when GPU temperature exceeds critical limit."""
    def __init__(self, temperature: float, limit: float):
        self.temperature = temperature
        self.limit = limit
        super().__init__(
            f"GPU temperature {temperature}°C exceeds critical limit {limit}°C"
        )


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
    """Result of a single test execution."""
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
    """Configuration for the test suite."""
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
