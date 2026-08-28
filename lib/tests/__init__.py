"""
GPU Validation Test Suite - Test Functions

All 9 test cases for GPU validation:
1. GPU Detection and Identification
2. Initial Health Status
3. Connectivity and Topology
4. HBM Memory Allocation and Data Integrity
5. Basic Compute Functionality
6. ECC Status Monitoring
7. Stability Under Sustained Load
8. Multi-GPU Communication
9. HBM Bandwidth Benchmark
"""

from .base import (
    test_gpu_detection,
    test_health_status,
    test_topology,
)

from .hbm import (
    test_hbm_memory,
    test_hbm_bandwidth,
)

from .compute_stress import (
    test_compute,
    test_ecc_status,
    test_stability,
    test_multi_gpu,
)


# All tests in order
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


__all__ = [
    # Individual tests
    "test_gpu_detection",
    "test_health_status",
    "test_topology",
    "test_hbm_memory",
    "test_compute",
    "test_ecc_status",
    "test_stability",
    "test_multi_gpu",
    "test_hbm_bandwidth",
    # Tests list
    "all_tests",
]
