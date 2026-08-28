# NVIDIA GPU Validation Test Suite

Automated test suite for NVIDIA GPU (H200) certification and validation, covering all test cases from the validation matrix.

## Project Structure

```
gpu_validation/
├── run_validation.py         # Main entry point (lightweight)
├── gpu_validation_suite.py   # Legacy standalone script
├── README.md                 # This file
├── lib/                      # Library modules
│   ├── __init__.py           # Package exports
│   ├── config.py             # TestStatus, TestConfig, TestResult, GPUMetrics
│   ├── utils.py              # TeeLogger, run_command, print_* functions
│   ├── metrics.py            # GPU metrics capture, temperature monitoring
│   ├── runner.py             # Test runner, setup/teardown
│   ├── report.py             # HTML report generation
│   └── tests/                # Test implementations
│       ├── __init__.py       # all_tests list
│       ├── base.py           # Tests 1-3 (Detection, Health, Topology)
│       ├── hbm.py            # Tests 4, 9 (HBM Memory, Bandwidth)
│       └── compute_stress.py # Tests 5-8 (Compute, ECC, Stability, Multi-GPU)
└── runs/                     # Output directory (auto-created)
    └── 2026-08-28_11-40-41/  # Timestamped run folders
        ├── console.log
        ├── report.html
        ├── summary.json
        └── test_logs/
```

## Features

- **Setup/Teardown**: Each test has automatic setup and teardown phases
- **Test Isolation**: Failed tests don't affect other tests - execution continues
- **Critical Error Detection**: System-level problems (driver crash, GPU failure) stop all testing
- **Resource Cleanup**: GPU memory and CUDA cache cleared between tests
- **Health Monitoring**: System health checked before and between tests
- **Metrics Capture**: All tests capture min/max GPU metrics (temperature, power, utilization, memory)
- **Modular Design**: Organized into reusable library modules for easy maintenance

## Metrics Captured Per Test

Every test captures and reports GPU metrics before, during, and after execution:

| Metric | Description | Units |
|--------|-------------|-------|
| **Temperature** | GPU die temperature (min/max/peak) | °C |
| **Power** | GPU power draw (min/max/peak) | Watts |
| **Utilization** | GPU compute utilization (min/max/peak) | % |
| **Memory** | GPU memory used (min/max/peak) | GiB |

Sample output at end of each test:
```
Peak: Temp: 49°C | Power: 372W | Util: 100% | Mem: 90.6 GiB
```

For long-running tests (HBM, Stability), periodic status updates are shown:
```
[Status: 48°C, 371W]
Progress: 65s / 600s | Temp: 78°C | Power: 392W | Util: 100% | Remaining: 535s
```

## Test Cases

| ID | Test Name | Description |
|----|-----------|-------------|
| 1 | GPU Detection | Verify all GPUs detected, model matches, driver works |
| 2 | Health Status | Check temperature, clocks, power, memory, ECC status |
| 3 | Topology | Verify PCIe/NVLink connectivity and topology |
| 4 | HBM Memory | Pattern write/read verification, ECC monitoring |
| 5 | Compute | Vector addition, matrix multiplication (FP32/FP16/BF16) |
| 6 | ECC Status | Monitor ECC errors before/after workload |
| 7 | Stability | Sustained high-load stress test with monitoring |
| 8 | Multi-GPU | Peer-to-peer transfer, collective workload |
| 9 | HBM Bandwidth | Measure raw HBM read/write bandwidth vs theoretical peak |

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch with CUDA support
- NVIDIA driver with `nvidia-smi`

```bash
# Create virtual environment
python3 -m venv ~/gpu-test-env
source ~/gpu-test-env/bin/activate

# Install PyTorch with CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy
```

### Running the Validation Suite

From the `gpu_validation/` directory:

```bash
cd gpu_validation

# Run all tests (uses endurance mode for HBM test by default)
python run_validation.py

# Run specific tests (uses standard HBM mode)
python run_validation.py --tests 1 2 3

# HBM endurance test
python run_validation.py --tests 4 --hbm-endurance

# 8-GPU H200 server validation with HTML report
python run_validation.py --gpu-count 8 --gpu-model H200 --output report.html

# Show all options
python run_validation.py --help
```

### Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `--tests` | all | Test IDs to run (1-9) |
| `--gpu-count` | 1 | Expected number of GPUs |
| `--gpu-model` | H200 | Expected GPU model substring |
| `--hbm-size` | 10 | HBM test size in GiB |
| `--hbm-passes` | 1 | Number of HBM test passes |
| `--hbm-progressive` | off | Progressive test: 10 → 50 → 100 GiB |
| `--hbm-endurance` | **on** (full suite) | Endurance test: ~70% HBM × 10 passes |
| `--stress-minutes` | 30 | Stress test duration |
| `--temp-limit` | 83 | Warning temperature limit (°C) |
| `--critical-temp` | 90 | Critical temp limit - stops ALL tests |
| `--output` | none | Generate HTML report (e.g., `report.html`) |
| `--output-dir` | `./runs` | Base directory for timestamped output |
| `--no-logs` | off | Disable automatic log directory creation |
| `-v, --verbose` | off | Verbose output |

### Examples

```bash
# Progressive HBM test (10 → 50 → 100 GiB)
python run_validation.py --tests 4 --hbm-progressive

# Endurance HBM test (~4 TB coverage)
python run_validation.py --tests 4 --hbm-endurance

# Custom HBM test (64 GiB, 5 passes)
python run_validation.py --tests 4 --hbm-size 64 --hbm-passes 5

# 4-hour burn-in stress test
python run_validation.py --tests 7 --stress-minutes 240

# Quick validation (skip stress test)
python run_validation.py --tests 1 2 3 4 5 6

# Multi-GPU only
python run_validation.py --tests 8 --gpu-count 8

# Full validation with HTML report
python run_validation.py --gpu-count 8 --hbm-endurance --output validation_report.html
```

## Test Descriptions

### Tests Executed as Part of the Suite

The following tests are executed sequentially when running the full validation suite:

#### Test 1: GPU Detection and Identification
**Purpose**: Verify all NVIDIA GPUs are detected and correctly identified.

| Aspect | Details |
|--------|---------|
| **Workload** | None (query only) |
| **Verifies Results** | No |
| **Duration** | < 5 seconds || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) |
**Steps**:
- Runs `nvidia-smi -L` to list all GPUs
- Queries GPU index, name, UUID, driver version, and memory via `nvidia-smi --query-gpu`
- Compares detected GPU count and model against expected values

**Pass Criteria**: All expected GPUs detected, model matches expected (e.g., H200), GPU count matches server configuration, no driver communication errors

---

#### Test 2: Initial Health Status
**Purpose**: Verify the initial health status of each GPU before running intensive tests.

| Aspect | Details |
|--------|---------|
| **Workload** | None (query only) |
| **Verifies Results** | No |
| **Duration** | < 5 seconds || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) |
**Steps**:
- Queries temperature (GPU and HBM), clocks, power draw/limit, memory usage, and ECC counts
- Records baseline values for comparison in later tests
- Flags warnings for temperatures exceeding thresholds

**Pass Criteria**: All GPUs return health information successfully, no critical errors or abnormal hardware status

---

#### Test 3: Connectivity and Topology
**Purpose**: Verify GPU interconnect topology (PCIe and NVLink).

| Aspect | Details |
|--------|---------|
| **Workload** | None (query only) |
| **Verifies Results** | No |
| **Duration** | < 10 seconds || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) |
**Steps**:
- Runs `nvidia-smi topo -m` to get GPU topology matrix
- Runs `nvidia-smi nvlink --status` to check NVLink link states
- Queries PCIe generation and lane width per GPU

**Pass Criteria**: PCIe/NVLink topology matches expected hardware configuration, expected links are active, no unexpected missing connections

---

#### Test 4: HBM Memory Allocation and Data Integrity
**Purpose**: Verify GPU memory can be allocated and data written/read without corruption.

| Aspect | Details |
|--------|---------|
| **Workload** | Memory allocation + pattern write/read |
| **Verifies Results** | **Yes** — compares written patterns to read-back data |
| **Duration** | 1-30 minutes (depends on size/passes) || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) + periodic status |
**Steps**:
1. Records initial ECC error counts
2. Allocates specified HBM region (10 GiB default, up to ~100 GiB)
3. For each pass:
   - Writes test pattern (ZERO `0x00000000`, ONES `0xFFFFFFFF`, AA `0xAAAAAAAA`, 55 `0x55555555`)
   - Reads back entire allocation
   - **Compares read data against expected pattern** — any mismatch = FAIL
4. Records final ECC counts and compares to initial

**Modes**:
- **Standard**: Single size × N passes
- **Progressive**: Tests 10% → 40% → 70% of HBM incrementally
- **Endurance**: ~70% HBM × 10 passes (~4 TB traffic)

**Pass Criteria**: Memory allocation succeeds, **all patterns match exactly on read-back**, no data corruption, no new uncorrectable ECC errors

---

#### Test 5: Basic Compute Functionality
**Purpose**: Verify GPU compute units produce numerically correct results.

| Aspect | Details |
|--------|---------|
| **Workload** | Vector addition, matrix multiplication |
| **Verifies Results** | **Yes** — compares GPU results to CPU reference |
| **Duration** | < 1 minute || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) |
**Steps**:
1. **Vector Addition (FP32, N=1M)**:
   - Creates random vectors A and B on GPU
   - Computes C = A + B on GPU
   - Computes reference on CPU
   - **Compares GPU result to CPU** — max diff must be < 1e-6
2. **Matrix Multiplication (FP32, 2048×2048)**:
   - Creates random matrices A and B
   - Computes C = A × B on GPU
   - Computes reference on CPU using PyTorch
   - **Verifies relative error** < tolerance
3. **Mixed Precision (FP16/BF16)**:
   - Runs GEMM in FP16 and BF16
   - Verifies results against FP32 reference with appropriate tolerance

**Pass Criteria**: All compute results match expected values within numerical tolerance, no CUDA or driver errors

---

#### Test 6: ECC Status Monitoring
**Purpose**: Verify no new memory errors occur during workload execution.

| Aspect | Details |
|--------|---------|
| **Workload** | Runs a brief compute/memory workload |
| **Verifies Results** | No (monitors ECC counters) |
| **Duration** | < 2 minutes || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) |
**Steps**:
1. Queries `nvidia-smi -q -d ECC` for baseline correctable/uncorrectable counts
2. Runs a memory and compute workload to stress the GPU
3. Queries ECC counts again
4. Computes delta (new errors during test)

**Pass Criteria**: No new uncorrectable ECC errors observed, correctable errors within acceptable threshold

---

#### Test 7: Stability Under Sustained Load
**Purpose**: Verify GPU remains stable under prolonged high utilization (burn-in/stress test).

| Aspect | Details |
|--------|---------|
| **Workload** | Continuous compute + memory stress loop |
| **Verifies Results** | **No** — does NOT verify correctness of results |
| **Duration** | 30 minutes default (configurable up to 24+ hours) || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) + live progress every 5s |
> **Note**: This test does NOT verify data integrity or compute correctness. It only checks that the GPU doesn't crash, throttle excessively, or produce hardware errors. For correctness testing, run Tests 4 and 5.

**Steps**:
1. Records baseline temperature, power, and ECC counts
2. Allocates 80% of free GPU memory
3. Runs a tight loop for the configured duration:
   - **Matrix multiplication** (FP16, 4096×4096) — stresses compute units
   - **Memory fill** (`tensor.fill_(iteration)`) — stresses memory bandwidth
   - Results are **not verified** — the goal is sustained load, not correctness
4. Monitors every 5 seconds:
   - Temperature (stops if ≥90°C critical limit)
   - Power draw
   - GPU utilization percentage
5. Checks for ECC errors at end

**What This Test Catches**:
- Thermal throttling or overheating
- GPU crashes or driver failures
- Silent GPU resets (Xid errors)
- Hardware stability issues under load

**What This Test Does NOT Catch**:
- Data corruption (use Test 4)
- Compute errors (use Test 5)

**Pass Criteria**: GPU remains stable throughout test, no crash/hang/unexpected reset, temperature and power remain within limits, no new uncorrectable ECC errors

---

#### Test 8: Multi-GPU Communication
**Purpose**: Verify inter-GPU communication and peer-to-peer transfers work correctly.

| Aspect | Details |
|--------|---------|
| **Workload** | P2P memory transfers, collective operations |
| **Verifies Results** | **Yes** — verifies transferred data matches |
| **Duration** | 1-5 minutes (depends on GPU count) |
| **Requirement** | 2+ GPUs || **Metrics Captured** | Temp, Power, Util, Mem (min/max/peak) per GPU |
**Steps**:
1. Detects all available GPUs
2. **Peer-to-Peer Access Matrix**:
   - Tests `torch.cuda.can_device_access_peer(src, dst)` for all GPU pairs
   - Reports which GPUs can directly access each other's memory
3. **P2P Memory Transfer Test**:
   - Allocates tensor on GPU 0
   - Copies to GPU 1, GPU 2, etc.
   - **Verifies data matches** after each transfer
4. **Collective Workload** (if applicable):
   - Runs operations that require GPU coordination
5. Checks NVLink status after completion

**Pass Criteria**: All GPUs participate successfully, P2P transfers complete without errors, data integrity verified across transfers, expected NVLink paths remain operational

---

#### Test 9: HBM Bandwidth Benchmark
**Purpose**: Measure raw HBM memory bandwidth and compare against theoretical peak.

| Aspect | Details |
|--------|---------|
| **Workload** | Pure memory copy operations (no computation) |
| **Verifies Results** | **Yes** — validates bandwidth meets minimum threshold |
| **Duration** | < 2 minutes |
| **Metrics Captured** | Read/Write bandwidth (TiB/s), % of theoretical peak |

> **Note**: This test measures **raw memory bandwidth**, unlike Test 4 which focuses on data integrity. Use this to verify HBM is performing at rated speed.

**Steps**:
1. Allocates two large buffers (50% of HBM each)
2. **Write Bandwidth Test**:
   - Uses `tensor.copy_()` for pure memory write
   - Measures time for multiple iterations
   - Calculates bandwidth in TiB/s
3. **Read Bandwidth Test**:
   - Uses `tensor.clone()` for pure memory read
   - Measures time for multiple iterations
   - Calculates bandwidth in TiB/s
4. **Copy Bandwidth Test** (Device-to-Device):
   - Copies between two GPU buffers
   - Measures bidirectional bandwidth
5. Compares measured bandwidth against theoretical peak for GPU model

**Theoretical Peak Bandwidth (Reference)**:

| GPU Model | HBM Type | Theoretical Peak |
|-----------|----------|------------------|
| H100 SXM | HBM3 | 3.35 TiB/s |
| H100 PCIe | HBM3 | 2.0 TiB/s |
| H200 SXM | HBM3e | 4.8 TiB/s |
| A100 SXM | HBM2e | 2.0 TiB/s |

**Sample Output**:
```
HBM Bandwidth Benchmark:
  GPU: NVIDIA H200
  HBM: 140 GiB (HBM3e)
  
  Write Bandwidth:  3.85 TiB/s (80.2% of 4.8 TiB/s peak)
  Read Bandwidth:   3.92 TiB/s (81.7% of 4.8 TiB/s peak)
  Copy Bandwidth:   3.78 TiB/s (78.8% of 4.8 TiB/s peak)
  
  Status: PASS (all metrics > 70% of theoretical peak)
```

**What This Test Catches**:
- Degraded HBM performance (faulty memory modules)
- Memory controller issues
- Thermal throttling affecting bandwidth
- PCIe/NVLink bottlenecks (for copy operations)

**Pass Criteria**: 
- Write bandwidth ≥ 70% of theoretical peak
- Read bandwidth ≥ 70% of theoretical peak
- No CUDA errors during benchmark

### Running Individual Tests

The suite supports running individual tests for targeted diagnostics:

#### Quick Pre-flight Checks
Run individual tests from the suite for quick diagnostics:

```bash
# Quick GPU health check (detection + health status only)
python run_validation.py --tests 1 2

# Memory-only validation
python run_validation.py --tests 4 --hbm-size 10

# Compute verification only
python run_validation.py --tests 5

# Topology check for multi-GPU systems
python run_validation.py --tests 3 8 --gpu-count 8
```

#### Extended Stress Testing
For burn-in or certification requiring extended duration:

```bash
# 4-hour stress test
python run_validation.py --tests 7 --stress-minutes 240

# 24-hour burn-in with endurance HBM test
python run_validation.py --tests 4 7 --hbm-endurance --stress-minutes 1440
```

#### Custom HBM Coverage Tests
For specific memory coverage requirements:

```bash
# Maximum HBM test (system auto-calculates safe maximum)
python run_validation.py --tests 4 --hbm-progressive

# High-traffic endurance (~4 TB memory traffic)
python run_validation.py --tests 4 --hbm-endurance

# Custom size with multiple passes
python run_validation.py --tests 4 --hbm-size 80 --hbm-passes 20
```

## Requirements

- Python 3.8+
- PyTorch with CUDA support
- NVIDIA driver with `nvidia-smi`

## Installation

```bash
# Create virtual environment
python3 -m venv ~/gpu-test-env
source ~/gpu-test-env/bin/activate

# Install PyTorch with CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy
```

### Verify Installation

```bash
# Check NVIDIA driver
nvidia-smi

# Check PyTorch + CUDA
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Check HBM capacity
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'HBM: {t/1024**3:.0f} GiB')"
```

### Remote Server Setup

```bash
# SSH to GPU server
ssh user@gpu-server

# Copy gpu_validation directory to server
scp -r gpu_validation/ user@gpu-server:~/

# Then run installation steps above
```

### Cleanup

```bash
# Deactivate virtual environment
deactivate

# Remove virtual environment (optional)
rm -rf ~/gpu-test-env
```

## Usage

### Run All Tests

```bash
python run_validation.py
```

### Run Specific Tests

```bash
# Run only detection and health tests
python run_validation.py --tests 1 2

# Run memory and compute tests
python run_validation.py --tests 4 5
```

### Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `--tests` | all | Test IDs to run (1-9) |
| `--gpu-count` | 1 | Expected number of GPUs |
| `--gpu-model` | H200 | Expected GPU model substring |
| `--hbm-size` | 10 | HBM test size in GiB |
| `--hbm-passes` | 1 | Number of HBM test passes |
| `--hbm-progressive` | off | Progressive test: 10 → 50 → 100 GiB |
| `--hbm-endurance` | **on** (full suite) | Endurance test: ~70% HBM × 10 passes |
| `--stress-minutes` | 30 | Stress test duration |
| `--temp-limit` | 83 | Warning temperature limit (°C) |
| `--critical-temp` | 90 | Critical temp limit - stops ALL tests |
| `--output` | none | Generate HTML report (e.g., `report.html`) |
| `--output-dir` | `./runs` | Base directory for timestamped output |
| `--no-logs` | off | Disable automatic log directory creation |
| `-v, --verbose` | off | Verbose output |

### Output Directory Structure

By default, each run creates a timestamped directory under `./runs/` containing all logs and reports:

```
runs/
└── 2026-08-28_11-40-41/
    ├── console.log      # Full console output
    ├── stderr.log       # Error output (if any)
    ├── report.html      # HTML test report
    ├── summary.json     # Machine-readable summary
    └── test_logs/       # Individual test details
        ├── GPU_Detection.log
        ├── Initial_Health.log
        ├── HBM_Memory.log
        └── ...
```

**Output Files:**

| File | Description |
|------|-------------|
| `console.log` | Complete console output with timestamps |
| `stderr.log` | Any error messages |
| `report.html` | Visual HTML report with test results, metrics, and logs |
| `summary.json` | Machine-readable JSON summary for automation |
| `test_logs/*.log` | Per-test details including status, duration, and data |

**Custom Output Directory:**
```bash
# Use custom base directory
python run_validation.py --output-dir /path/to/logs

# Creates: /path/to/logs/2026-08-28_11-40-41/
```

**Disable Automatic Logging:**
```bash
# Only generate HTML report without timestamp directory
python run_validation.py --no-logs --output report.html
```

### HBM Test Modes

Tests automatically adjust sizes based on detected HBM capacity (with 5 GiB safety margin).

> **Note**: When running the **full suite** (all tests), **Endurance Mode** is used by default for maximum coverage. When running Test 4 individually (`--tests 4`), Standard Mode is used unless you specify `--hbm-progressive` or `--hbm-endurance`.

**Standard Mode** (default for `--tests 4`):
```bash
python run_validation.py --tests 4 --hbm-size 10 --hbm-passes 1
# Auto-caps to available HBM if requested size exceeds capacity
```

**Progressive Mode** - incrementally tests larger allocations:
```bash
python run_validation.py --tests 4 --hbm-progressive
# Auto-calculates sizes: ~10% → ~40% → ~70% of available HBM
# Example for 140 GiB: 10 → 50 → 90 GiB
# Stops on first failure
```

**Endurance Mode** - thorough coverage (default for full suite):
```bash
python run_validation.py --tests 4 --hbm-endurance
# Uses ~70% of available HBM × 10 passes
# Example for 140 GiB: 90 GiB × 10 passes = ~3.5 TB traffic
```

### Examples

```bash
# 8-GPU H200 server validation
python run_validation.py --gpu-count 8 --gpu-model H200

# Progressive HBM test (10 → 50 → 100 GiB)
python run_validation.py --tests 4 --hbm-progressive

# Endurance HBM test (~4 TB coverage)
python run_validation.py --tests 4 --hbm-endurance

# Custom HBM test (64 GiB, 5 passes)
python run_validation.py --tests 4 --hbm-size 64 --hbm-passes 5

# 4-hour burn-in stress test
python run_validation.py --tests 7 --stress-minutes 240

# Quick validation (skip stress test)
python run_validation.py --tests 1 2 3 4 5 6

# Multi-GPU only
python run_validation.py --tests 8 --gpu-count 8

# Generate HTML report
python run_validation.py --gpu-count 8 --output report.html

# Full validation with HTML report
python run_validation.py --gpu-count 8 --hbm-endurance --output validation_report.html
```

## Output

Each test reports:
- **PASS**: Test completed successfully
- **FAIL**: Test failed (see details)
- **WARN**: Test passed with warnings
- **SKIP**: Test skipped (prerequisites not met)

### Sample Output

```
======================================================================
NVIDIA GPU VALIDATION TEST SUITE
======================================================================
Date: 2026-08-26 10:30:00
Tests to run: 8

----------------------------------------------------------------------
Test 1: GPU Detection
----------------------------------------------------------------------

GPU Detection and Identification: PASS
  Detected GPUs: 8
  GPU 0: NVIDIA H200 (UUID: GPU-xxx)
  ...

----------------------------------------------------------------------
Test 4: HBM Memory
----------------------------------------------------------------------

HBM Memory Allocation and Data Integrity: PASS
  Initial ECC - Corrected: 0, Uncorrected: 0
  Allocating 10.0 GiB...
  Allocation: PASS
  Pass 1/1:
    Pattern ZERO (0x00000000): PASS
    Pattern ONES (0xFFFFFFFF): PASS
    Pattern AA (0xAAAAAAAA): PASS
    Pattern 55 (0x55555555): PASS

======================================================================
TEST SUMMARY
======================================================================
Total: 8
  PASS: 7
  FAIL: 0
  WARN: 1
  SKIP: 0

OVERALL: PASS (with warnings)
```

### HTML Report

Generate a detailed HTML report with `--output report.html`:

```bash
python run_validation.py --gpu-count 8 --hbm-endurance --output validation_report.html
```

#### Report Contents

The HTML report includes:

| Section | Contents |
|---------|----------|
| **Summary** | Overall pass/fail, test count, date/time, GPU configuration |
| **System Info** | GPU model, driver version, CUDA version, HBM capacity |
| **Test Results** | Status (PASS/FAIL/WARN/SKIP) for each test with expandable details |
| **Metrics** | Min/Max/Peak values for temperature, power, utilization, memory per test |
| **Logs** | Full test output and diagnostic logs for each test case |

#### Per-Test Details in Report

Each test case section in the HTML report contains:

1. **Status Badge**: PASS (green), FAIL (red), WARN (yellow), SKIP (blue)
2. **Duration**: Time taken to complete the test
3. **Metrics Table**:
   | Metric | Min | Max | Peak |
   |--------|-----|-----|------|
   | Temperature | 41°C | 78°C | 78°C |
   | Power | 80W | 392W | 392W |
   | Utilization | 0% | 100% | 100% |
   | Memory | 0.6 GiB | 90.6 GiB | 90.6 GiB |
4. **Logs Section**: Expandable panel with full test output including:
   - Step-by-step execution log
   - Pattern test results (for HBM test)
   - Bandwidth measurements
   - ECC error counts (before/after)
   - Warnings and error messages
   - nvidia-smi command outputs

#### Sample HTML Report Structure

```
┌─────────────────────────────────────────────────────────────┐
│  NVIDIA GPU VALIDATION REPORT                               │
│  Date: 2026-08-28 11:40:41 | Duration: 12m 34s              │
│  Overall: PASS (7/8) | Warnings: 1                          │
├─────────────────────────────────────────────────────────────┤
│  System: NVIDIA H200 × 8 | Driver: 555.42.02 | CUDA: 12.4   │
│  HBM: 140 GiB per GPU | PCIe: Gen5 x16                      │
├─────────────────────────────────────────────────────────────┤
│  ▼ Test 1: GPU Detection                         [PASS]     │
│    Duration: 0.04s                                          │
│    ┌─────────────────────────────────────────────────────┐  │
│    │ Metrics: Temp 41°C | Power 80W | Util 2% | Mem 0.6G │  │
│    └─────────────────────────────────────────────────────┘  │
│    ▶ Show Logs                                              │
├─────────────────────────────────────────────────────────────┤
│  ▼ Test 4: HBM Memory                            [PASS]     │
│    Duration: 9.11s                                          │
│    ┌─────────────────────────────────────────────────────┐  │
│    │ Metrics                                             │  │
│    │   Temperature: 41°C → 49°C (peak: 49°C)            │  │
│    │   Power:       94W → 372W (peak: 372W)             │  │
│    │   Memory:      0.6 GiB → 90.6 GiB (peak: 90.6 GiB) │  │
│    │   Bandwidth:   Write 2.80 TiB/s | Read 0.55 TiB/s  │  │
│    └─────────────────────────────────────────────────────┘  │
│    ▼ Logs                                                   │
│    ┌─────────────────────────────────────────────────────┐  │
│    │ Mode: ENDURANCE (90 GiB × 10 passes)               │  │
│    │ Pass 1/10:                                          │  │
│    │   ZERO (0x00000000): PASS | Write: 2.78 TiB/s      │  │
│    │   ONES (0xFFFFFFFF): PASS | Write: 2.80 TiB/s      │  │
│    │   ...                                               │  │
│    │ ECC: Corrected=0→0, Uncorrected=0→0                │  │
│    └─────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│  ▼ Test 7: Stability                             [PASS]     │
│    Duration: 10m 0s                                         │
│    ┌─────────────────────────────────────────────────────┐  │
│    │ Metrics                                             │  │
│    │   Temperature: 47°C → 78°C (peak: 78°C)            │  │
│    │   Power:       94W → 392W (peak: 392W)             │  │
│    │   Utilization: 0% → 100% (sustained: 100%)         │  │
│    └─────────────────────────────────────────────────────┘  │
│    ▼ Logs                                                   │
│    ┌─────────────────────────────────────────────────────┐  │
│    │ Baseline: Temp 47°C, Power 94W, ECC 0              │  │
│    │ Progress log:                                       │  │
│    │   60s: 72°C, 380W, 100%                            │  │
│    │   120s: 76°C, 388W, 100%                           │  │
│    │   ...                                               │  │
│    │ Final: Max Temp 78°C, Max Power 392W, ECC Δ=0      │  │
│    └─────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | All tests passed (or passed with warnings) |
| 1 | One or more tests failed |
| 2 | Critical system error (tests stopped early) |

## Error Handling

### Test Failure vs Critical Error

| Type | Behavior | Examples |
|------|----------|----------|
| **Test Failure** | Test fails, continues to next test | Pattern mismatch, assertion error, timeout |
| **Critical Error** | All tests stop immediately | Driver crash, GPU OOM, CUDA context corruption |

### Critical Errors

The suite detects and stops on these critical system problems:

- **Temperature exceeds 90°C** - Prevents hardware damage
- NVIDIA driver not responding
- GPU hardware failure (pending page retirements)
- CUDA out of memory
- CUDA device-side assertion
- CUDA illegal memory access

### Temperature Monitoring

GPU temperature is monitored during all intensive tests (HBM, Compute, Stability, Multi-GPU):

| Threshold | Behavior |
|-----------|----------|
| **Warning (83°C)** | Test continues, logged as warning |
| **Critical (90°C)** | Test stops immediately, all remaining tests skipped |

This protects hardware from thermal damage during validation.

### Setup/Teardown

Each test executes with:

1. **Setup**: System health check, clear CUDA cache, reset memory stats
2. **Test Execution**: The actual test
3. **Teardown**: Garbage collection, clear CUDA cache, GPU stabilization

If setup fails, the test is marked FAIL but other tests continue.
If teardown fails, it's logged but doesn't affect the test result.

## Pass Criteria

| Test | Pass Criteria |
|------|---------------|
| 1. Detection | All expected GPUs detected, model matches |
| 2. Health | No critical errors, temps within limits |
| 3. Topology | All expected links active |
| 4. HBM Memory | No data corruption, no new ECC errors |
| 5. Compute | Results within numerical tolerance |
| 6. ECC | No new uncorrectable ECC errors |
| 7. Stability | No crashes/resets, temps/power within limits |
| 8. Multi-GPU | All GPUs participate, transfers succeed |
| 9. HBM Bandwidth | Read/Write bandwidth ≥ 70% of theoretical peak |

## Integration with CI/CD

```bash
# Run quick validation, fail on any error
python run_validation.py --tests 1 2 3 4 5 6 || exit 1

# Generate JSON report (future enhancement)
python run_validation.py --output report.json
```

---

## Standalone Script (Legacy)

For environments where you need a single self-contained script without dependencies on the `lib/` modules, use `gpu_validation_suite.py`:

### Prerequisites

- Python 3.8+
- PyTorch with CUDA support
- NVIDIA driver with `nvidia-smi`

### Installation

```bash
# Copy single file to GPU server
scp gpu_validation_suite.py user@gpu-server:~/

# On the server, create virtual environment
python3 -m venv ~/gpu-test-env
source ~/gpu-test-env/bin/activate

# Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy
```

### Usage

```bash
# Run all tests
python gpu_validation_suite.py

# Run specific tests
python gpu_validation_suite.py --tests 1 2 3

# HBM endurance test
python gpu_validation_suite.py --tests 4 --hbm-endurance

# Full validation with HTML report
python gpu_validation_suite.py --gpu-count 8 --output report.html

# Show all options
python gpu_validation_suite.py --help
```

The standalone script accepts the same command-line options as `run_validation.py` and produces identical output. Use the standalone version when:

- Deploying to isolated servers without copying the full `gpu_validation/` directory
- Running in environments where you want a single-file solution
- Quick one-off tests without setting up the modular structure

> **Note**: The standalone script is self-contained (~3500 lines) and does not require the `lib/` directory.
# gpu_validation
