"""
Utility functions for GPU Validation Suite.
"""

import io
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .config import TestStatus, TestResult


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
        # Default to 'runs' subdirectory of package location
        base_dir = Path(__file__).parent.parent / "runs"
    else:
        base_dir = Path(base_dir)
    
    output_dir = base_dir / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return output_dir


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
