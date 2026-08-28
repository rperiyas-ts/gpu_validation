#!/usr/bin/env python3
"""
NVIDIA GPU Validation Test Suite

Entry point that uses the organized lib/ modules.

Usage:
    python run_validation.py                    # Run all tests (endurance HBM by default)
    python run_validation.py --tests 1 2 3      # Run specific tests
    python run_validation.py --tests 4          # Run HBM test (standard mode)
    python run_validation.py --help             # Show all options

Note: When running the full suite (all tests), HBM endurance mode is enabled
by default for maximum coverage. When running Test 4 individually, standard
mode is used unless --hbm-endurance or --hbm-progressive is specified.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from lib import (
    TestStatus,
    TestConfig,
    TeeLogger,
    setup_output_directory,
    run_all_tests,
    generate_html_report,
)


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
        help="Base directory for timestamped output (default: ./runs)"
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
        
        print(f"{'='*60}")
        print(f"GPU Validation Suite - Run Started")
        print(f"Output Directory: {output_dir}")
        print(f"{'='*60}")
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
