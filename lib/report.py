"""
HTML report generation for GPU Validation Suite.
"""

from datetime import datetime

from .config import TestStatus, TestConfig


def generate_html_report(
    results: list,
    config: TestConfig,
    output_file: str,
    start_time: datetime,
    end_time: datetime,
    critical_error: str = None
):
    """Generate an HTML report of test results."""
    
    # Count statuses
    passed = sum(1 for r in results if r.status == TestStatus.PASS)
    failed = sum(1 for r in results if r.status == TestStatus.FAIL)
    warned = sum(1 for r in results if r.status == TestStatus.WARN)
    skipped = sum(1 for r in results if r.status == TestStatus.SKIP)
    critical = sum(1 for r in results if r.status == TestStatus.CRITICAL)
    not_run = sum(1 for r in results if r.status == TestStatus.NOT_RUN)
    
    total_duration = (end_time - start_time).total_seconds()
    
    # Determine overall status
    if critical > 0:
        overall_status = "CRITICAL"
        overall_color = "#dc3545"
    elif failed > 0:
        overall_status = "FAIL"
        overall_color = "#dc3545"
    elif warned > 0:
        overall_status = "PASS (with warnings)"
        overall_color = "#ffc107"
    else:
        overall_status = "PASS"
        overall_color = "#28a745"
    
    # Status colors
    status_colors = {
        TestStatus.PASS: "#28a745",
        TestStatus.FAIL: "#dc3545",
        TestStatus.WARN: "#ffc107",
        TestStatus.SKIP: "#6c757d",
        TestStatus.CRITICAL: "#dc3545",
        TestStatus.NOT_RUN: "#6c757d",
    }
    
    html = _generate_html_header(start_time, end_time, overall_color, overall_status)
    
    # Critical error alert
    if critical_error:
        html += f'''
        <div class="critical-alert">
            <h3>⚠️ Critical Error</h3>
            <p>{critical_error}</p>
        </div>
'''
    
    # Overall status and summary
    html += _generate_summary_section(
        overall_status, total_duration, len(results),
        passed, failed, warned, skipped, critical
    )
    
    # Configuration section
    html += _generate_config_section(config)
    
    # GPU metrics summary
    html += _generate_metrics_summary(results)
    
    # Test results section
    html += _generate_test_results_section(results, status_colors)
    
    # Detailed metrics table
    html += _generate_detailed_metrics_table(results, status_colors)
    
    # Full logs section
    html += _generate_logs_section(results, status_colors)
    
    # Footer
    html += '''
        <div class="footer">
            <p>GPU Validation Suite - Generated automatically</p>
        </div>
    </div>
</body>
</html>
'''
    
    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"\nHTML report saved to: {output_file}")


def _generate_html_header(start_time, end_time, overall_color, overall_status):
    """Generate HTML header and styles."""
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GPU Validation Report - {start_time.strftime('%Y-%m-%d %H:%M')}</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .header h1 {{
            font-size: 2em;
            margin-bottom: 10px;
        }}
        .header .subtitle {{
            opacity: 0.8;
            font-size: 1.1em;
        }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }}
        .summary-card {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .summary-card h3 {{
            font-size: 0.9em;
            color: #666;
            text-transform: uppercase;
            margin-bottom: 5px;
        }}
        .summary-card .value {{
            font-size: 2em;
            font-weight: bold;
        }}
        .overall-status {{
            background: white;
            border-radius: 10px;
            padding: 25px;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            border-left: 5px solid {overall_color};
        }}
        .overall-status h2 {{
            color: {overall_color};
            font-size: 1.5em;
        }}
        .config-section {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .config-section h2 {{
            margin-bottom: 15px;
            color: #333;
        }}
        .config-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 10px;
        }}
        .config-item {{
            padding: 10px;
            background: #f8f9fa;
            border-radius: 5px;
        }}
        .config-item label {{
            font-size: 0.8em;
            color: #666;
            display: block;
        }}
        .config-item span {{
            font-weight: 600;
        }}
        .results-section {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .results-section h2 {{
            margin-bottom: 20px;
        }}
        .test-result {{
            border: 1px solid #e9ecef;
            border-radius: 8px;
            margin-bottom: 15px;
            overflow: hidden;
        }}
        .test-header {{
            padding: 15px 20px;
            background: #f8f9fa;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
        }}
        .test-header:hover {{
            background: #e9ecef;
        }}
        .test-name {{
            font-weight: 600;
            font-size: 1.1em;
        }}
        .test-status {{
            padding: 5px 15px;
            border-radius: 20px;
            color: white;
            font-weight: 600;
            font-size: 0.9em;
        }}
        .test-meta {{
            font-size: 0.85em;
            color: #666;
            margin-top: 5px;
        }}
        .test-details {{
            padding: 20px;
            background: #fafafa;
            border-top: 1px solid #e9ecef;
            font-family: 'Consolas', 'Monaco', monospace;
            font-size: 0.9em;
            white-space: pre-wrap;
            overflow-x: auto;
        }}
        .status-pass {{ background-color: #28a745; }}
        .status-fail {{ background-color: #dc3545; }}
        .status-warn {{ background-color: #ffc107; color: #333; }}
        .status-skip {{ background-color: #6c757d; }}
        .status-critical {{ background-color: #dc3545; }}
        .status-not-run {{ background-color: #6c757d; }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.9em;
        }}
        .critical-alert {{
            background: #dc3545;
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .critical-alert h3 {{
            margin-bottom: 10px;
        }}
        @media (max-width: 768px) {{
            .summary-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>NVIDIA GPU Validation Test Report</h1>
            <div class="subtitle">
                Generated: {end_time.strftime('%Y-%m-%d %H:%M:%S')}
            </div>
        </div>
'''


def _generate_summary_section(overall_status, total_duration, total_tests,
                               passed, failed, warned, skipped, critical):
    """Generate overall status and summary cards."""
    return f'''
        <div class="overall-status">
            <h2>Overall Result: {overall_status}</h2>
            <p>Duration: {total_duration:.1f} seconds</p>
        </div>

        <div class="summary-grid">
            <div class="summary-card">
                <h3>Total Tests</h3>
                <div class="value">{total_tests}</div>
            </div>
            <div class="summary-card">
                <h3>Passed</h3>
                <div class="value" style="color: #28a745;">{passed}</div>
            </div>
            <div class="summary-card">
                <h3>Failed</h3>
                <div class="value" style="color: #dc3545;">{failed}</div>
            </div>
            <div class="summary-card">
                <h3>Warnings</h3>
                <div class="value" style="color: #ffc107;">{warned}</div>
            </div>
            <div class="summary-card">
                <h3>Skipped</h3>
                <div class="value" style="color: #6c757d;">{skipped}</div>
            </div>
            <div class="summary-card">
                <h3>Critical</h3>
                <div class="value" style="color: #dc3545;">{critical}</div>
            </div>
        </div>
'''


def _generate_config_section(config):
    """Generate configuration section."""
    return f'''
        <div class="config-section">
            <h2>Test Configuration</h2>
            <div class="config-grid">
                <div class="config-item">
                    <label>Expected GPU Count</label>
                    <span>{config.expected_gpu_count}</span>
                </div>
                <div class="config-item">
                    <label>Expected GPU Model</label>
                    <span>{config.expected_gpu_model}</span>
                </div>
                <div class="config-item">
                    <label>HBM Test Size</label>
                    <span>{config.hbm_test_size_gib} GiB</span>
                </div>
                <div class="config-item">
                    <label>HBM Test Passes</label>
                    <span>{config.hbm_test_passes}</span>
                </div>
                <div class="config-item">
                    <label>HBM Progressive</label>
                    <span>{'Yes' if config.hbm_progressive else 'No'}</span>
                </div>
                <div class="config-item">
                    <label>HBM Endurance</label>
                    <span>{'Yes' if config.hbm_endurance else 'No'}</span>
                </div>
                <div class="config-item">
                    <label>Stress Duration</label>
                    <span>{config.stress_duration_minutes} min</span>
                </div>
                <div class="config-item">
                    <label>Warning Temp</label>
                    <span>{config.temperature_limit_c}°C</span>
                </div>
                <div class="config-item">
                    <label>Critical Temp</label>
                    <span>{config.critical_temp_limit_c}°C</span>
                </div>
            </div>
        </div>
'''


def _generate_metrics_summary(results):
    """Generate GPU metrics summary section."""
    # Calculate overall peak metrics across all tests
    peak_temp = None
    peak_power = None
    peak_util = None
    peak_mem = None
    mem_total = None
    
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
            if result.metrics_peak.memory_total_gib is not None:
                mem_total = result.metrics_peak.memory_total_gib
    
    # Build metrics summary cards
    temp_color = "#28a745"
    if peak_temp and peak_temp > 75:
        temp_color = "#ffc107"
    if peak_temp and peak_temp > 83:
        temp_color = "#dc3545"
    
    mem_display = "N/A"
    if peak_mem:
        if mem_total:
            mem_display = f"{peak_mem:.1f} / {mem_total:.0f} GiB"
        else:
            mem_display = f"{peak_mem:.1f} GiB"
    
    return f'''
        <div class="config-section">
            <h2>GPU Metrics Summary</h2>
            <div class="summary-grid">
                <div class="summary-card">
                    <h3>🌡️ Peak Temperature</h3>
                    <div class="value" style="color: {temp_color};">{f"{peak_temp:.0f}°C" if peak_temp else "N/A"}</div>
                </div>
                <div class="summary-card">
                    <h3>⚡ Peak Power</h3>
                    <div class="value">{f"{peak_power:.0f}W" if peak_power else "N/A"}</div>
                </div>
                <div class="summary-card">
                    <h3>📊 Peak Utilization</h3>
                    <div class="value">{f"{peak_util:.0f}%" if peak_util else "N/A"}</div>
                </div>
                <div class="summary-card">
                    <h3>💾 Peak Memory</h3>
                    <div class="value">{mem_display}</div>
                </div>
            </div>
        </div>
'''


def _generate_test_results_section(results, status_colors):
    """Generate test results with expandable details."""
    html = '''
        <div class="results-section">
            <h2>Test Results</h2>
'''
    
    for i, result in enumerate(results, 1):
        status_class = f"status-{result.status.value.lower().replace(' ', '-')}"
        
        # Escape HTML in details
        details_escaped = (result.details or "No details available").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        setup_badge = "" if result.setup_passed else '<span style="color: #dc3545; margin-left: 10px;">[Setup Failed]</span>'
        teardown_badge = "" if result.teardown_passed else '<span style="color: #dc3545; margin-left: 10px;">[Teardown Failed]</span>'
        
        # Build metrics display for header
        metrics_html = ""
        if result.metrics_peak:
            metrics_parts = []
            if result.metrics_peak.temperature_c is not None:
                temp = result.metrics_peak.temperature_c
                temp_color = "#28a745"
                if temp > 75:
                    temp_color = "#ffc107"
                if temp > 83:
                    temp_color = "#dc3545"
                metrics_parts.append(f'<span style="color: {temp_color};">🌡️ {temp:.0f}°C</span>')
            if result.metrics_peak.power_w is not None:
                metrics_parts.append(f'⚡ {result.metrics_peak.power_w:.0f}W')
            if result.metrics_peak.utilization_pct is not None:
                metrics_parts.append(f'📊 {result.metrics_peak.utilization_pct:.0f}%')
            if result.metrics_peak.memory_used_gib is not None:
                metrics_parts.append(f'💾 {result.metrics_peak.memory_used_gib:.1f} GiB')
            if metrics_parts:
                metrics_html = f' | {" | ".join(metrics_parts)}'
        
        # Build detailed metrics table
        metrics_table_html = _generate_metrics_table(result)
        
        # Logs section with collapsible details
        logs_html = f'''
            <div style="margin-top: 10px;">
                <div style="cursor: pointer; padding: 8px; background: #e9ecef; border-radius: 4px; font-weight: bold;" 
                     onclick="var content = this.nextElementSibling; content.style.display = content.style.display === 'none' ? 'block' : 'none'; this.querySelector('span').textContent = content.style.display === 'none' ? '▶' : '▼';">
                    <span>▶</span> 📋 Test Logs
                </div>
                <div style="display: none; margin-top: 8px; padding: 10px; background: #f8f9fa; border-radius: 4px; border-left: 3px solid #007bff;">
                    <pre style="margin: 0; white-space: pre-wrap; word-wrap: break-word; font-family: 'Consolas', 'Monaco', monospace; font-size: 12px; line-height: 1.4;">{details_escaped}</pre>
                </div>
            </div>
'''
        
        html += f'''
            <div class="test-result">
                <div class="test-header" onclick="var details = this.parentElement.querySelector('.test-details'); details.style.display = details.style.display === 'none' ? 'block' : 'none';">
                    <div>
                        <div class="test-name">Test {i}: {result.name}{setup_badge}{teardown_badge}</div>
                        <div class="test-meta">Duration: {result.duration:.2f}s{metrics_html}</div>
                    </div>
                    <span class="test-status {status_class}">{result.status.value}</span>
                </div>
                <div class="test-details" style="display: none;">
                    {metrics_table_html}
                    {logs_html}
                </div>
            </div>
'''
    
    html += '</div>'
    return html


def _generate_metrics_table(result):
    """Generate detailed metrics table for a test result."""
    if not (result.metrics_peak or result.metrics_min):
        return ""
    
    def get_val(metrics, attr, fmt=".0f"):
        if metrics and getattr(metrics, attr) is not None:
            val = getattr(metrics, attr)
            return f"{val:{fmt}}"
        return "-"
    
    def get_temp_style(metrics):
        if metrics and metrics.temperature_c is not None:
            temp = metrics.temperature_c
            if temp > 83:
                return "color: #dc3545; font-weight: bold;"
            if temp > 75:
                return "color: #ffc107;"
        return ""
    
    return f'''
        <div style="margin: 10px 0; padding: 10px; background: #f8f9fa; border-radius: 4px;">
            <strong>📊 Metrics (Min / Max / Peak)</strong>
            <table style="width: 100%; margin-top: 8px; border-collapse: collapse; font-size: 13px;">
                <thead>
                    <tr style="background: #e9ecef;">
                        <th style="padding: 6px; text-align: left; border: 1px solid #dee2e6;">Metric</th>
                        <th style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">Min</th>
                        <th style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">Max</th>
                        <th style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">Peak</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="padding: 6px; border: 1px solid #dee2e6;">🌡️ Temperature (°C)</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'temperature_c')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6; {get_temp_style(result.metrics_peak)}">{get_val(result.metrics_peak, 'temperature_c')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6; {get_temp_style(result.metrics_peak)}">{get_val(result.metrics_peak, 'temperature_c')}</td>
                    </tr>
                    <tr>
                        <td style="padding: 6px; border: 1px solid #dee2e6;">⚡ Power (W)</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'power_w')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'power_w')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'power_w')}</td>
                    </tr>
                    <tr>
                        <td style="padding: 6px; border: 1px solid #dee2e6;">📊 Utilization (%)</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'utilization_pct')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'utilization_pct')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'utilization_pct')}</td>
                    </tr>
                    <tr>
                        <td style="padding: 6px; border: 1px solid #dee2e6;">💾 Memory (GiB)</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_min, 'memory_used_gib', '.1f')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'memory_used_gib', '.1f')}</td>
                        <td style="padding: 6px; text-align: right; border: 1px solid #dee2e6;">{get_val(result.metrics_peak, 'memory_used_gib', '.1f')}</td>
                    </tr>
                </tbody>
            </table>
        </div>
'''


def _generate_detailed_metrics_table(results, status_colors):
    """Generate detailed metrics comparison table."""
    html = '''
        <div class="config-section">
            <h2>Detailed Metrics by Test (Min / Max)</h2>
            <table style="width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px;">
                <thead>
                    <tr style="background: #f5f5f5;">
                        <th style="padding: 10px; text-align: left; border-bottom: 2px solid #ddd;" rowspan="2">Test</th>
                        <th style="padding: 10px; text-align: right; border-bottom: 2px solid #ddd;" rowspan="2">Duration</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Temp (°C)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Power (W)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Utilization (%)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 1px solid #ddd;" colspan="2">Memory (GiB)</th>
                        <th style="padding: 10px; text-align: center; border-bottom: 2px solid #ddd;" rowspan="2">Status</th>
                    </tr>
                    <tr style="background: #f5f5f5;">
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Min</th>
                        <th style="padding: 6px; text-align: right; border-bottom: 2px solid #ddd;">Max</th>
                    </tr>
                </thead>
                <tbody>
'''
    
    for i, result in enumerate(results, 1):
        status_color = status_colors.get(result.status, "#6c757d")
        
        def get_metric(metrics, attr, fmt=".0f"):
            if metrics and getattr(metrics, attr) is not None:
                return f"{getattr(metrics, attr):{fmt}}"
            return "-"
        
        temp_min = get_metric(result.metrics_min, 'temperature_c')
        power_min = get_metric(result.metrics_min, 'power_w')
        util_min = get_metric(result.metrics_min, 'utilization_pct')
        mem_min = get_metric(result.metrics_min, 'memory_used_gib', '.1f')
        
        temp_max = get_metric(result.metrics_peak, 'temperature_c')
        power_max = get_metric(result.metrics_peak, 'power_w')
        util_max = get_metric(result.metrics_peak, 'utilization_pct')
        mem_max = get_metric(result.metrics_peak, 'memory_used_gib', '.1f')
        
        temp_max_style = ""
        if result.metrics_peak and result.metrics_peak.temperature_c is not None:
            temp = result.metrics_peak.temperature_c
            if temp > 83:
                temp_max_style = "color: #dc3545; font-weight: bold;"
            elif temp > 75:
                temp_max_style = "color: #ffc107;"
        
        html += f'''
                    <tr>
                        <td style="padding: 8px; border-bottom: 1px solid #ddd;">{i}. {result.name}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{result.duration:.2f}s</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{temp_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd; {temp_max_style}">{temp_max}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{power_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{power_max}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{util_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{util_max}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{mem_min}</td>
                        <td style="padding: 8px; text-align: right; border-bottom: 1px solid #ddd;">{mem_max}</td>
                        <td style="padding: 8px; text-align: center; border-bottom: 1px solid #ddd; color: {status_color}; font-weight: bold;">{result.status.value}</td>
                    </tr>
'''
    
    html += '''
                </tbody>
            </table>
        </div>
'''
    return html


def _generate_logs_section(results, status_colors):
    """Generate full execution logs section."""
    html = '''
        <div class="config-section">
            <h2>📋 Full Execution Logs</h2>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                <p style="color: #666; margin: 0;">Click on test headers to expand/collapse detailed logs.</p>
                <div>
                    <button onclick="document.querySelectorAll('.log-content').forEach(el => el.style.display = 'block')" 
                            style="padding: 6px 12px; margin-right: 8px; cursor: pointer; border: 1px solid #ddd; border-radius: 4px; background: #f8f9fa;">
                        📂 Expand All
                    </button>
                    <button onclick="document.querySelectorAll('.log-content').forEach(el => el.style.display = 'none')" 
                            style="padding: 6px 12px; cursor: pointer; border: 1px solid #ddd; border-radius: 4px; background: #f8f9fa;">
                        📁 Collapse All
                    </button>
                </div>
            </div>
'''
    
    for i, result in enumerate(results, 1):
        status_color = status_colors.get(result.status, "#6c757d")
        details_escaped = (result.details or "No details available").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        # Build metrics info for log header
        metrics_info = ""
        if result.metrics_before and result.metrics_before.timestamp:
            start_ts = datetime.fromtimestamp(result.metrics_before.timestamp).strftime("%H:%M:%S")
            metrics_info += f" | Started: {start_ts}"
        if result.metrics_after and result.metrics_after.timestamp:
            end_ts = datetime.fromtimestamp(result.metrics_after.timestamp).strftime("%H:%M:%S")
            metrics_info += f" | Ended: {end_ts}"
        
        # Build before/after metrics comparison
        metrics_comparison = ""
        if result.metrics_before or result.metrics_after:
            metrics_comparison = "\n\n--- GPU Metrics ---"
            if result.metrics_before:
                mb = result.metrics_before
                metrics_comparison += f"\nBefore: Temp={mb.temperature_c or 'N/A'}°C, Power={mb.power_w or 'N/A'}W, Util={mb.utilization_pct or 'N/A'}%, Mem={f'{mb.memory_used_gib:.1f}' if mb.memory_used_gib else 'N/A'} GiB"
            if result.metrics_after:
                ma = result.metrics_after
                metrics_comparison += f"\nAfter:  Temp={ma.temperature_c or 'N/A'}°C, Power={ma.power_w or 'N/A'}W, Util={ma.utilization_pct or 'N/A'}%, Mem={f'{ma.memory_used_gib:.1f}' if ma.memory_used_gib else 'N/A'} GiB"
            if result.metrics_peak:
                mp = result.metrics_peak
                metrics_comparison += f"\nPeak:   Temp={mp.temperature_c or 'N/A'}°C, Power={mp.power_w or 'N/A'}W, Util={mp.utilization_pct or 'N/A'}%, Mem={f'{mp.memory_used_gib:.1f}' if mp.memory_used_gib else 'N/A'} GiB"
        
        metrics_comparison_escaped = metrics_comparison.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        html += f'''
            <div style="margin-bottom: 10px; border: 1px solid #e9ecef; border-radius: 8px; overflow: hidden;">
                <div style="background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); padding: 12px 15px; cursor: pointer; display: flex; justify-content: space-between; align-items: center;" 
                     onclick="var el = this.nextElementSibling; el.style.display = el.style.display === 'none' ? 'block' : 'none';">
                    <div>
                        <strong>Test {i}: {result.name}</strong>
                        <span style="color: #666; font-size: 0.9em;">{metrics_info}</span>
                    </div>
                    <span style="background: {status_color}; color: white; padding: 3px 12px; border-radius: 12px; font-size: 0.85em;">{result.status.value}</span>
                </div>
                <div class="log-content" style="display: none; padding: 15px; background: #1e1e1e; color: #d4d4d4; font-family: 'Consolas', 'Monaco', 'Courier New', monospace; font-size: 0.85em; white-space: pre-wrap; overflow-x: auto; max-height: 500px; overflow-y: auto;">Duration: {result.duration:.2f}s

{details_escaped}{metrics_comparison_escaped}</div>
            </div>
'''
    
    html += '</div>'
    return html
