#!/usr/bin/env python3
"""
HTML Report Generator for DGX Spark Benchmark results.

Generates interactive HTML reports with charts and tables.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path


def load_results(results_dir: str) -> dict:
    """Load all benchmark results from a directory."""
    results = {}
    results_path = Path(results_dir)

    if not results_path.exists():
        print(f"Results directory not found: {results_dir}")
        return results

    for json_file in results_path.glob("*.json"):
        if json_file.name == "all_results.json":
            continue
        try:
            with open(json_file) as f:
                data = json.load(f)
                results[json_file.stem] = data
        except Exception as e:
            print(f"Warning: Could not load {json_file}: {e}")

    return results


def generate_html_report(
    results: dict,
    output_path: str,
    title: str = "DGX Spark Benchmark Report",
) -> str:
    """
    Generate HTML report from benchmark results.

    Args:
        results: Dictionary of benchmark results
        output_path: Path to save HTML file
        title: Report title

    Returns:
        Path to generated HTML file
    """
    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #eee;
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        header {{
            text-align: center;
            padding: 40px 0;
            border-bottom: 2px solid #76b900;
            margin-bottom: 40px;
        }}
        h1 {{
            color: #76b900;
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        .subtitle {{
            color: #aaa;
            font-size: 1.1em;
        }}
        .system-info {{
            background: rgba(255,255,255,0.05);
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 30px;
        }}
        .system-info h2 {{
            color: #76b900;
            margin-bottom: 15px;
        }}
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        .info-item {{
            background: rgba(255,255,255,0.03);
            padding: 15px;
            border-radius: 8px;
        }}
        .info-label {{
            color: #888;
            font-size: 0.85em;
            margin-bottom: 5px;
        }}
        .info-value {{
            color: #fff;
            font-size: 1.2em;
            font-weight: 600;
        }}
        .benchmark-section {{
            background: rgba(255,255,255,0.05);
            border-radius: 10px;
            padding: 25px;
            margin-bottom: 30px;
        }}
        .benchmark-section h2 {{
            color: #76b900;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        .chart-container {{
            background: rgba(0,0,0,0.2);
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        th {{
            background: rgba(118, 185, 0, 0.2);
            color: #76b900;
            font-weight: 600;
        }}
        tr:hover {{
            background: rgba(255,255,255,0.05);
        }}
        .metric-good {{
            color: #4ade80;
        }}
        .metric-warning {{
            color: #fbbf24;
        }}
        .metric-bad {{
            color: #f87171;
        }}
        footer {{
            text-align: center;
            padding: 30px 0;
            color: #666;
            border-top: 1px solid rgba(255,255,255,0.1);
            margin-top: 40px;
        }}
        .no-data {{
            color: #888;
            text-align: center;
            padding: 40px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{title}</h1>
            <p class="subtitle">Generated on {timestamp}</p>
        </header>

        {system_info_section}

        {benchmark_sections}

        <footer>
            <p>DGX Spark Benchmark Suite | NVIDIA GB10 GPU</p>
        </footer>
    </div>

    {chart_scripts}
</body>
</html>
"""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Generate system info section
    system_info = ""
    if "all_results" in results and "system_info" in results["all_results"]:
        info = results["all_results"]["system_info"]
        system_info = f"""
        <section class="system-info">
            <h2>System Information</h2>
            <div class="info-grid">
                <div class="info-item">
                    <div class="info-label">GPU</div>
                    <div class="info-value">{info.get('gpu_name', 'N/A')}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">GPU Memory</div>
                    <div class="info-value">{info.get('gpu_memory_total_gb', 'N/A')} GB</div>
                </div>
                <div class="info-item">
                    <div class="info-label">CUDA Version</div>
                    <div class="info-value">{info.get('cuda_version', 'N/A')}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">PyTorch Version</div>
                    <div class="info-value">{info.get('torch_version', 'N/A')}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Driver Version</div>
                    <div class="info-value">{info.get('driver_version', 'N/A')}</div>
                </div>
                <div class="info-item">
                    <div class="info-label">Compute Capability</div>
                    <div class="info-value">{info.get('gpu_compute_capability', 'N/A')}</div>
                </div>
            </div>
        </section>
        """

    # Generate benchmark sections
    sections = []
    chart_scripts = []

    # LLM Inference
    if "llm_inference" in results:
        section, script = generate_llm_section(results["llm_inference"])
        sections.append(section)
        if script:
            chart_scripts.append(script)

    # VLM
    if "vlm_benchmark" in results:
        section, script = generate_vlm_section(results["vlm_benchmark"])
        sections.append(section)
        if script:
            chart_scripts.append(script)

    # Image Generation
    if "image_gen" in results:
        section, script = generate_image_section(results["image_gen"])
        sections.append(section)
        if script:
            chart_scripts.append(script)

    # Audio
    if "audio_benchmark" in results:
        section, script = generate_audio_section(results["audio_benchmark"])
        sections.append(section)
        if script:
            chart_scripts.append(script)

    # Embedding
    if "embedding_benchmark" in results:
        section, script = generate_embedding_section(results["embedding_benchmark"])
        sections.append(section)
        if script:
            chart_scripts.append(script)

    # FP8
    if "fp8_benchmark" in results:
        section, script = generate_fp8_section(results["fp8_benchmark"])
        sections.append(section)
        if script:
            chart_scripts.append(script)

    # Generate final HTML
    html = html_template.format(
        title=title,
        timestamp=timestamp,
        system_info_section=system_info,
        benchmark_sections="\n".join(sections),
        chart_scripts="\n".join(chart_scripts),
    )

    # Write to file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        f.write(html)

    print(f"HTML report generated: {output_path}")
    return str(output_path)


def generate_llm_section(data: dict) -> tuple[str, str]:
    """Generate LLM benchmark section."""
    results = data.get("results", [])
    if not results:
        return '<section class="benchmark-section"><h2>LLM Inference</h2><p class="no-data">No data available</p></section>', ""

    # Generate table
    rows = []
    for r in results:
        rows.append(f"""
            <tr>
                <td>{r.get('model', 'N/A')}</td>
                <td>{r.get('precision', 'N/A').upper()}</td>
                <td>{r.get('prefill_tokens_per_sec', 0):,.0f}</td>
                <td>{r.get('decode_tokens_per_sec', 0):,.0f}</td>
                <td>{r.get('time_to_first_token_ms', 0):.1f}</td>
                <td>{r.get('vram_gb', 0):.1f}</td>
            </tr>
        """)

    section = f"""
    <section class="benchmark-section">
        <h2>LLM Inference Benchmark</h2>
        <div class="chart-container">
            <canvas id="llmChart" height="100"></canvas>
        </div>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Precision</th>
                    <th>Prefill (tok/s)</th>
                    <th>Decode (tok/s)</th>
                    <th>TTFT (ms)</th>
                    <th>VRAM (GB)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </section>
    """

    # Chart data
    models = list(set(r.get("model") for r in results))
    decode_data = {m: 0 for m in models}
    for r in results:
        decode_data[r.get("model")] = max(decode_data[r.get("model")], r.get("decode_tokens_per_sec", 0))

    script = f"""
    <script>
        new Chart(document.getElementById('llmChart'), {{
            type: 'bar',
            data: {{
                labels: {json.dumps(models)},
                datasets: [{{
                    label: 'Decode (tok/s)',
                    data: {json.dumps([decode_data[m] for m in models])},
                    backgroundColor: 'rgba(118, 185, 0, 0.7)',
                    borderColor: 'rgba(118, 185, 0, 1)',
                    borderWidth: 1
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{
                    legend: {{ labels: {{ color: '#eee' }} }}
                }},
                scales: {{
                    y: {{ ticks: {{ color: '#aaa' }}, grid: {{ color: 'rgba(255,255,255,0.1)' }} }},
                    x: {{ ticks: {{ color: '#aaa' }}, grid: {{ color: 'rgba(255,255,255,0.1)' }} }}
                }}
            }}
        }});
    </script>
    """

    return section, script


def generate_vlm_section(data: dict) -> tuple[str, str]:
    """Generate VLM benchmark section."""
    results = data.get("results", [])
    if not results:
        return '<section class="benchmark-section"><h2>Vision Language Model</h2><p class="no-data">No data available</p></section>', ""

    rows = []
    for r in results:
        rows.append(f"""
            <tr>
                <td>{r.get('model', 'N/A')}</td>
                <td>{r.get('precision', 'N/A').upper()}</td>
                <td>{r.get('task', 'N/A')}</td>
                <td>{r.get('tokens_per_sec', 0):.1f}</td>
                <td>{r.get('time_to_first_token_ms', 0):.1f}</td>
                <td>{r.get('vram_gb', 0):.1f}</td>
            </tr>
        """)

    section = f"""
    <section class="benchmark-section">
        <h2>Vision Language Model Benchmark</h2>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Precision</th>
                    <th>Task</th>
                    <th>Tokens/sec</th>
                    <th>TTFT (ms)</th>
                    <th>VRAM (GB)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </section>
    """

    return section, ""


def generate_image_section(data: dict) -> tuple[str, str]:
    """Generate image generation benchmark section."""
    results = data.get("results", [])
    if not results:
        return '<section class="benchmark-section"><h2>Image Generation</h2><p class="no-data">No data available</p></section>', ""

    rows = []
    for r in results:
        rows.append(f"""
            <tr>
                <td>{r.get('model', 'N/A')}</td>
                <td>{r.get('precision', 'N/A').upper()}</td>
                <td>{r.get('resolution', 'N/A')}</td>
                <td>{r.get('seconds_per_image', 0):.2f}</td>
                <td>{r.get('images_per_minute', 0):.1f}</td>
                <td>{r.get('vram_gb', 0):.1f}</td>
            </tr>
        """)

    section = f"""
    <section class="benchmark-section">
        <h2>Image Generation Benchmark</h2>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Precision</th>
                    <th>Resolution</th>
                    <th>sec/image</th>
                    <th>img/min</th>
                    <th>VRAM (GB)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </section>
    """

    return section, ""


def generate_audio_section(data: dict) -> tuple[str, str]:
    """Generate audio benchmark section."""
    results = data.get("results", [])
    if not results:
        return '<section class="benchmark-section"><h2>Audio</h2><p class="no-data">No data available</p></section>', ""

    rows = []
    for r in results:
        rows.append(f"""
            <tr>
                <td>{r.get('model', 'N/A')}</td>
                <td>{r.get('precision', 'N/A').upper()}</td>
                <td>{r.get('audio_duration_sec', r.get('processing_time_sec', 0)):.2f}</td>
                <td>{r.get('rtfx', 0):.2f}x</td>
                <td>{r.get('vram_gb', 0):.1f}</td>
            </tr>
        """)

    section = f"""
    <section class="benchmark-section">
        <h2>Audio Benchmark</h2>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Precision</th>
                    <th>Duration (s)</th>
                    <th>RTFx</th>
                    <th>VRAM (GB)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </section>
    """

    return section, ""


def generate_embedding_section(data: dict) -> tuple[str, str]:
    """Generate embedding benchmark section."""
    results = data.get("results", [])
    if not results:
        return '<section class="benchmark-section"><h2>Embedding</h2><p class="no-data">No data available</p></section>', ""

    rows = []
    for r in results:
        rows.append(f"""
            <tr>
                <td>{r.get('model', 'N/A')}</td>
                <td>{r.get('precision', 'N/A').upper()}</td>
                <td>{r.get('batch_size', 0)}</td>
                <td>{r.get('embedding_dim', 0)}</td>
                <td>{r.get('throughput', 0):.1f}</td>
                <td>{r.get('latency_ms', 0):.2f}</td>
                <td>{r.get('vram_gb', 0):.1f}</td>
            </tr>
        """)

    section = f"""
    <section class="benchmark-section">
        <h2>Embedding Benchmark</h2>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th>Precision</th>
                    <th>Batch</th>
                    <th>Dim</th>
                    <th>Throughput</th>
                    <th>Latency (ms)</th>
                    <th>VRAM (GB)</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </section>
    """

    return section, ""


def generate_fp8_section(data: dict) -> tuple[str, str]:
    """Generate FP8 benchmark section."""
    results = data.get("results", [])
    if not results:
        return '<section class="benchmark-section"><h2>FP8/MX Format</h2><p class="no-data">No data available</p></section>', ""

    rows = []
    for r in results:
        speedup = r.get("speedup", 1.0)
        speedup_class = "metric-good" if speedup > 1.5 else ("metric-warning" if speedup > 1.0 else "metric-bad")
        rows.append(f"""
            <tr>
                <td>{r.get('test_type', r.get('operation', 'N/A'))}</td>
                <td>{r.get('latency_baseline_ms', 0):.2f}</td>
                <td>{r.get('latency_quantized_ms', 0):.2f}</td>
                <td class="{speedup_class}">{speedup:.2f}x</td>
                <td>{r.get('tflops_quantized', 0):.1f}</td>
            </tr>
        """)

    section = f"""
    <section class="benchmark-section">
        <h2>FP8/MX Format Benchmark</h2>
        <table>
            <thead>
                <tr>
                    <th>Operation</th>
                    <th>BF16 (ms)</th>
                    <th>FP8 (ms)</th>
                    <th>Speedup</th>
                    <th>FP8 TFLOPS</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    </section>
    """

    return section, ""


def main():
    parser = argparse.ArgumentParser(
        description="Generate HTML report from benchmark results",
    )
    parser.add_argument(
        "--results",
        default="results",
        help="Results directory path (default: results)",
    )
    parser.add_argument(
        "--output",
        default="results/report.html",
        help="Output HTML file path",
    )
    parser.add_argument(
        "--title",
        default="DGX Spark Benchmark Report",
        help="Report title",
    )

    args = parser.parse_args()

    results = load_results(args.results)

    if not results:
        print("No benchmark results found!")
        return

    generate_html_report(results, args.output, args.title)


if __name__ == "__main__":
    main()
