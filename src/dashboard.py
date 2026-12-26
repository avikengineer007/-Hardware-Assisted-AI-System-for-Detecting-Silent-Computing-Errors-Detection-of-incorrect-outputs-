"""Generate self-contained HTML dashboard and Markdown final report."""

import os
from typing import Any, Dict
from src.evaluate import run_evaluation


def generate_reports(eval_res: Dict[str, Any], out_dir: str = "reports") -> None:
    os.makedirs(out_dir, exist_ok=True)
    summary = eval_res["summary"]
    fpga = eval_res["fpga_resources"]

    # Markdown report
    md_lines = [
        "# Silent Computing Error Detection — Final Evaluation Report",
        "",
        f"Total evaluated runs (held-out seeds + unseen fault types): **{eval_res['total_runs']}**",
        "",
        "## Detection & Overhead Comparison",
        "",
        "| Configuration | SDC Detected | SDC Missed | Detection Rate (%) | False Positives | FPR (%) | Latency (ms) | Overhead (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg, m in summary.items():
        md_lines.append(
            f"| `{cfg}` | {m['sdc_detected']}/{m['sdc_total']} | {m['sdc_missed']} | "
            f"{m['sdc_detection_rate_pct']}% | {m['false_positives']} | {m['false_positive_rate_pct']}% | "
            f"{m['avg_detection_latency_ms']} | {m['runtime_overhead_pct']}% |"
        )

    md_lines.extend([
        "",
        "## FPGA Resource Estimates (`hw_monitor.v`)",
        f"- **Target**: {fpga['target_family']}",
        f"- **LUTs**: {fpga['luts']}",
        f"- **Flip-Flops**: {fpga['ffs']}",
        f"- **DSPs / BRAMs**: {fpga['dsps']} / {fpga['brams']}",
        f"- **Notes**: {fpga['notes']}",
        "",
        "## Documented Blind Spots",
        "- **Mod-3 Residue**: Misses arithmetic errors divisible by 3 (e.g., $\\Delta = \\pm 3$).",
        "- **Parity**: Misses even-bit flips on a single bus word.",
        "- **ABFT**: Misses cancelling errors in the same row/column or errors below $\\epsilon_{fp}$.",
        "- **AI Detector**: Cannot detect subtle single-bit errors that do not perturb observable activation/counter distributions.",
    ])

    with open(os.path.join(out_dir, "FINAL_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # HTML Dashboard
    rows_html = "\n".join(
        f"<tr><td><code>{cfg}</code></td><td>{m['sdc_detected']}/{m['sdc_total']}</td>"
        f"<td>{m['sdc_missed']}</td><td><b>{m['sdc_detection_rate_pct']}%</b></td>"
        f"<td>{m['false_positive_rate_pct']}%</td><td>{m['avg_detection_latency_ms']} ms</td>"
        f"<td>{m['runtime_overhead_pct']}%</td></tr>"
        for cfg, m in summary.items()
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SDC Detection Dashboard</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ color: #38bdf8; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; background: #1e293b; }}
  th, td {{ border: 1px solid #334155; padding: 0.6rem 0.8rem; text-align: left; }}
  th {{ background: #0f172a; color: #94a3b8; }}
  .card {{ background: #1e293b; padding: 1rem 1.5rem; border-radius: 8px; margin-top: 1.5rem; }}
</style>
</head>
<body>
  <h1>Hardware-Assisted AI System for Detecting Silent Computing Errors</h1>
  <p>Total evaluated runs (held-out seeds &amp; unseen fault types): <b>{eval_res['total_runs']}</b></p>
  <table>
    <thead>
      <tr>
        <th>Configuration</th><th>SDC Detected</th><th>Missed</th>
        <th>Detection Rate</th><th>FPR</th><th>Avg Latency</th><th>Overhead</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  <div class="card">
    <h2>FPGA Resource Estimates (hw_monitor.v)</h2>
    <p>LUTs: <b>{fpga['luts']}</b> | FFs: <b>{fpga['ffs']}</b> | DSPs: <b>{fpga['dsps']}</b> | BRAMs: <b>{fpga['brams']}</b></p>
    <p>{fpga['notes']}</p>
  </div>
</body>
</html>"""
    with open(os.path.join(out_dir, "dashboard.html"), "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    res = run_evaluation(n_seeds=8)
    generate_reports(res)
    print("Generated reports/FINAL_REPORT.md and reports/dashboard.html")
