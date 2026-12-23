#!/usr/bin/env python3
"""Auto-generate evaluation_report.md from LEAP-VO evaluation results."""

import os
import sys
from datetime import datetime


def parse_error_sum(filepath):
    """Parse error_sum.txt and return list of (name, ate, rpe_trans, rpe_rot)."""
    results = []
    if not os.path.exists(filepath):
        return results
    with open(filepath, "r") as f:
        lines = f.readlines()
    for line in lines:
        line = line.strip()
        if "|" in line and "ATE:" in line:
            parts = line.split("|")
            name = parts[0].strip()
            metrics = parts[1].strip()
            ate = float(metrics.split("ATE:")[1].split(",")[0].strip())
            rpe_t = float(metrics.split("RPE trans:")[1].split(",")[0].strip())
            rpe_r = float(metrics.split("RPE rot:")[1].strip())
            results.append((name, ate, rpe_t, rpe_r))
    return results


def generate_report(log_dir, output_path):
    """Generate a markdown evaluation report."""
    report = []
    report.append("# LEAP-VO Evaluation Report")
    report.append(f"\n**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"**Cluster**: ASU Sol (NVIDIA A100)")
    report.append("")

    datasets = [
        ("MPI Sintel", "sintel", 14),
        ("Replica", "replica", 8),
        ("TartanAir Shibuya", "shibuya", 7),
    ]

    total_scenes = 0
    total_completed = 0
    all_results = {}

    for dataset_name, folder, expected in datasets:
        # Handle nested dirs (logs/sintel/sintel/ or logs/sintel/)
        error_sum = os.path.join(log_dir, folder, folder, "error_sum.txt")
        if not os.path.exists(error_sum):
            error_sum = os.path.join(log_dir, folder, "error_sum.txt")
        results = parse_error_sum(error_sum)
        # Deduplicate by scene name, keep last result
        seen = {}
        for r in results:
            seen[r[0]] = r
        results = list(seen.values())
        all_results[folder] = results
        total_completed += len(results)
        total_scenes += expected

    report.append(f"**Scenes completed**: {total_completed} / {total_scenes}")
    report.append("")
    report.append("---")

    for dataset_name, folder, expected in datasets:
        results = all_results[folder]
        report.append(f"\n## {dataset_name} ({len(results)}/{expected} scenes)")
        report.append("")

        if not results:
            report.append("*No results yet.*")
            report.append("")
            continue

        report.append("| Scene | ATE (m) | RPE Trans (m) | RPE Rot (deg) |")
        report.append("|-------|---------|---------------|---------------|")

        ates, rpes_t, rpes_r = [], [], []
        for name, ate, rpe_t, rpe_r in results:
            report.append(f"| {name} | {ate:.5f} | {rpe_t:.5f} | {rpe_r:.5f} |")
            ates.append(ate)
            rpes_t.append(rpe_t)
            rpes_r.append(rpe_r)

        if len(results) > 1:
            avg_ate = sum(ates) / len(ates)
            avg_rpe_t = sum(rpes_t) / len(rpes_t)
            avg_rpe_r = sum(rpes_r) / len(rpes_r)
            report.append(f"| **Average** | **{avg_ate:.5f}** | **{avg_rpe_t:.5f}** | **{avg_rpe_r:.5f}** |")

        report.append("")

    # Summary table
    report.append("---")
    report.append("\n## Summary")
    report.append("")
    report.append("| Dataset | Scenes | Avg ATE (m) | Avg RPE Trans (m) | Avg RPE Rot (deg) |")
    report.append("|---------|--------|-------------|--------------------|--------------------|")

    for dataset_name, folder, expected in datasets:
        results = all_results[folder]
        if results:
            avg_ate = sum(r[1] for r in results) / len(results)
            avg_rpe_t = sum(r[2] for r in results) / len(results)
            avg_rpe_r = sum(r[3] for r in results) / len(results)
            report.append(f"| {dataset_name} | {len(results)}/{expected} | {avg_ate:.5f} | {avg_rpe_t:.5f} | {avg_rpe_r:.5f} |")
        else:
            report.append(f"| {dataset_name} | 0/{expected} | — | — | — |")

    report.append("")

    # Output files section
    report.append("---")
    report.append("\n## Output Files")
    report.append("")
    report.append("Each scene produces:")
    report.append("- `leapvo_traj.txt` — Predicted trajectory (TUM format)")
    report.append("- `traj_plot.pdf` — Trajectory visualization")
    report.append("- `eval_metrics.txt` — Detailed metrics (APE, RPE with stats)")
    report.append("")

    report_text = "\n".join(report)

    with open(output_path, "w") as f:
        f.write(report_text)

    print(f"Report saved to: {output_path}")
    print(f"Scenes completed: {total_completed}/{total_scenes}")
    return report_text


if __name__ == "__main__":
    log_dir = sys.argv[1] if len(sys.argv) > 1 else "logs"
    output = sys.argv[2] if len(sys.argv) > 2 else os.path.join(log_dir, "evaluation_report.md")
    report = generate_report(log_dir, output)
    print("\n" + report)
