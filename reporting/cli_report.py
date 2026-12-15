"""CLI reporting for regression test results."""

import json
from dataclasses import dataclass
from pathlib import Path

from metrics.comparator import ComparisonReport, ComparisonResult


@dataclass
class CliReportConfig:
    """Configuration for CLI report."""
    show_details: bool = True
    show_only_regressions: bool = False
    color_output: bool = True


def format_comparison_result(result: ComparisonResult, color: bool = True) -> str:
    """Format a comparison result with optional color."""
    colors = {
        ComparisonResult.IMPROVED: "\033[92m",    # Green
        ComparisonResult.UNCHANGED: "\033[94m",   # Blue
        ComparisonResult.REGRESSED: "\033[91m",   # Red
        ComparisonResult.INSUFFICIENT_DATA: "\033[93m",  # Yellow
    }
    reset = "\033[0m"

    symbols = {
        ComparisonResult.IMPROVED: "✓ IMPROVED",
        ComparisonResult.UNCHANGED: "○ UNCHANGED",
        ComparisonResult.REGRESSED: "✗ REGRESSED",
        ComparisonResult.INSUFFICIENT_DATA: "? INSUFFICIENT DATA",
    }

    text = symbols.get(result, str(result))
    if color:
        return f"{colors.get(result, '')}{text}{reset}"
    return text


def print_comparison_report(report: ComparisonReport, config: CliReportConfig | None = None) -> None:
    """Print a comparison report to stdout."""
    config = config or CliReportConfig()

    print(f"\n{'='*60}")
    print(f"Regression Comparison Report: {report.scenario_name}")
    print(f"{'='*60}")
    print(f"Baseline commit:  {report.baseline_commit}")
    print(f"Candidate commit: {report.candidate_commit}")
    print(f"Baseline runs:    {report.n_baseline_runs}")
    print(f"Candidate runs:   {report.n_candidate_runs}")
    print(f"{'='*60}")

    overall = "REGRESSION DETECTED" if report.overall_regression else "NO REGRESSION"
    print(f"Overall: {format_comparison_result(ComparisonResult.REGRESSED if report.overall_regression else ComparisonResult.UNCHANGED, config.color_output)}")
    print(f"{'='*60}\n")

    # Print metric table
    print(f"{'Metric':<30} {'Result':<15} {'Change %':>10} {'Baseline CI':>20} {'Candidate CI':>20}")
    print("-" * 95)

    for metric_name, result in report.metric_results.items():
        if config.show_only_regressions and result != ComparisonResult.REGRESSED:
            continue

        detail = report.metric_details.get(metric_name, {})
        change = detail.get("relative_change_pct", 0.0)
        baseline_ci = detail.get("baseline_ci", [float('nan'), float('nan')])
        candidate_ci = detail.get("candidate_ci", [float('nan'), float('nan')])

        baseline_ci_str = f"[{baseline_ci[0]:.2f}, {baseline_ci[1]:.2f}]"
        candidate_ci_str = f"[{candidate_ci[0]:.2f}, {candidate_ci[1]:.2f}]"

        print(f"{metric_name:<30} {format_comparison_result(result, config.color_output):<15} {format(change, '>+10.1f') if change is not None else '       n/a'} {baseline_ci_str:>20} {candidate_ci_str:>20}")

    print("-" * 95)

    if config.show_details:
        print("\nDetailed Statistics:")
        for metric_name, detail in report.metric_details.items():
            if "error" in detail:
                print(f"  {metric_name}: {detail['error']}")
                continue

            print(f"\n  {metric_name}:")
            for key, value in detail.items():
                if key not in ("baseline_ci", "candidate_ci"):
                    print(f"    {key}: {value}")


def load_and_print_report(report_path: Path, config: CliReportConfig | None = None) -> None:
    """Load and print a comparison report from JSON file."""
    data = json.loads(report_path.read_text())

    # Reconstruct ComparisonReport
    from metrics.comparator import ComparisonResult
    metric_results = {
        k: ComparisonResult(v) for k, v in data["metric_results"].items()
    }

    report = ComparisonReport(
        scenario_name=data["scenario_name"],
        baseline_commit=data["baseline_commit"],
        candidate_commit=data["candidate_commit"],
        metric_results=metric_results,
        metric_details=data["metric_details"],
        overall_regression=data["overall_regression"],
        n_baseline_runs=data["n_baseline_runs"],
        n_candidate_runs=data["n_candidate_runs"],
    )

    print_comparison_report(report, config)


def generate_markdown_report(report: ComparisonReport) -> str:
    """Generate a markdown report for PR comments."""
    lines = [
        f"## Regression Test Report: {report.scenario_name}",
        "",
        f"**Baseline commit:** {report.baseline_commit}  ",
        f"**Candidate commit:** {report.candidate_commit}  ",
        f"**Baseline runs:** {report.n_baseline_runs}  ",
        f"**Candidate runs:** {report.n_candidate_runs}  ",
        "",
        f"**Overall:** {'🔴 REGRESSION DETECTED' if report.overall_regression else '🟢 NO REGRESSION'}",
        "",
        "### Metric Results",
        "",
        "| Metric | Result | Change % | Baseline CI | Candidate CI |",
        "|--------|--------|----------|-------------|--------------|",
    ]

    for metric_name, result in report.metric_results.items():
        detail = report.metric_details.get(metric_name, {})
        change = detail.get("relative_change_pct", 0.0)
        baseline_ci = detail.get("baseline_ci", [float('nan'), float('nan')])
        candidate_ci = detail.get("candidate_ci", [float('nan'), float('nan')])

        emoji = {
            ComparisonResult.IMPROVED: "🟢",
            ComparisonResult.UNCHANGED: "🔵",
            ComparisonResult.REGRESSED: "🔴",
            ComparisonResult.INSUFFICIENT_DATA: "🟡",
        }.get(result, "⚪")

        lines.append(
            f"| {metric_name} | {emoji} {result.value} | {format(change, '+.1f') + '%' if change is not None else 'n/a'} | "
            f"[{baseline_ci[0]:.2f}, {baseline_ci[1]:.2f}] | "
            f"[{candidate_ci[0]:.2f}, {candidate_ci[1]:.2f}] |"
        )

    lines.append("")
    if report.overall_regression:
        lines.append("⚠️ **Regression detected!** Please review the changes.")
    else:
        lines.append("✅ **No regressions detected.**")

    return "\n".join(lines)
