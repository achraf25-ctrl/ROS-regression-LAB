"""GitHub PR comment reporter."""

import json
import os
import subprocess
from pathlib import Path

from metrics.comparator import ComparisonReport, ComparisonResult
from reporting.cli_report import generate_markdown_report


def post_pr_comment(
    report: ComparisonReport,
    github_token: str | None = None,
    repo: str | None = None,
    pr_number: int | None = None,
) -> bool:
    """
    Post a regression report as a PR comment.

    Uses GitHub CLI (gh) if available, otherwise falls back to API.
    """
    markdown = generate_markdown_report(report)

    # Try GitHub CLI first
    if _try_gh_cli(markdown, repo, pr_number):
        return True

    # Fall back to GitHub API
    return _try_github_api(markdown, github_token, repo, pr_number)


def _try_gh_cli(markdown: str, repo: str | None, pr_number: int | None) -> bool:
    """Try posting with GitHub CLI."""
    try:
        # Check if gh is available
        result = subprocess.run(["gh", "--version"], capture_output=True)
        if result.returncode != 0:
            return False

        # Get repo and PR from environment if not provided
        if repo is None:
            repo = os.environ.get("GITHUB_REPOSITORY")
        if pr_number is None:
            pr_number = os.environ.get("GITHUB_PR_NUMBER")
            if pr_number:
                pr_number = int(pr_number)

        if not repo or not pr_number:
            return False

        # Post comment
        cmd = ["gh", "pr", "comment", str(pr_number), "--repo", repo, "--body", markdown]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return result.returncode == 0

    except Exception:
        return False


def _try_github_api(
    markdown: str,
    token: str | None,
    repo: str | None,
    pr_number: int | None,
) -> bool:
    """Try posting with GitHub REST API."""
    try:
        import urllib.error
        import urllib.request

        if token is None:
            token = os.environ.get("GITHUB_TOKEN")
        if repo is None:
            repo = os.environ.get("GITHUB_REPOSITORY")
        if pr_number is None:
            pr_number = os.environ.get("GITHUB_PR_NUMBER")
            if pr_number:
                pr_number = int(pr_number)

        if not token or not repo or not pr_number:
            return False

        url = f"https://api.github.com/repos/{repo}/issues/{pr_number}/comments"
        data = json.dumps({"body": markdown}).encode()

        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        with urllib.request.urlopen(req) as response:
            return response.status == 201

    except Exception:
        return False


def create_summary_artifact(
    reports: list[ComparisonReport],
    output_path: Path,
) -> None:
    """Create a summary JSON artifact for CI."""
    summary = {
        "total_scenarios": len(reports),
        "regressions": sum(1 for r in reports if r.overall_regression),
        "improvements": sum(
            1 for r in reports
            if any(v == ComparisonResult.IMPROVED for v in r.metric_results.values())
        ),
        "unchanged": sum(
            1 for r in reports
            if all(v == ComparisonResult.UNCHANGED for v in r.metric_results.values())
        ),
        "scenarios": [],
    }

    for report in reports:
        summary["scenarios"].append({
            "name": report.scenario_name,
            "regression": report.overall_regression,
            "metrics": {
                k: v.value for k, v in report.metric_results.items()
            },
        })

    output_path.write_text(json.dumps(summary, indent=2))
