#!/usr/bin/env python3
"""Model-agnostic read-only cross-model review runner for the TFM workflow."""

from __future__ import annotations

import argparse
from datetime import date as date_cls
import json
from pathlib import Path
import re
import subprocess
import sys

CHECKPOINTS = ("intent", "code", "result", "text")
VERDICTS = ("OK", "CONCERNS", "BLOCKER")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "paths.json"
DEFAULT_REVIEWER_MD = Path(__file__).resolve().parent / "REVIEWER.md"
DEFAULT_TIMEOUT_S = 900

CLAUDE_ALLOWED_TOOLS = "Read,Grep,Glob"
CLAUDE_DISALLOWED_TOOLS = "Edit,Write,Bash,NotebookEdit,WebFetch,WebSearch"
CLAUDE_DENY_SETTINGS = json.dumps(
    {
        "permissions": {
            "deny": [
                "Read(/media/DATA/ppi_data/aav/**)",
                "Grep(/media/DATA/ppi_data/aav/**)",
                "Glob(/media/DATA/ppi_data/aav/**)",
                "Read(**/aav/**)",
                "Grep(**/aav/**)",
                "Glob(**/aav/**)",
            ]
        }
    }
)
VERDICT_LINE_RE = re.compile(r"^VERDICT:\s*(.+?)\s*$")


def build_prompt(
    reviewer_md: str,
    checkpoint: str,
    paths: list[str],
    diff: str | None = None,
    author_note: str | None = None,
) -> str:
    """Build the reviewer prompt from REVIEWER.md, checkpoint, paths, optional diff and note."""
    sections = [
        reviewer_md.rstrip(),
        f"## Checkpoint\n{checkpoint}",
    ]
    if paths:
        path_lines = "\n".join(f"- {p}" for p in paths)
        sections.append(f"## Files to review (read the originals directly)\n{path_lines}")
    if diff is not None and diff != "":
        sections.append(f"## Git diff\n```diff\n{diff.rstrip()}\n```")
    if author_note is not None and author_note.strip():
        sections.append(
            f"AUTHOR'S NOTE (verify, do not trust):\n{author_note.strip()}"
        )
    return "\n\n".join(sections) + "\n"


def parse_verdict(text: str) -> str:
    """Extract the final standalone `VERDICT: <X>` line; raise ValueError if missing or invalid."""
    matches: list[str] = []
    for line in text.splitlines():
        match = VERDICT_LINE_RE.match(line.strip())
        if match:
            matches.append(match.group(1))
    if not matches:
        raise ValueError("Missing VERDICT line in reviewer output")
    verdict = matches[-1]
    if verdict not in VERDICTS:
        raise ValueError(f"Invalid verdict: {verdict!r} (expected one of {VERDICTS})")
    return verdict


def review_path(reviews_dir: Path, date: str, slug: str, checkpoint: str) -> Path:
    """Return an unused review output path, incrementing with -2, -3, ... if taken."""
    base = reviews_dir / f"{date}-{slug}-{checkpoint}.md"
    if not base.exists():
        return base
    counter = 2
    while True:
        candidate = reviews_dir / f"{date}-{slug}-{checkpoint}-{counter}.md"
        if not candidate.exists():
            return candidate
        counter += 1


def render_review(meta: dict[str, object], body: str) -> str:
    """Render YAML frontmatter followed by the review body."""
    ordered_keys = (
        "date",
        "checkpoint",
        "task",
        "commits",
        "reviewer",
        "reviewer_version",
        "model",
        "verdict",
    )
    lines = ["---"]
    seen: set[str] = set()
    for key in ordered_keys:
        if key in meta:
            val = "" if meta[key] is None else str(meta[key])
            lines.append(f"{key}: {val}")
            seen.add(key)
    for key, value in meta.items():
        if key not in seen:
            val = "" if value is None else str(value)
            lines.append(f"{key}: {val}")
    lines.append("---")
    frontmatter = "\n".join(lines) + "\n"
    return f"{frontmatter}\n{body.lstrip()}"


def validate_args(
    checkpoint: str, task: str | None, commit_range: str | None
) -> None:
    """Validate checkpoint and required arguments."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(
            f"Unknown checkpoint {checkpoint!r}; expected one of {CHECKPOINTS}"
        )
    if checkpoint in ("intent", "code") and (task is None or not task.strip()):
        raise ValueError(f"Checkpoint {checkpoint!r} requires --task")
    if checkpoint == "code" and (commit_range is None or not commit_range.strip()):
        raise ValueError("Checkpoint 'code' requires --range")


def resolve_reviewer(
    config: dict[str, object], override: str | None = None
) -> tuple[str, str]:
    """Resolve active reviewer name and binary path from Option A config."""
    reviewer = override if override is not None else config.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Missing active 'reviewer' in config/paths.json")
    reviewers = config.get("reviewers")
    if not isinstance(reviewers, dict):
        raise ValueError("Missing 'reviewers' map in config/paths.json")
    reviewer_bin = reviewers.get(reviewer)
    if not isinstance(reviewer_bin, str) or not reviewer_bin.strip():
        raise ValueError(
            f"Reviewer {reviewer!r} not configured in 'reviewers' map"
        )
    return reviewer, reviewer_bin


def build_reviewer_command(
    reviewer: str,
    reviewer_bin: str,
    prompt: str,
    add_dirs: list[Path],
    model: str | None = None,
) -> list[str]:
    """Build the verified read-only command for the selected reviewer CLI."""
    if reviewer == "claude":
        cmd = [
            reviewer_bin,
            "-p",
            "--tools",
            CLAUDE_ALLOWED_TOOLS,
            "--disallowedTools",
            CLAUDE_DISALLOWED_TOOLS,
            "--permission-mode",
            "plan",
            "--permission-prompts",
            "none",
            "--strict-mcp-config",
            "--settings",
            CLAUDE_DENY_SETTINGS,
            "--no-session-persistence",
            "--output-format",
            "json",
        ]
        if model:
            cmd.extend(["--model", model])
        for directory in add_dirs:
            cmd.extend(["--add-dir", str(directory)])
        return cmd
    raise ValueError(
        f"Unsupported or unverified reviewer CLI: {reviewer!r} "
        "(see tools/review/READONLY.md)"
    )


def _parse_claude_json(raw_stdout: str) -> tuple[str, str]:
    """Parse `claude -p --output-format json` stdout into (result_text, model_name)."""
    try:
        data = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed JSON from reviewer CLI: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected JSON payload from reviewer CLI")
    if data.get("is_error"):
        detail = data.get("result") or "unknown error"
        raise RuntimeError(f"Reviewer CLI reported an error: {detail}")
    result = data.get("result")
    if not isinstance(result, str) or not result.strip():
        raise RuntimeError("Reviewer CLI returned an empty result")
    model = "unknown"
    model_usage = data.get("modelUsage")
    if isinstance(model_usage, dict) and model_usage:
        model = next(iter(model_usage.keys()))
    return result, model


def run_reviewer(
    reviewer: str,
    reviewer_bin: str,
    prompt: str,
    cwd: Path,
    add_dirs: list[Path],
    timeout_s: int = DEFAULT_TIMEOUT_S,
    model: str | None = None,
) -> tuple[str, str]:
    """Execute the configured reviewer read-only and return (body, model)."""
    cmd = build_reviewer_command(reviewer, reviewer_bin, prompt, add_dirs, model=model)
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Reviewer {reviewer!r} timed out after {timeout_s}s"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to launch reviewer {reviewer!r}: {exc}") from exc

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Reviewer {reviewer!r} exited with code {proc.returncode}: {err}"
        )

    if reviewer == "claude":
        return _parse_claude_json(proc.stdout)
    raise ValueError(f"Unsupported reviewer output format: {reviewer!r}")


def get_reviewer_version(reviewer_bin: str) -> str:
    """Return `<reviewer_bin> --version` first line, or 'unknown' on failure."""
    try:
        proc = subprocess.run(
            [reviewer_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    line = (proc.stdout or proc.stderr or "").strip().splitlines()
    return line[0].strip() if line else "unknown"


def get_git_diff(repo_root: Path, commit_range: str) -> str:
    """Return non-empty git diff for `commit_range`, or raise ValueError."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", commit_range],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        raise ValueError(f"Invalid git range {commit_range!r}: {err}")
    if not proc.stdout.strip():
        raise ValueError(f"Empty git diff for range {commit_range!r}")
    return proc.stdout


def _check_forbidden_paths(paths: list[str]) -> None:
    """Refuse any path under the out-of-scope `aav` directory."""
    for raw in paths:
        parts = [p.lower() for p in Path(raw).parts]
        if "aav" in parts:
            raise ValueError(
                f"Refused out-of-scope path containing 'aav': {raw!r}"
            )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a read-only cross-model review and save it to the TFM vault."
    )
    parser.add_argument("--checkpoint", required=True, choices=CHECKPOINTS)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--task", default=None)
    parser.add_argument("--range", dest="commit_range", default=None)
    parser.add_argument("--paths", nargs="*", default=[])
    parser.add_argument("--note", default=None)
    parser.add_argument("--reviewer", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--reviewer-md", type=Path, default=DEFAULT_REVIEWER_MD)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    try:
        args = parser.parse_args(argv)
        validate_args(args.checkpoint, args.task, args.commit_range)

        all_paths = list(args.paths)
        if args.task and args.task not in all_paths:
            all_paths.insert(0, args.task)
        _check_forbidden_paths(all_paths)

        config = json.loads(args.config.read_text(encoding="utf-8"))
        vault_dir = Path(config["vault_dir"])
        reviewer, reviewer_bin = resolve_reviewer(config, override=args.reviewer)
        reviewer_md = args.reviewer_md.read_text(encoding="utf-8")

        diff: str | None = None
        if args.checkpoint == "code":
            diff = get_git_diff(REPO_ROOT, args.commit_range)

        prompt = build_prompt(
            reviewer_md=reviewer_md,
            checkpoint=args.checkpoint,
            paths=all_paths,
            diff=diff,
            author_note=args.note,
        )

        requested_model = args.model or config.get("reviewer_model") or None
        body, model = run_reviewer(
            reviewer=reviewer,
            reviewer_bin=reviewer_bin,
            prompt=prompt,
            cwd=vault_dir,
            add_dirs=[REPO_ROOT],
            timeout_s=args.timeout,
            model=requested_model,
        )
        verdict = parse_verdict(body)
        reviewer_version = get_reviewer_version(reviewer_bin)

        today = date_cls.today().isoformat()
        reviews_dir = vault_dir / "tfm" / "reviews"
        reviews_dir.mkdir(parents=True, exist_ok=True)
        out_path = review_path(reviews_dir, today, args.slug, args.checkpoint)

        meta = {
            "date": today,
            "checkpoint": args.checkpoint,
            "task": args.task or "",
            "commits": args.commit_range or "",
            "reviewer": reviewer,
            "reviewer_version": reviewer_version,
            "model": model,
            "verdict": verdict,
        }
        out_path.write_text(render_review(meta, body), encoding="utf-8")
        print(f"Review written to {out_path} (VERDICT: {verdict}, MODEL: {model})")
        return 0
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
