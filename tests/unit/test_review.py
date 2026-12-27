"""Unit tests for tools/review/review.py (model-agnostic read-only reviewer CLI)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "review"))

import review  # noqa: E402


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_constants() -> None:
    assert review.CHECKPOINTS == ("intent", "code", "result", "text")
    assert review.VERDICTS == ("OK", "CONCERNS", "BLOCKER")


# ---------------------------------------------------------------------------
# build_prompt
# ---------------------------------------------------------------------------


def test_prompt_contains_reviewer_text_checkpoint_and_paths() -> None:
    reviewer_md = "You are an independent read-only reviewer."
    paths = ["specs/task.md", "tfm/AI use.md", "bitacora/revisión.md"]

    prompt = review.build_prompt(
        reviewer_md=reviewer_md,
        checkpoint="text",
        paths=paths,
    )

    assert reviewer_md in prompt
    assert "text" in prompt
    for path in paths:
        assert path in prompt


def test_prompt_labels_author_note() -> None:
    label = "AUTHOR'S NOTE (verify, do not trust):"
    note = "Check the edge case in parse_verdict."

    with_note = review.build_prompt(
        reviewer_md="Rules",
        checkpoint="intent",
        paths=["specs/x.md"],
        author_note=note,
    )
    assert label in with_note
    assert note in with_note
    assert with_note.index(label) < with_note.index(note)

    without_note_default = review.build_prompt(
        reviewer_md="Rules",
        checkpoint="intent",
        paths=["specs/x.md"],
    )
    assert label not in without_note_default

    without_note_none = review.build_prompt(
        reviewer_md="Rules",
        checkpoint="intent",
        paths=["specs/x.md"],
        author_note=None,
    )
    assert label not in without_note_none

    without_note_empty = review.build_prompt(
        reviewer_md="Rules",
        checkpoint="intent",
        paths=["specs/x.md"],
        author_note="   ",
    )
    assert label not in without_note_empty


def test_prompt_includes_diff_only_when_given() -> None:
    diff_text = "diff --git a/foo.py b/foo.py\n+def bar():\n+    return 1\n"

    with_diff = review.build_prompt(
        reviewer_md="Rules",
        checkpoint="code",
        paths=["specs/x.md"],
        diff=diff_text,
    )
    assert diff_text in with_diff

    without_diff = review.build_prompt(
        reviewer_md="Rules",
        checkpoint="code",
        paths=["specs/x.md"],
        diff=None,
    )
    assert diff_text not in without_diff
    assert "None" not in without_diff
    assert len(with_diff) > len(without_diff) + len(diff_text) - 1


# ---------------------------------------------------------------------------
# parse_verdict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expected", ["OK", "CONCERNS", "BLOCKER"])
def test_parse_verdict_each_value(expected: str) -> None:
    text = f"Summary of review.\nfoo.py:12 — minor note — why\n\nVERDICT: {expected}   \n"
    assert review.parse_verdict(text) == expected


def test_parse_verdict_missing_raises() -> None:
    with pytest.raises(ValueError):
        review.parse_verdict("Looks good overall, no verdict line here.")


def test_parse_verdict_unknown_raises() -> None:
    with pytest.raises(ValueError):
        review.parse_verdict("Some comments.\nVERDICT: MAYBE\n")


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "VERDICT: OK extra words\n",
        "VERDICT: ok\n",
        "Prose mentioning VERDICT: OK inline without a standalone line.\n",
        "VERDICT:\n",
    ],
)
def test_parse_verdict_rejects_malformed_or_inline_lines(bad_text: str) -> None:
    with pytest.raises(ValueError):
        review.parse_verdict(bad_text)


def test_parse_verdict_ignores_prose_and_uses_final_verdict_line() -> None:
    text = (
        "The instructions ask for a VERDICT: OK line when everything passes.\n"
        "VERDICT: OK\n"
        "Wait — found a critical issue on line 42.\n\n"
        "VERDICT: BLOCKER\n"
    )
    assert review.parse_verdict(text) == "BLOCKER"


# ---------------------------------------------------------------------------
# review_path
# ---------------------------------------------------------------------------


def test_review_path_unused(tmp_path: Path) -> None:
    path = review.review_path(tmp_path, "2026-12-21", "x", "code")
    assert path == tmp_path / "2026-12-21-x-code.md"


def test_review_path_increments(tmp_path: Path) -> None:
    first = tmp_path / "2026-12-21-x-code.md"
    first.write_text("first", encoding="utf-8")

    second = review.review_path(tmp_path, "2026-12-21", "x", "code")
    assert second == tmp_path / "2026-12-21-x-code-2.md"

    second.write_text("second", encoding="utf-8")
    third = review.review_path(tmp_path, "2026-12-21", "x", "code")
    assert third == tmp_path / "2026-12-21-x-code-3.md"


# ---------------------------------------------------------------------------
# render_review
# ---------------------------------------------------------------------------


def test_render_review_frontmatter() -> None:
    meta = {
        "date": "2026-12-23",
        "checkpoint": "code",
        "task": "specs/demo.md",
        "commits": "abc123..def456",
        "reviewer": "claude",
        "reviewer_version": "2.1.353 (Claude Code)",
        "model": "claude-sonnet-5-5",
        "verdict": "BLOCKER",
    }
    body = "tools/review/review.py:10 — issue — breaks rule\n\nVERDICT: BLOCKER\n"

    rendered = review.render_review(meta, body)

    assert rendered.startswith("---\n")
    parts = rendered.split("---\n", 2)
    assert len(parts) == 3
    frontmatter, after = parts[1], parts[2]

    fm_lines = [line.strip() for line in frontmatter.splitlines() if line.strip()]
    for key, value in meta.items():
        matching = [line for line in fm_lines if line.startswith(f"{key}:")]
        assert len(matching) == 1, f"expected single frontmatter line for {key}"
        assert str(value) in matching[0]

    assert "verdict: BLOCKER" in fm_lines
    assert body in after
    assert body not in frontmatter


# ---------------------------------------------------------------------------
# validate_args
# ---------------------------------------------------------------------------


def test_validate_args() -> None:
    # intent requires task (non-empty)
    with pytest.raises(ValueError):
        review.validate_args("intent", task=None, commit_range=None)
    with pytest.raises(ValueError):
        review.validate_args("intent", task="   ", commit_range=None)
    review.validate_args("intent", task="specs/task.md", commit_range=None)

    # code requires both task and commit_range (non-empty)
    with pytest.raises(ValueError):
        review.validate_args("code", task=None, commit_range="HEAD~1..HEAD")
    with pytest.raises(ValueError):
        review.validate_args("code", task="specs/task.md", commit_range=None)
    with pytest.raises(ValueError):
        review.validate_args("code", task="specs/task.md", commit_range="")
    review.validate_args("code", task="specs/task.md", commit_range="HEAD~1..HEAD")

    # unknown checkpoint raises
    with pytest.raises(ValueError):
        review.validate_args("design", task="specs/task.md", commit_range=None)

    # result and text allow neither
    review.validate_args("result", task=None, commit_range=None)
    review.validate_args("text", task=None, commit_range=None)


# ---------------------------------------------------------------------------
# resolve_reviewer
# ---------------------------------------------------------------------------


def test_resolve_reviewer_default_and_override() -> None:
    config = {
        "reviewer": "claude",
        "reviewers": {
            "claude": "/home/daniel/.local/bin/claude",
            "agy": "/usr/local/bin/agy",
        },
    }

    assert review.resolve_reviewer(config) == (
        "claude",
        "/home/daniel/.local/bin/claude",
    )
    assert review.resolve_reviewer(config, override="agy") == (
        "agy",
        "/usr/local/bin/agy",
    )


def test_resolve_reviewer_errors() -> None:
    config = {
        "reviewer": "claude",
        "reviewers": {"claude": "/path/claude"},
    }

    with pytest.raises(ValueError):
        review.resolve_reviewer(config, override="unknown")

    with pytest.raises(ValueError):
        review.resolve_reviewer({"reviewers": {"claude": "/path/claude"}})

    with pytest.raises(ValueError):
        review.resolve_reviewer({"reviewer": "claude"})

    with pytest.raises(ValueError):
        review.resolve_reviewer({"reviewer": "agy", "reviewers": {"claude": "/path/claude"}})


# ---------------------------------------------------------------------------
# build_reviewer_command
# ---------------------------------------------------------------------------


def test_build_reviewer_command_claude_readonly_flags(tmp_path: Path) -> None:
    add_dir_1 = tmp_path / "repo"
    add_dir_2 = tmp_path / "extra"
    prompt = "Review these files carefully."

    cmd = review.build_reviewer_command(
        reviewer="claude",
        reviewer_bin="/home/daniel/.local/bin/claude",
        prompt=prompt,
        add_dirs=[add_dir_1, add_dir_2],
    )

    assert cmd[0] == "/home/daniel/.local/bin/claude"
    assert "-p" in cmd
    # Prompt is delivered via stdin (avoids Linux MAX_ARG_STRLEN E2BIG on large diffs)
    assert prompt not in cmd

    def flag_value(flag: str) -> str:
        idx = cmd.index(flag)
        return cmd[idx + 1]

    allowed_tools = set(flag_value("--tools").split(","))
    disallowed_tools = set(flag_value("--disallowedTools").split(","))
    forbidden_tools = {
        "Edit",
        "Write",
        "Bash",
        "NotebookEdit",
        "WebFetch",
        "WebSearch",
    }

    assert allowed_tools == {"Read", "Grep", "Glob"}
    assert allowed_tools.isdisjoint(forbidden_tools)
    assert forbidden_tools.issubset(disallowed_tools)
    assert flag_value("--permission-mode") == "plan"
    assert flag_value("--permission-prompts") == "none"
    assert "--strict-mcp-config" in cmd
    assert "--mcp-config" not in cmd
    settings_payload = json.loads(flag_value("--settings"))
    deny_rules = settings_payload["permissions"]["deny"]
    assert "Read(/media/DATA/ppi_data/aav/**)" in deny_rules
    assert "Grep(/media/DATA/ppi_data/aav/**)" in deny_rules
    assert "Glob(/media/DATA/ppi_data/aav/**)" in deny_rules
    assert "--no-session-persistence" in cmd
    assert flag_value("--output-format") == "json"

    add_dir_values = [
        cmd[i + 1] for i, token in enumerate(cmd) if token == "--add-dir"
    ]
    assert add_dir_values == [str(add_dir_1), str(add_dir_2)]
    assert "--" not in cmd


def test_build_reviewer_command_unsupported_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        review.build_reviewer_command(
            reviewer="unsupported-cli",
            reviewer_bin="/bin/unsupported",
            prompt="hello",
            add_dirs=[tmp_path],
        )


# ---------------------------------------------------------------------------
# run_reviewer (subprocess + JSON output parsing)
# ---------------------------------------------------------------------------


def test_run_reviewer_parses_claude_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    payload = json.dumps(
        {
            "is_error": False,
            "result": "No issues found.\n\nVERDICT: OK\n",
            "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 42}},
        }
    )

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=payload, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    vault_dir = tmp_path / "vault"
    repo_dir = tmp_path / "repo"
    body, model = review.run_reviewer(
        reviewer="claude",
        reviewer_bin="/fake/bin/claude",
        prompt="Review prompt",
        cwd=vault_dir,
        add_dirs=[repo_dir],
        timeout_s=120,
    )

    assert body == "No issues found.\n\nVERDICT: OK\n"
    assert model == "claude-sonnet-5-5"
    assert captured["kwargs"]["input"] == "Review prompt"
    assert captured["kwargs"]["cwd"] == vault_dir
    assert captured["kwargs"]["timeout"] == 120
    assert "--tools" in captured["cmd"]
    assert "--disallowedTools" in captured["cmd"]


def test_run_reviewer_is_error_true_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = json.dumps({"is_error": True, "result": "Quota exceeded"})

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=0, stdout=payload, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="Quota exceeded"):
        review.run_reviewer(
            reviewer="claude",
            reviewer_bin="/fake/bin/claude",
            prompt="Review prompt",
            cwd=tmp_path,
            add_dirs=[],
            timeout_s=60,
        )


def test_run_reviewer_malformed_json_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, returncode=0, stdout="not valid json {", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(RuntimeError):
        review.run_reviewer(
            reviewer="claude",
            reviewer_bin="/fake/bin/claude",
            prompt="Review prompt",
            cwd=tmp_path,
            add_dirs=[],
            timeout_s=60,
        )


def test_run_reviewer_nonzero_exit_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, returncode=1, stdout="", stderr="not logged in"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="not logged in"):
        review.run_reviewer(
            reviewer="claude",
            reviewer_bin="/fake/bin/claude",
            prompt="Review prompt",
            cwd=tmp_path,
            add_dirs=[],
            timeout_s=60,
        )


def test_run_reviewer_timeout_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(RuntimeError):
        review.run_reviewer(
            reviewer="claude",
            reviewer_bin="/fake/bin/claude",
            prompt="Review prompt",
            cwd=tmp_path,
            add_dirs=[],
            timeout_s=60,
        )


# ---------------------------------------------------------------------------
# main (end-to-end with monkeypatched reviewer execution)
# ---------------------------------------------------------------------------


def _setup_env(tmp_path: Path) -> tuple[Path, Path, Path]:
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()

    config_path = tmp_path / "paths.json"
    config_path.write_text(
        json.dumps(
            {
                "vault_dir": str(vault_dir),
                "data_dir": str(tmp_path / "data"),
                "reviewer": "claude",
                "reviewers": {
                    "claude": "/fake/bin/claude",
                    "agy": "/fake/bin/agy",
                },
            }
        ),
        encoding="utf-8",
    )

    reviewer_md = tmp_path / "REVIEWER.md"
    reviewer_md.write_text("You are a read-only reviewer.", encoding="utf-8")

    return vault_dir, config_path, reviewer_md


def test_main_writes_nothing_when_reviewer_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_dir, config_path, reviewer_md = _setup_env(tmp_path)

    def fail_reviewer(*args, **kwargs):
        raise RuntimeError("not logged in")

    monkeypatch.setattr(review, "run_reviewer", fail_reviewer)
    monkeypatch.setattr(review, "get_reviewer_version", lambda _bin: "2.1.353")

    rc = review.main(
        [
            "--checkpoint",
            "intent",
            "--slug",
            "demo",
            "--task",
            "specs/demo.md",
            "--config",
            str(config_path),
            "--reviewer-md",
            str(reviewer_md),
        ]
    )

    assert rc != 0
    captured = capsys.readouterr()
    assert "not logged in" in (captured.err + captured.out)
    reviews_dir = vault_dir / "tfm" / "reviews"
    assert not reviews_dir.exists() or list(reviews_dir.iterdir()) == []


def test_main_writes_nothing_without_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault_dir, config_path, reviewer_md = _setup_env(tmp_path)

    monkeypatch.setattr(
        review,
        "run_reviewer",
        lambda *args, **kwargs: ("no verdict here", "claude-sonnet-5-5"),
    )
    monkeypatch.setattr(review, "get_reviewer_version", lambda _bin: "2.1.353")

    rc = review.main(
        [
            "--checkpoint",
            "intent",
            "--slug",
            "demo",
            "--task",
            "specs/demo.md",
            "--config",
            str(config_path),
            "--reviewer-md",
            str(reviewer_md),
        ]
    )

    assert rc != 0
    captured = capsys.readouterr()
    assert (captured.err + captured.out).strip() != ""
    reviews_dir = vault_dir / "tfm" / "reviews"
    assert not reviews_dir.exists() or list(reviews_dir.iterdir()) == []


@pytest.mark.parametrize("bad_range", ["HEAD..HEAD", "nonexistent-ref-99999..HEAD"])
def test_main_code_with_empty_or_invalid_range_refused(
    bad_range: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault_dir, config_path, reviewer_md = _setup_env(tmp_path)
    called = False

    def spy_reviewer(*args, **kwargs):
        nonlocal called
        called = True
        return ("VERDICT: OK", "claude-sonnet-5-5")

    monkeypatch.setattr(review, "run_reviewer", spy_reviewer)
    monkeypatch.setattr(review, "get_reviewer_version", lambda _bin: "2.1.353")

    rc = review.main(
        [
            "--checkpoint",
            "code",
            "--slug",
            "demo",
            "--task",
            "specs/demo.md",
            "--range",
            bad_range,
            "--config",
            str(config_path),
            "--reviewer-md",
            str(reviewer_md),
        ]
    )

    assert rc != 0
    assert called is False
    reviews_dir = vault_dir / "tfm" / "reviews"
    assert not reviews_dir.exists() or list(reviews_dir.iterdir()) == []


def test_main_refuses_aav_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault_dir, config_path, reviewer_md = _setup_env(tmp_path)
    called = False

    def spy_reviewer(*args, **kwargs):
        nonlocal called
        called = True
        return ("VERDICT: OK", "claude-sonnet-5-5")

    monkeypatch.setattr(review, "run_reviewer", spy_reviewer)
    monkeypatch.setattr(review, "get_reviewer_version", lambda _bin: "2.1.353")

    rc = review.main(
        [
            "--checkpoint",
            "result",
            "--slug",
            "forbidden",
            "--paths",
            "/media/DATA/ppi_data/aav/summary.csv",
            "--config",
            str(config_path),
            "--reviewer-md",
            str(reviewer_md),
        ]
    )

    assert rc != 0
    assert called is False
    reviews_dir = vault_dir / "tfm" / "reviews"
    assert not reviews_dir.exists() or list(reviews_dir.iterdir()) == []


def test_main_happy_path_writes_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault_dir, config_path, reviewer_md = _setup_env(tmp_path)
    seen: dict[str, object] = {}

    body = "Everything matches the intent.\n\nVERDICT: OK\n"

    def spy_reviewer(reviewer, reviewer_bin, prompt, cwd, add_dirs, timeout_s=900, model=None):
        seen["reviewer"] = reviewer
        seen["reviewer_bin"] = reviewer_bin
        seen["prompt"] = prompt
        seen["cwd"] = cwd
        seen["add_dirs"] = add_dirs
        seen["model"] = model
        return (body, "claude-sonnet-5-5")

    monkeypatch.setattr(review, "run_reviewer", spy_reviewer)
    monkeypatch.setattr(
        review,
        "get_reviewer_version",
        lambda _bin: "2.1.353 (Claude Code)",
    )

    rc = review.main(
        [
            "--checkpoint",
            "intent",
            "--slug",
            "demo",
            "--task",
            "specs/demo.md",
            "--paths",
            "tfm/AI use.md",
            "bitacora/revisión.md",
            "--config",
            str(config_path),
            "--reviewer-md",
            str(reviewer_md),
        ]
    )

    assert rc == 0
    assert seen["reviewer"] == "claude"
    assert seen["reviewer_bin"] == "/fake/bin/claude"
    assert seen["cwd"] == vault_dir
    assert REPO_ROOT in seen["add_dirs"]
    assert "tfm/AI use.md" in seen["prompt"]
    assert "bitacora/revisión.md" in seen["prompt"]

    reviews_dir = vault_dir / "tfm" / "reviews"
    written = list(reviews_dir.glob("*-demo-intent.md"))
    assert len(written) == 1

    content = written[0].read_text(encoding="utf-8")
    assert content.startswith("---\n")
    assert "checkpoint: intent" in content
    assert "task: specs/demo.md" in content
    assert "reviewer: claude" in content
    assert "reviewer_version: 2.1.353 (Claude Code)" in content
    assert "model: claude-sonnet-5-5" in content
    assert "verdict: OK" in content
    assert "Everything matches the intent." in content


def test_main_reviewer_override_and_second_run_same_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault_dir, config_path, reviewer_md = _setup_env(tmp_path)
    calls: list[tuple[str, str]] = []
    responses = iter(
        [
            ("First pass found a concern.\n\nVERDICT: CONCERNS\n", "gemini-3-pro"),
            ("Fixed in second pass.\n\nVERDICT: OK\n", "gemini-3-pro"),
        ]
    )

    def spy_reviewer(reviewer, reviewer_bin, prompt, cwd, add_dirs, timeout_s=900, model=None):
        calls.append((reviewer, reviewer_bin))
        return next(responses)

    monkeypatch.setattr(review, "run_reviewer", spy_reviewer)
    monkeypatch.setattr(review, "get_reviewer_version", lambda _bin: "1.6.0")

    argv = [
        "--checkpoint",
        "intent",
        "--slug",
        "demo",
        "--task",
        "specs/demo.md",
        "--reviewer",
        "agy",
        "--config",
        str(config_path),
        "--reviewer-md",
        str(reviewer_md),
    ]

    assert review.main(argv) == 0
    assert review.main(argv) == 0

    assert calls == [("agy", "/fake/bin/agy"), ("agy", "/fake/bin/agy")]

    reviews_dir = vault_dir / "tfm" / "reviews"
    first_files = list(reviews_dir.glob("*-demo-intent.md"))
    second_files = list(reviews_dir.glob("*-demo-intent-2.md"))
    assert len(first_files) == 1
    assert len(second_files) == 1

    first_content = first_files[0].read_text(encoding="utf-8")
    second_content = second_files[0].read_text(encoding="utf-8")

    assert "reviewer: agy" in first_content
    assert "model: gemini-3-pro" in first_content
    assert "verdict: CONCERNS" in first_content
    assert "First pass found a concern." in first_content

    assert "reviewer: agy" in second_content
    assert "model: gemini-3-pro" in second_content
    assert "verdict: OK" in second_content
    assert "Fixed in second pass." in second_content


def test_build_reviewer_command_includes_model_when_set(tmp_path: Path) -> None:
    cmd = review.build_reviewer_command(
        reviewer="claude",
        reviewer_bin="/home/daniel/.local/bin/claude",
        prompt="hello",
        add_dirs=[tmp_path],
        model="opus",
    )
    idx = cmd.index("--model")
    assert cmd[idx + 1] == "opus"

    cmd_default = review.build_reviewer_command(
        reviewer="claude",
        reviewer_bin="/home/daniel/.local/bin/claude",
        prompt="hello",
        add_dirs=[tmp_path],
    )
    assert "--model" not in cmd_default
