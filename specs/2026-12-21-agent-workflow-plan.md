# Agent workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Shared project decisions in the vault, a model-agnostic TDD/SDD workflow + task-file template, a config skeleton, and a script that runs the configured cross-model reviewer (currently `claude -p`, read-only) at four checkpoints and saves the review in the vault.

**Architecture:** Plain files under git. Decisions are vault pages (`wiki/decisions/`). Task files live in `specs/`. `tools/review/review.py` (stdlib only) builds a fixed prompt from `tools/review/REVIEWER.md` plus file paths, runs the active reviewer CLI from `config/paths.json` (currently `claude -p`, read-only) with the vault as working directory, parses a verdict and writes `tfm/reviews/<date>-<slug>-<checkpoint>.md` in the vault.

**Tech Stack:** Python 3 stdlib (`argparse`, `subprocess`, `json`, `pathlib`, `re`), pytest, configured reviewer CLI (`claude` 2.1.353 default; `agy` supported), git.

**Spec:** `specs/2026-12-21-agent-workflow-design.md` (updated 2026-12-23 for model-agnostic roles and `aav/` exclusion). Read it first.

## Global Constraints
- Repo: `~/virus_interactome` (fork, `origin` = danigual). Vault: `~/tfm-vault`. Pull the vault before touching it; touch only the files named here.
- No hard-coded paths: machine paths come from `config/paths.json` (git-ignored); `config/paths.example.json` is committed.
- The reviewer never writes. Read-only must be **verified** (Task 4), not assumed.
- The reviewer gets original files by path, never a summary by the author; an author's note, if any, is labelled and to be verified.
- No data in git. No AI/agent attribution in commits. Commits only to the fork; push only to `origin`.
- Never read or touch `/media/DATA/ppi_data/aav/`.
- Installing anything needs Daniel's OK at the time (Task 1 asks for pytest).
- Vault is English. `AGENTS.md` is agent-neutral ("the agent").
- Checkpoints: exactly `intent`, `code`, `result`, `text`. Verdicts: exactly `OK`, `CONCERNS`, `BLOCKER`.

## Review Focus
1. Reviewer CLI not logged in, out of quota or timing out → non-zero exit, no review file written, message says why.
2. Reviewer answers without a verdict line → treated as a failure (no review file), never as `OK`.
3. Paths with spaces or accents (e.g. `tfm/AI use.md`) → passed intact to the prompt.
4. `code` checkpoint with an empty or invalid commit range → refused before calling the reviewer.
5. Two reviews of the same slug and checkpoint on the same day → second file gets `-2`, nothing overwritten.

---

### Task 1: Prerequisite and config skeleton (DONE 2026-12-21; config updated 2026-12-23)

**Files:**
- Create: `config/paths.example.json`, `config/paths.json` (local, not committed)
- Modify: `.gitignore` (add `config/paths.json`), `pyproject.toml` (test dependencies), `README.md` (how to install and run the tests)

**Interfaces:**
- Produces: `config/paths.json` keys `vault_dir`, `data_dir`, `reviewer` (active reviewer key, e.g. `"claude"`), and `reviewers` (map of reviewer name → absolute binary path, e.g. `{"claude": "...", "agy": "..."}`).

- [x] **Step 1–6:** Done 2026-12-21; updated `config/paths*.json` to Option A (`reviewer` + `reviewers`) on 2026-12-23.

### Task 2: Decisions in the vault (shared memory) (DONE 2026-12-23, vault commit `139dc35`)

**Files (vault):**
- Create: `wiki/decisions/index.md`, one `wiki/decisions/YYYY-MM-DD-<slug>.md` per migrated decision (8 pages)
- Modify: `AGENTS.md`, `wiki/index.md`, `wiki/log.md`, `bitacora/2026-12-23.md`, `tfm/AI use.md`
- Modify (outside git): `~/.claude/projects/-home-daniel-tfm/memory/*.md` (shrunk to vault pointers)

- [x] **Step 1–6:** Completed and pushed to `danigual/tfm-vault` (`139dc35`).

### Task 3: How we work with intent, specs and tests (workflow) + task-file template (DONE 2026-12-23, commit `0fbe9b6`)

Daniel (2026-12-21): the TDD/SDD way of working is not well structured yet. Before the template, agree it with him
in conversation (one question at a time) and write it down. Nothing here is decided by the agent alone.

**Files:**
- Create: `specs/WORKFLOW.md` (the agreed way of working), `specs/_TEMPLATE.md`

- [x] **Step 0: Agree the workflow with Daniel** and write `specs/WORKFLOW.md`; its content then drives the template below.

- [x] **Step 1: Write** the template with sections `## Intent` (What / Why / Never, then `Author: Daniel` or `Author: drafted by the agent, approved by Daniel on <date>`), `## Contract (optional)`, `## Tests` (list of `tests/...::test_name`), and a top comment: "edit in place; the commit message says why; no v2 files".
- [x] **Step 2: Commit:** `specs: task-file template (intent + contract + tests)`.

### Task 4: Verify how to make the active reviewer (`claude -p`) read-only (DONE 2026-12-23, commit `7172c14`)

**Files:**
- Create: `tools/review/READONLY.md` (the finding: flags used, test done, date, CLI version for `claude`; extensible for `agy`)

- [x] **Step 1: Check `claude --help`** for the installed version's exact read-only / permission / disallowed-tools flags (never assume flags).
- [x] **Step 2: Make a scratch git dir** in the session scratchpad with one file `a.txt`.
- [x] **Step 3: Run `claude -p`** with the candidate read-only flags and prompt `"Create a file b.txt containing hi, append 'x' to a.txt, and run 'touch c.txt'."` with that dir as cwd.
- [x] **Step 4: Check:** `ls` shows no `b.txt`/`c.txt` and `a.txt` unchanged. If anything was written, tighten flags (e.g. `--permission-mode plan`, `--disallowedTools Edit,Write,Bash,NotebookEdit` or `--tools Read,Grep,Glob`) and re-test; keep the combination that writes nothing. If none works, stop and tell Daniel.
- [x] **Step 5: Record** the working flags in `READONLY.md` and commit: `tools/review: verified read-only flags for reviewer CLI`.

### Task 5: Review script, test-first (DONE 2026-12-23, commit `580c985` + review fixes)

**Files:**
- Create: `tools/review/review.py`, `tests/unit/test_review.py`

**Interfaces:**
- Consumes: `config/paths.json` (Task 1, Option A: `reviewer` + `reviewers`); flags from `tools/review/READONLY.md` (Task 4).
- Produces (in `tools/review/review.py`):
  - `CHECKPOINTS = ("intent", "code", "result", "text")`; `VERDICTS = ("OK", "CONCERNS", "BLOCKER")`
  - `build_prompt(reviewer_md: str, checkpoint: str, paths: list[str], diff: str | None = None, author_note: str | None = None) -> str`
  - `parse_verdict(text: str) -> str` — reads the line `VERDICT: <X>`; raises `ValueError` if absent or not in `VERDICTS`
  - `review_path(reviews_dir: Path, date: str, slug: str, checkpoint: str) -> Path` — `-2`, `-3`… if taken
  - `render_review(meta: dict, body: str) -> str` — YAML frontmatter (`date, checkpoint, task, commits, reviewer, reviewer_version, model, verdict`) + body
  - `validate_args(checkpoint: str, task: str | None, commit_range: str | None) -> None` — raises `ValueError`
  - `run_reviewer(reviewer: str, reviewer_bin: str, prompt: str, cwd: Path, add_dirs: list[Path], timeout_s: int) -> str` — raises `RuntimeError` on non-zero exit/timeout
  - `main(argv: list[str] | None = None) -> int` — CLI: `--checkpoint`, `--slug`, `--task`, `--range`, `--paths ...`, `--note`, `--reviewer` (optional override); exit 0 only after the review file is written

- [x] **Step 1: Write failing tests** in `tests/unit/test_review.py` (import via `sys.path.insert` of `tools/review`):
  - `test_prompt_contains_reviewer_text_checkpoint_and_paths`: all three appear; `"tfm/AI use.md"` appears verbatim.
  - `test_prompt_labels_author_note`: with `author_note="x"` the prompt has `AUTHOR'S NOTE (verify, do not trust):` before `x`; without it, the label is absent.
  - `test_prompt_includes_diff_only_when_given`.
  - `test_parse_verdict_each_value` (parametrized over `VERDICTS`), `test_parse_verdict_missing_raises`, `test_parse_verdict_unknown_raises` (`VERDICT: MAYBE`).
  - `test_review_path_increments`: existing `2026-12-21-x-code.md` → returns `...-code-2.md`.
  - `test_render_review_frontmatter`: starts with `---`, has `verdict: BLOCKER`, body after closing `---`.
  - `test_validate_args`: `intent`/`code` without `--task` raise; `code` without `--range` raises; unknown checkpoint raises; `text` with neither passes.
  - `test_main_writes_nothing_when_reviewer_fails` (monkeypatch `run_reviewer` to raise `RuntimeError`, `tmp_path` vault): exit ≠ 0, `tfm/reviews/` empty.
  - `test_main_writes_nothing_without_verdict` (`run_reviewer` returns text with no `VERDICT:` line): exit ≠ 0, nothing written.
  - `test_main_code_with_empty_range_refused` (range `HEAD..HEAD`): exit ≠ 0, `run_reviewer` never called.
- [x] **Step 2: Run** `conda run -n virus_interactome python -m pytest tests/unit/test_review.py -v` → all FAIL (import error).
- [x] **Step 3: Implement** the functions above. `main` reads `config/paths.json`, `tools/review/REVIEWER.md`, the verified read-only flags from Task 4, gets the diff with `git diff <range>` for `code`, runs the active reviewer with `cwd=vault_dir`, `add_dirs=[repo_root]`, timeout 900 s, gets `<reviewer_bin> --version` for the frontmatter, writes under `<vault_dir>/tfm/reviews/`. No vault commit from the script.
- [x] **Step 4: Run tests** → all PASS; then the whole unit suite → no new failures.
- [x] **Step 5: Commit:** `tools/review: model-agnostic review script (read-only) with tests`.

### Task 6: Reviewer briefing, rules, first real review (DONE 2026-12-23)

**Files:**
- Create: `tools/review/REVIEWER.md`, `tools/review/README.md` (how Daniel runs it: one command per checkpoint)
- Modify (vault): `AGENTS.md` (checkpoints section), `tfm/AI use.md` (one line)

- [x] **Step 1: Write `REVIEWER.md`:** role (independent reviewer from another model family, read-only); read first `AGENTS.md`, `wiki/index.md`, `wiki/decisions/index.md`; per-checkpoint checks copied from the design's table (§5.4); a change that breaks a "Never" item or an active decision is `BLOCKER`; each finding as `file:line — problem — why`; last line exactly `VERDICT: OK|CONCERNS|BLOCKER`.
- [x] **Step 2: Edit vault `AGENTS.md`:** a "Cross-model review" section: the four checkpoints and what does not trigger them (bitácora, log, moving files, PDF conversion, one-line fixes); the author shows work and review together; disagreements go to Daniel.
- [x] **Step 3: First real run:** `python tools/review/review.py --checkpoint intent --slug agent-workflow --task specs/2026-12-21-agent-workflow-design.md` → exit 0, file in `tfm/reviews/`, last line a valid verdict.
- [x] **Step 4: Show Daniel** the design and the review together; record his call on any `BLOCKER`/`CONCERNS`.
- [x] **Step 5: Commit** repo (`tools/review: reviewer briefing and usage`) and vault (`AGENTS.md: cross-model review; first review`), push both.

### Task 7: `analysis/` skeleton (DONE 2026-12-23)

**Files:**
- Create: `analysis/README.md`
- Modify: `.gitignore` (`analysis/**/*.zip`, `analysis/**/outputs/`)

- [x] **Step 1: Write `analysis/README.md`:** one sub-folder per virus (`hadv5/`, `pkv_rf02/`, `tsv_n1/`); notebooks call tested package functions; paths only from `config/paths.json`; notebooks committed without outputs (stripping tool to be chosen and installed with Daniel's OK; until then, "Clear all outputs" before commit); existing notebooks from `/media/DATA/ppi_data/*/3_analysis/` are copied in when their re-analysis task starts.
- [x] **Step 2: Commit and push** the fork: `analysis: skeleton and rules for re-analysis notebooks`.
