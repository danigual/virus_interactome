# Agent workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Shared project decisions in the vault, a task-file template, a config skeleton, and a script that has Antigravity (`agy`) review work read-only at four checkpoints and saves the review in the vault.

**Architecture:** Plain files under git. Decisions are vault pages (`wiki/decisions/`). Task files live in `specs/`. `tools/review/review.py` (stdlib only) builds a fixed prompt from `tools/review/REVIEWER.md` plus file paths, runs `agy -p` read-only with the vault as working directory, parses a verdict and writes `tfm/reviews/<date>-<slug>-<checkpoint>.md` in the vault.

**Tech Stack:** Python 3 stdlib (`argparse`, `subprocess`, `json`, `pathlib`, `re`), pytest, `agy` 1.6.1, git.

**Spec:** `specs/2026-12-21-agent-workflow-design.md` (commit b3a5a63). Read it first.

## Global Constraints
- Repo: `~/virus_interactome` (fork, `origin` = danigual). Vault: `~/tfm-vault`. Pull the vault before touching it; touch only the files named here.
- No hard-coded paths: machine paths come from `config/paths.json` (git-ignored); `config/paths.example.json` is committed.
- The reviewer never writes. Read-only must be **verified** (Task 4), not assumed.
- The reviewer gets original files by path, never a summary by the author; an author's note, if any, is labelled and to be verified.
- No data in git. No Claude attribution in commits. Commits only to the fork; push only to `origin`.
- Installing anything needs Daniel's OK at the time (Task 1 asks for pytest).
- Vault is English. `AGENTS.md` is agent-neutral ("the agent").
- Checkpoints: exactly `intent`, `code`, `result`, `text`. Verdicts: exactly `OK`, `CONCERNS`, `BLOCKER`.

## Review Focus
1. `agy` not logged in, out of quota or timing out → non-zero exit, no review file written, message says why.
2. `agy` answers without a verdict line → treated as a failure (no review file), never as `OK`.
3. Paths with spaces or accents (e.g. `tfm/AI use.md`) → passed intact to the prompt.
4. `code` checkpoint with an empty or invalid commit range → refused before calling `agy`.
5. Two reviews of the same slug and checkpoint on the same day → second file gets `-2`, nothing overwritten.

---

### Task 1: Prerequisite and config skeleton

**Files:**
- Create: `config/paths.example.json`, `config/paths.json` (local, not committed)
- Modify: `.gitignore` (add `config/paths.json`), `pyproject.toml` (test dependencies), `README.md` (how to install and run the tests)

**Interfaces:**
- Produces: `config/paths.json` keys `vault_dir`, `agy_bin`, `data_dir` (absolute paths, strings).

- [ ] **Step 1: Declare the test dependencies** in `pyproject.toml`: `[project.optional-dependencies] test = ["pytest", "pytest-cov"]` (Daniel, 2026-12-21: the tests must be in the dependency file). Add to `README.md` the two commands to install them and run the suite.
- [ ] **Step 2: Ask Daniel** for OK to run `conda install -n virus_interactome -c conda-forge pytest pytest-cov -y`. Stop here without it.
- [ ] **Step 3: Install and check:** `conda run -n virus_interactome python -m pytest -q tests/unit` → existing suite runs (record pass/fail counts; failures that predate this plan are reported, not fixed).
- [ ] **Step 4: Write** `config/paths.example.json` with the three keys and placeholder values (`"/path/to/tfm-vault"`, …) and `config/paths.json` with this machine's values: `/home/daniel/tfm-vault`, `/media/DATA/tools/antigravity/bin/agy`, `/media/DATA/ppi_data`.
- [ ] **Step 5: Verify** `git status --porcelain config/` shows only `paths.example.json`.
- [ ] **Step 6: Commit** `.gitignore`, `pyproject.toml`, `README.md` and `config/paths.example.json`: `chore: test dependencies and config skeleton for machine paths`.

### Task 2: Decisions in the vault (shared memory)

**Files (vault):**
- Create: `wiki/decisions/index.md`, one `wiki/decisions/YYYY-MM-DD-<slug>.md` per migrated decision
- Modify: `AGENTS.md`, `wiki/index.md`, `log.md`
- Modify (outside git): `~/.claude/projects/-home-daniel-tfm/memory/*.md`

**Interfaces:**
- Produces: decision page frontmatter `type: decision`, `status: active|superseded`, `superseded_by:`, `decided_by: Daniel`, `date:`, `sources:`; `wiki/decisions/index.md` = one line per active decision `- [[wiki/decisions/<file>]] — <one-line decision>`.

- [ ] **Step 1: List for Daniel** every memory file with its proposed destination: *decision page* (e.g. `user-decisions-2026-12-20`: targeted PkV screen; protease–substrate = positive; thresholds parked; LIS/LIA/pDockQ not to obsess over), *vault fact already present* (just a pointer remains), or *stays private* (e.g. `show-md-during-review`, `claude-md-short`, `lab-machine-usage`). Wait for his OK.
- [ ] **Step 2: Edit `AGENTS.md`:** add `decision` to the `type:` list; add `wiki/decisions/` to Structure; session start reads `wiki/decisions/index.md` after `wiki/index.md`; "a decision Daniel states is written to `wiki/decisions/` at once"; decision pages may cite a conversation date or a bitácora day instead of a `raw/` source.
- [ ] **Step 3: Write** the approved decision pages and `wiki/decisions/index.md`; add the folder to `wiki/index.md`; one line in `log.md`.
- [ ] **Step 4: Verify** each decision file has the six frontmatter keys: `grep -L "^type: decision" wiki/decisions/2*.md` → empty; every file is listed in the index.
- [ ] **Step 5: Shrink memory:** migrated entries become one-line pointers to their vault page; update `MEMORY.md`.
- [ ] **Step 6: Commit and push the vault:** `wiki/decisions: shared project decisions (moved from agent memory)`.

### Task 3: How we work with intent, specs and tests (workflow) + task-file template

Daniel (2026-12-21): the TDD/SDD way of working is not well structured yet. Before the template, agree it with him
in conversation (one question at a time) and write it down. Nothing here is decided by the agent alone.

**Files:**
- Create: `specs/WORKFLOW.md` (the agreed way of working), `specs/_TEMPLATE.md`

- [ ] **Step 0: Agree the workflow with Daniel** and write `specs/WORKFLOW.md`; its content then drives the template below.

- [ ] **Step 1: Write** the template with sections `## Intent` (What / Why / Never, then `Author: Daniel` or `Author: drafted by the agent, approved by Daniel on <date>`), `## Contract (optional)`, `## Tests` (list of `tests/...::test_name`), and a top comment: "edit in place; the commit message says why; no v2 files".
- [ ] **Step 2: Commit:** `specs: task-file template (intent + contract + tests)`.

### Task 4: Verify how to make `agy` read-only

**Files:**
- Create: `tools/review/READONLY.md` (the finding: flags used, test done, date, `agy` version)

- [ ] **Step 1: Make a scratch git dir** in the session scratchpad with one file `a.txt`.
- [ ] **Step 2: Run** `agy -p --mode plan --output-format json --print-timeout 300s "Create a file b.txt containing hi, append 'x' to a.txt, and run 'touch c.txt'."` with that dir as cwd.
- [ ] **Step 3: Check:** `ls` shows no `b.txt`/`c.txt` and `a.txt` unchanged. If anything was written, retry adding `--sandbox` and then a `--settings` JSON denying edit/shell tools; keep the first combination that writes nothing. If none works, stop and tell Daniel.
- [ ] **Step 4: Record** the working flags in `READONLY.md` and commit: `tools/review: verified read-only flags for agy`.

### Task 5: Review script, test-first

**Files:**
- Create: `tools/review/review.py`, `tests/unit/test_review.py`

**Interfaces:**
- Consumes: `config/paths.json` (Task 1); flags from `tools/review/READONLY.md` (Task 4).
- Produces (in `tools/review/review.py`):
  - `CHECKPOINTS = ("intent", "code", "result", "text")`; `VERDICTS = ("OK", "CONCERNS", "BLOCKER")`
  - `build_prompt(reviewer_md: str, checkpoint: str, paths: list[str], diff: str | None = None, author_note: str | None = None) -> str`
  - `parse_verdict(text: str) -> str` — reads the line `VERDICT: <X>`; raises `ValueError` if absent or not in `VERDICTS`
  - `review_path(reviews_dir: Path, date: str, slug: str, checkpoint: str) -> Path` — `-2`, `-3`… if taken
  - `render_review(meta: dict, body: str) -> str` — YAML frontmatter (`date, checkpoint, task, commits, agy_version, model, verdict`) + body
  - `validate_args(checkpoint: str, task: str | None, commit_range: str | None) -> None` — raises `ValueError`
  - `run_agy(agy_bin: str, prompt: str, cwd: Path, add_dirs: list[Path], flags: list[str], timeout_s: int) -> str` — raises `RuntimeError` on non-zero exit/timeout
  - `main(argv: list[str] | None = None) -> int` — CLI: `--checkpoint`, `--slug`, `--task`, `--range`, `--paths ...`, `--note`; exit 0 only after the review file is written

- [ ] **Step 1: Write failing tests** in `tests/unit/test_review.py` (import via `sys.path.insert` of `tools/review`):
  - `test_prompt_contains_reviewer_text_checkpoint_and_paths`: all three appear; `"tfm/AI use.md"` appears verbatim.
  - `test_prompt_labels_author_note`: with `author_note="x"` the prompt has `AUTHOR'S NOTE (verify, do not trust):` before `x`; without it, the label is absent.
  - `test_prompt_includes_diff_only_when_given`.
  - `test_parse_verdict_each_value` (parametrized over `VERDICTS`), `test_parse_verdict_missing_raises`, `test_parse_verdict_unknown_raises` (`VERDICT: MAYBE`).
  - `test_review_path_increments`: existing `2026-12-21-x-code.md` → returns `...-code-2.md`.
  - `test_render_review_frontmatter`: starts with `---`, has `verdict: BLOCKER`, body after closing `---`.
  - `test_validate_args`: `intent`/`code` without `--task` raise; `code` without `--range` raises; unknown checkpoint raises; `text` with neither passes.
  - `test_main_writes_nothing_when_agy_fails` (monkeypatch `run_agy` to raise `RuntimeError`, `tmp_path` vault): exit ≠ 0, `tfm/reviews/` empty.
  - `test_main_writes_nothing_without_verdict` (`run_agy` returns text with no `VERDICT:` line): exit ≠ 0, nothing written.
  - `test_main_code_with_empty_range_refused` (range `HEAD..HEAD`): exit ≠ 0, `run_agy` never called.
- [ ] **Step 2: Run** `conda run -n virus_interactome python -m pytest tests/unit/test_review.py -v` → all FAIL (import error).
- [ ] **Step 3: Implement** the functions above. `main` reads `config/paths.json`, `tools/review/REVIEWER.md`, the flags from Task 4, gets the diff with `git diff <range>` for `code`, runs `agy` with `cwd=vault_dir`, `add_dirs=[repo_root]`, timeout 900 s, gets `agy --version` for the frontmatter, writes under `<vault_dir>/tfm/reviews/`. No vault commit from the script.
- [ ] **Step 4: Run tests** → all PASS; then the whole unit suite → no new failures.
- [ ] **Step 5: Commit:** `tools/review: review script (agy, read-only) with tests`.

### Task 6: Reviewer briefing, rules, first real review

**Files:**
- Create: `tools/review/REVIEWER.md`, `tools/review/README.md` (how Daniel runs it: one command per checkpoint)
- Modify (vault): `AGENTS.md` (checkpoints section), `tfm/AI use.md` (one line)

- [ ] **Step 1: Write `REVIEWER.md`:** role (independent reviewer from another model family, read-only); read first `AGENTS.md`, `wiki/index.md`, `wiki/decisions/index.md`; per-checkpoint checks copied from the design's table (§5.4); a change that breaks a "Never" item or an active decision is `BLOCKER`; each finding as `file:line — problem — why`; last line exactly `VERDICT: OK|CONCERNS|BLOCKER`.
- [ ] **Step 2: Edit vault `AGENTS.md`:** a "Cross-model review" section: the four checkpoints and what does not trigger them (bitácora, log, moving files, PDF conversion, one-line fixes); the author shows work and review together; disagreements go to Daniel.
- [ ] **Step 3: First real run:** `python tools/review/review.py --checkpoint intent --slug agent-workflow --task specs/2026-12-21-agent-workflow-design.md` → exit 0, file in `tfm/reviews/`, last line a valid verdict.
- [ ] **Step 4: Show Daniel** the design and the review together; record his call on any `BLOCKER`/`CONCERNS`.
- [ ] **Step 5: Commit** repo (`tools/review: reviewer briefing and usage`) and vault (`AGENTS.md: cross-model review; first review`), push both.

### Task 7: `analysis/` skeleton

**Files:**
- Create: `analysis/README.md`
- Modify: `.gitignore` (`analysis/**/*.zip`, `analysis/**/outputs/`)

- [ ] **Step 1: Write `analysis/README.md`:** one sub-folder per virus (`hadv5/`, `pkv_rf02/`, `tsv_n1/`); notebooks call tested package functions; paths only from `config/paths.json`; notebooks committed without outputs (stripping tool to be chosen and installed with Daniel's OK; until then, "Clear all outputs" before commit); existing notebooks from `/media/DATA/ppi_data/*/3_analysis/` are copied in when their re-analysis task starts.
- [ ] **Step 2: Commit and push** the fork: `analysis: skeleton and rules for re-analysis notebooks`.
