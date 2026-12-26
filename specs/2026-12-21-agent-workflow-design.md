# Design: how the agents work on the TFM (intent + spec + tests, shared decisions, cross-model review)

- Date: 2026-12-21 (updated 2026-12-23: strictly model-agnostic wording, `WORKFLOW.md` + legacy test-audit linkage, technical `aav/` deny rule)
- Intent author: Daniel (stated in conversation on 2026-12-21; model-agnostic workflow and role assignment updated 2026-12-22/23; see `wiki/decisions/2026-12-21-model-agnostic-agent-workflow.md`); drafted by the agent, approved by Daniel.
- Data sent to the reviewer: Daniel accepts that the configured external reviewer (and its model provider) may read the code repo, vault, and TFM data under `/media/DATA/ppi_data/{adeno,pkv_rf02,tsv_n1}`; `/media/DATA/ppi_data/aav/` is out of TFM scope and **strictly excluded** (enforced both by path checks and CLI deny rules).
- Scope: `virus_interactome` fork (`danigual/virus_interactome`) and the TFM vault (`danigual/tfm-vault`).

## 1. Intent

**What.** Daniel works with a **model-agnostic** multi-role agent workflow: at setup, Daniel assigns which model
**orchestrates/builds**, which runs **internal subagents** (test-writer and test-gap-finder for important code; see
`specs/WORKFLOW.md`), and which **reviews** (from another model family, read-only). Current tool assignments and
binary paths live exclusively in local `config/paths.json` and `wiki/decisions/2026-12-21-model-agnostic-agent-workflow.md`
(never hard-coded in specs or scripts). The work follows a mix of intent-driven, spec-driven and test-driven
development. Every decision that matters lives in files all agents (and Daniel) can read, under git.

**Why.**
- A model tends to approve what it wrote itself. A reviewer from another model family, reading the original
  files, catches what the author misses: a spec that does not say what Daniel wanted, a test that proves
  nothing, a conclusion the data do not support, a citation that does not say what the text claims.
- Today Daniel's project decisions (e.g. "PkV: targeted screen, not all-vs-all", "protease–substrate counts as a
  positive", "thresholds parked") live in the main agent's private memory. No other agent can see them, so a
  reviewer cannot check work against them.
- Analysis notebooks live only on the lab machine (`/media/DATA/.../3_analysis`). If Daniel loses access to the
  machine, he loses them.
- Long specs written before anything is known age fast. Intent (what, why, never) ages slowly; tests keep the
  precise parts honest; git keeps the history.

**Never (anti-goals; a change that breaks one is a blocker).**
1. The reviewer never judges from the author's summary. It reads the original files itself (no "broken telephone").
2. The reviewer never writes: no edits to the repo, the vault or the data. The reviewer only returns plain text;
   the runner script (`tools/review/review.py`) is the sole writer of the review file.
3. No data in git (no structures, zips, prediction outputs). `/media/DATA/ppi_data` is never `git add`-ed.
4. No hard-coded paths or parameters in code or notebooks.
5. A task is never closed while a reviewer blocker is open, unless Daniel decides it, and that decision is recorded.
6. No AI/agent attribution (`Co-Authored-By`, `Claude-Session`, "Generated with…") in commits or PRs.
7. Never read or touch `/media/DATA/ppi_data/aav/` (enforced both by script path checks and CLI deny rules).
8. Legacy tests (590 pre-TDD unit tests) are never treated as proof of correctness until audited (`wiki/decisions/2026-12-21-test-audit-and-important-code-workflow.md`); important new code follows the 6-step loop in `specs/WORKFLOW.md`.

## 2. Goals and non-goals

Goals
- G1. Shared memory: project decisions in the vault, one page each, readable by any agent.
- G2. One place and one shape for intent + spec + tests of each task, in the repo, under git.
- G3. Analysis notebooks in the fork, without outputs, with paths and parameters in config files.
- G4. Automatic cross-model review at four checkpoints, plus on demand by Daniel.

Non-goals (for now)
- Orca, T3 Code or any multi-agent GUI: they orchestrate several *builders*; here there is one builder and one reviewer.
- An MCP wrapper around the reviewer CLI: no gain over a script today; can be added on top later.
- Deciding every place where the reviewer enters the workflow beyond the four checkpoints (Daniel: "más adelante").
- Migrating the existing notebooks: that is part of the re-analysis, done task by task under this workflow.
- Converting the 97 pending PDFs: completed (268 full-text papers ingested in `raw/papers/` and `wiki/papers/`).

## 3. Constraints
- Lab machine PC-MJR-002, no sudo; heavy things on `/media/DATA`, not on `/`.
- Reviewer CLIs are configured in local `config/paths.json` (Option A: `reviewer` + `reviewers` map, never
  hard-coded in specs or scripts); verified read-only flags and CLI versions are recorded in `tools/review/READONLY.md`.
- The vault is also edited from Obsidian at home: pull first, touch only related pages, never reorganise.
  Adding `wiki/decisions/` is a structural change Daniel approved on 2026-12-21.
- Installing anything (e.g. `nbstripout`, `jupytext`) needs Daniel's OK at the time.
- The fork is what we change; upstream (Pablo Herrera-Nieto's repo) gets a PR/merge only when Daniel decides.

## 4. Approaches considered
- **A. Files + a review script (chosen by Daniel, 2026-12-21).** Decisions in the vault; intent/spec in
  `specs/`; a small script calls the configured reviewer CLI in verified read-only mode with fixed reviewer
  instructions and file paths; the script saves the returned text as a review file. Nothing new to install.
- B. Same, wrapped as an MCP server. Same result for Daniel, one more server to maintain. Possible later on top of A.
- C. Orca / T3 Code. GUIs for running several building agents in parallel; do not solve the shared-memory problem
  (each agent keeps its own); desktop apps, T3 is early-stage; need a screen on the lab machine.

## 5. Design

### 5.1 Task files: intent + contract + tests (repo `specs/`)
One Markdown file per task: `specs/<YYYY-MM-DD>-<slug>.md`, with three sections:
1. **Intent** — what, why, never. A footer line says who wrote it: `Author: Daniel` or
   `Author: drafted by the agent, approved by Daniel on <date>`. Mixed authorship is normal: sometimes Daniel
   writes it, sometimes the agent drafts it from the conversation and Daniel approves.
2. **Contract** (optional) — only where a precise agreement is needed: inputs/outputs of a function, the exact
   definition of a metric, a threshold and its source.
3. **Tests** — links to the tests that check the contract (`tests/...::test_name`).

When the intent changes, the file is edited and the commit message says why. No parallel "v2" files.
A template lives at `specs/_TEMPLATE.md`.

### 5.2 Code and analysis in the fork
- Serious code: `.py` in the package, following the 6-step IDD/SDD/TDD loop in `specs/WORKFLOW.md` (tests under `tests/`).
- Analysis: Jupyter notebooks in a new top-level `analysis/` folder of the fork. Notebooks call functions from the
  package (which are tested) and draw figures; they hold little logic of their own.
- Notebooks are committed **without outputs** (tool to strip them chosen and installed later with Daniel's OK).
- Paths and parameters in JSON config files under `config/`: a committed `config/paths.example.json` and a local
  `config/paths.json` (git-ignored) for this machine. Code reads the config; nothing hard-coded.
- Existing notebooks in `/media/DATA/ppi_data/*/3_analysis/` are **copied** into `analysis/` when their re-analysis
  task starts (data stay read-only).

### 5.3 Shared memory: decisions in the vault
- New folder `wiki/decisions/`: one page per decision, `YYYY-MM-DD-<slug>.md`, with frontmatter
  `type: decision`, `status: active | superseded`, `superseded_by:` (link, when superseded), `decided_by: Daniel`,
  `sources:` (conversation date, bitácora day, or pages). Body: the decision, why, and what it rules out.
- `wiki/decisions/index.md` lists the active decisions (one line each). Every agent reads it at session start,
  after `wiki/index.md`.
- `AGENTS.md` gains: the `decision` page type; the session-start read of the decisions index; the rule that a
  decision Daniel states in conversation is written there at once.
- The main agent's private memory keeps only what is about working with Daniel (preferences, how to talk to him)
  and pointers; project facts and decisions move to the vault. Existing memory entries are migrated in one pass
  (listed to Daniel before moving).

### 5.4 Cross-model review
**Reviewer instructions** — a versioned file `tools/review/REVIEWER.md` in the repo: what the TFM is, what to read
first (`AGENTS.md`, `wiki/index.md`, `wiki/decisions/index.md`), what to check at each checkpoint, and the output
format. It is the reviewer's whole briefing; the author adds nothing else
except an optional, clearly labelled "author's note" that the reviewer is told to verify, not trust.

**Checkpoints** (automatic; the main agent runs them):
| Checkpoint | When | The reviewer checks |
|---|---|---|
| `intent` | a task file (intent/spec/plan) is finished, before implementing | does it say what Daniel wants; does it clash with an active decision; is anything in "never" missing |
| `code` | code + tests done, before the commit in the fork | does the code do what the intent/contract says; do the tests prove it (would they fail if the code were wrong); no hard-coded paths |
| `result` | a result is about to enter the vault as `measured` (`findings/`, `methods/`) | does it follow from the data and code cited; are sources in `raw/` and do they say that |
| `text` | a piece of thesis-related text | is every claim and citation backed by `raw/` |
Not for: bitácora, log, moving files, PDF conversion, one-line fixes.
Focus: software architecture, important biological concepts, checks.

**Script** `tools/review/review.py` (Python stdlib, in the repo):
- Arguments: checkpoint, the task file, and what to review (a commit range in the fork, or vault page paths), plus
  optional `--reviewer` override (defaults to `reviewer` in `config/paths.json`).
- Calls the configured reviewer CLI in a verified read-only mode (with `aav/**` denied) with the repo and the
  vault accessible; the prompt is `REVIEWER.md` + checkpoint name + the list of paths (+ `git diff` of the range
  for `code`). The reviewer only returns plain text; the script is the sole writer of the review file.
- Writes the review to the vault: `tfm/reviews/YYYY-MM-DD-<slug>-<checkpoint>.md` (reviews are part of the AI-use
  record; `tfm/` already holds the AI-use log), with frontmatter: date, checkpoint, task file, commit(s), reviewer
  name, reviewer version, model (if reported), verdict.
- Verdict: `OK`, `CONCERNS` or `BLOCKER`, each finding with file:line and the reason.

**On demand.** Daniel can (a) run the script himself, (b) ask the orchestrator to run it, (c) open the reviewer CLI
directly in the vault (`CLAUDE.md` and `GEMINI.md` both load `AGENTS.md`).

**Disagreement.** The main agent shows its work and the review together. If they disagree, Daniel decides; the
decision goes to `wiki/decisions/` when it is a project decision, or to the review file when it is local.

### 5.5 Calls made by the agent while writing this (Daniel to check)
- The task file is optional for `result` and `text` reviews (a finding or a text may not belong to a task).
- The reviewer runs with the vault as its working directory (so `CLAUDE.md` / `GEMINI.md` → `AGENTS.md` loads) and
  the repo added.
- If the reviewer fails (auth, quota, timeout, crash) the script says so and writes no review; the orchestrator tells
  Daniel and does not treat the checkpoint as passed.
- Reviews and decision pages are written in English, like the rest of the vault.
- Decision pages may cite a conversation or a bitácora day as their source (the `wiki/` rule "at least one
  `raw/` source" gets this exception for `type: decision`).

## 6. Left to the builder
- Exact CLI flags for each supported reviewer that make it read-only for real and deny `aav/**` (recorded in
  `tools/review/READONLY.md`). Must be **tested**, not assumed.
- Prompt wording in `REVIEWER.md`; output parsing of the verdict.
- Script language and tests (unit tests for the prompt builder and the verdict parser).
- File naming details, `specs/_TEMPLATE.md` wording.

## 7. Order of work (status as of 2026-12-26)
1. **Done:** Decisions to the vault (`wiki/decisions/`, `AGENTS.md`) + migration of private agent memory.
2. **Done:** `specs/WORKFLOW.md` + `specs/_TEMPLATE.md` + this design document.
3. **Done:** Review script (`tools/review/review.py`, TDD), verified read-only flags (`READONLY.md`), `REVIEWER.md`,
   and first real `intent` review on this design (`tfm/reviews/2026-12-23-agent-workflow-intent.md`).
4. **Done:** `analysis/` + `config/` skeleton (no notebook migration yet).
5. **Done:** Scientific-core code & legacy test audit (`wiki/open-questions/2026-12-23-core-code-and-tests-audit.md`)
   and all 4 fix blocks (`1A`, `1B`, `2`, `3`) completed under `specs/WORKFLOW.md` with Claude `intent` + `code`
   reviews (`737` passing unit tests).
Next: re-analysis phase (or optional audit of remaining non-core modules).
