# Agent Workflow (IDD + SDD + TDD)

Agreed with Daniel on 2026-12-23. Model-agnostic: roles are assigned by Daniel and configured in
`config/paths.json` (never hard-coded in scripts or specs).

## 1. Important code vs. trivial changes

- **Important code** (follows the full workflow below):
  any change affecting logic, metrics, analysis, thresholds, prediction parsing (AF2 / AF3 / Boltz-2),
  data pipelines, or workflow tooling (e.g. `tools/review/review.py`).
- **Trivial changes** (orchestrator handles directly, no task file or cross-model review):
  docstrings, formatting, comments, minor renames, or short fixes (~1–5 lines) with no complex logic
  or numerical impact.

## 2. Roles

- **Orchestrator / builder:** writes specs (with Daniel), coordinates subagents, writes production code,
  runs tests, and triggers cross-model review checkpoints.
- **Internal subagents** (same tool/session as the orchestrator): used in the fast inner TDD loop to
  separate test writing from test critique.
- **Cross-model reviewer** (different model family, verified read-only, configured via `config/paths.json`):
  reads original files directly (never author summaries) and emits `OK | CONCERNS | BLOCKER`.

## 3. Six-step loop for important code

1. **Intent + Contract (IDD + SDD):**
   Create `specs/YYYY-MM-DD-<slug>.md` from `specs/_TEMPLATE.md` through short questions with Daniel.
   **Stop here for Daniel's approval** before writing any test or code.
2. **`intent` checkpoint (cross-model reviewer):**
   Run `tools/review/review.py --checkpoint intent ...` to check the spec against active decisions in
   `~/tfm-vault/wiki/decisions/index.md` and anti-goals ("Never").
3. **Tests first (TDD — internal subagent A):**
   A subagent writes failing tests (`tests/...`) from the approved spec and contract alone, with no
   implementation yet. Confirm the tests fail for the right reason.
4. **Test gap-hunt (internal subagent B):**
   A second subagent inspects the tests to find missing edge cases and tautological ("green-for-the-sake-of-green")
   tests, and strengthens them. *(For critical metric/filter changes, the cross-model reviewer may also
   inspect the tests here.)*
5. **Implementation (orchestrator):**
   Implement the code until all tests pass (`pytest`), without weakening the tests.
6. **`code` checkpoint (cross-model reviewer):**
   Run `tools/review/review.py --checkpoint code ...` on the spec, tests, and `git diff`.

## 4. Fixed rules for internal TDD subagents

### Subagent A — Test Writer
- **No implementation peeking:** reads **only** the approved task spec (`specs/<file>.md`) and its Contract
  (plus public function signatures when refactoring existing code). Must **never** read the implementation body
  of the module being built/fixed, so it cannot copy formulas or freeze bugs.
- **Independent verification:** builds small, hand-computable synthetic cases (known inputs → analytically derived
  expected outputs) rather than snapshotting magic numbers from existing runs.
- **No vacuous assertions:** tests that only check `is not None`, `isinstance(...)`, or column existence without
  checking values/behaviour are forbidden.
- **Red-phase check:** runs `pytest` on the new/updated test file and confirms the new tests fail for the expected
  reason before any production code is changed.
- Never modifies production code and never commits.

### Subagent B — Test Gap Hunter
- Audits Subagent A's tests against the task spec, Contract, and active decisions.
- Hunts for:
  - tautological or weak assertions that would stay green if the implementation were broken,
  - mocks that mask real runtime failures (e.g. pickling, file I/O, CLI flags),
  - missing edge cases (empty inputs, `0` contacts, `NaN`, monomers, non-`A`/`B` chain IDs, scale mismatches
    such as `[0, 1]` vs `[0, 100]`, reversed pair order, homodimers).
- Strengthens the test file directly without modifying production code and without committing.

## 5. When to pause for Daniel

- **Always pause at Step 1** to agree on `Intent` and `Contract` (IDD + SDD).
- **Run Steps 3–6 continuously**, then present the result and the reviewer's verdict together.
- **Stop immediately** on any `BLOCKER`, serious `CONCERNS`, or genuine ambiguity not resolved by the
  spec or codebase. Never close a task with an open `BLOCKER` unless Daniel explicitly decides and the
  decision is recorded (in `wiki/decisions/` if project-wide, or in the review file if local).
- **Never** add AI/agent attribution to commits or PRs; push only to `origin` (`danigual/virus_interactome`).

## 6. Other checkpoints (vault / thesis)

- **`result`:** before recording a `measured` finding/method in `~/tfm-vault/wiki/`.
- **`text`:** for thesis-related text claims/citations against `raw/`.
- **Not triggered for:** bitácora, `wiki/log.md`, moving files, PDF conversion, trivial fixes.
