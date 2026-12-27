<!-- Edit this file in place when the intent or contract changes; the git commit message says why. No v2 files. -->
# Task: Block 4B-2 — Input Writer & Runner Fixes (`writer.py`, `interactome_runner.py`)

## Intent

**What.** Fix the audited bugs and test gaps (`wiki/open-questions/2026-12-26-secondary-modules-audit.md`) in `virus_interactome/writer.py` and `virus_interactome/interactome_runner.py`, and update/expand `tests/unit/test_interactome_writer.py` and `tests/unit/test_interactome_runner.py` (including real `InteractomeWriter → InteractomeRunner` round-trip tests and fixing legacy bug-freezing tests). This is the final code-cleanup block before entering the re-analysis phase. *(Explicitly deferred / out of scope here: extending `utils.py:reorganize_colabfold_outputs` regex to non-`__` monomer and `pool_XXXX` outputs — tracked in `wiki/open-questions/2026-12-26-secondary-modules-audit.md` and not needed for HAdV-5/TsV-N1 or targeted PkV-RF02 heterodimers.)*

**Why.**
- **`writer.py`:** Currently appends `"Skipped: total residues ..."` even when `skip_over_threshold=False` (when the job WAS written), sets non-empty `file_path` in ColabFold metadata even when `skip_over_threshold=True` (when the row was NOT written), silently ignores `ids_a`/`ids_b` in `inter_pairs` and `homomers` (and treats empty `ids_a=[]` as "all"), skips `check_input()` in ColabFold writers (`_write_colabfold_csv_jobs` and `get_colabfold_input`), omits validation in `PoolDesigner` / `write_pooled_jobs` (`token_limit <= 0`, commas in protein IDs, >26 chains PDB warning, `inter` mode warning), and only accepts `"boltz2"` (not `Engine.BOLTZ = "boltz"`).
- **`interactome_runner.py`:** Currently double-counts `_unrelaxed_` + `_relaxed_` PDBs in `check_colabfold_run()` (marking crashed 3+2 runs as `COMPLETED`), crashes with `KeyError: 'colabfold'` on `write_status(update=True)` in `colabfold` mode, fails in `write_missing_jobs()` for both `colabfold` (looks for `.yaml` instead of `.fasta`) and `InteractomeWriter`'s default `af3_{name}.json` filenames, calls `reorganize_colabfold_outputs()` in `run_colabfold_csv()` even when `proc.returncode != 0` (leaving partial/failed flat outputs reorganized into incomplete subdirs instead of untouched for inspection/retry), overwrites all `"PENDING"` rows with `"FAILED"` (making `"PENDING"` unreachable), appends `--use-gpu-relax` even when `amber=False`, does not guard `mode == "colabfold"` or refresh `self.status` in `run_colabfold_fastas()`, and does not fall back to AF3's `sanitised_name()` directory naming on case-sensitive Linux.

**Never (anti-goals; breaking any of these is a blocker).**
1. Never change parked confidence thresholds (`wiki/decisions/2026-12-20-thresholds-parked-until-reanalysis.md`) or engine default residue thresholds (`af3=5000`, `boltz2=1600`, `colabfold=10000`).
2. Never invoke real `colabfold_batch`, AF3, or Boltz binaries in unit tests (all subprocess calls in `tests/unit/` must be mocked or `dry_run=True`).
3. Never hard-code machine paths or touch `/media/DATA/ppi_data/aav/`.
4. Never modify external CLI integrations (`colabfold_batch`, AlphaFold 3 directory naming) without empirical or official-doc verification (all verified and logged in `bitacora/2026-12-27.md`: `/media/DATA/localcolabfold/.pixi/envs/default/bin/colabfold_batch --help` v1.5.5 confirms `--use-gpu-relax` runs OpenMM/Amber on GPU only; installed `colabfold/batch.py:1307-1352` confirms `.done.txt` / `.a3m` top-level layout; official `google-deepmind/alphafold3` `src/alphafold3/common/folding_input.py:sanitised_name()` and real `adeno/2_AF/output/` confirm lowercase + spaces→`_` + `[a-z0-9_.-]`).
5. Never silently break `generate_single_run(source="both")` yielding A then B (existing test at `test_interactome_writer.py:255` checks count; we add an explicit A-then-B order assertion and log a warning on colliding output names in `write_interactome_jobs`).

**Workflow roles (`specs/WORKFLOW.md`):** Subagent A (Test Writer, without reading implementation bodies) writes/updates tests from this Contract; Subagent B (Test Gap Hunter) audits edge cases; the Orchestrator implements and runs `pytest`; the cross-model reviewer configured in `config/paths.json` runs `intent` and `code` reviews before commit.

Author: drafted by the agent, approved by Daniel on 2026-12-27 (including `PENDING` vs `FAILED` distinction across AF3, Boltz-2, and ColabFold).

---

## Contract

### 1. `virus_interactome/writer.py`
- **`PoolDesigner.__init__(proteome, token_limit, seed=42)`:**
  - Validates `token_limit > 0`, raising `ValueError` otherwise.
- **`InteractomeWriter.__init__(proteome_a, proteome_b=None)`:**
  - Accepts `str`, `Path`, or `ProteomeManager` for `proteome_a` (and `None` for `proteome_b`).
- **Engine normalization (`write_interactome_jobs`):**
  - Accepts `"af3"`, `"boltz2"`, `"boltz"` (alias normalized to `"boltz2"`), and `"colabfold"` (all case-insensitive). Unknown engines raise `ValueError` mentioning `"Unsupported engine"`.
- **Over-threshold warnings & `file_path` (`write_interactome_jobs` and `_write_colabfold_csv_jobs`):**
  - When `is_over_limit` is `True` and `skip_over_threshold=True`:
    - Do NOT write the job file / CSV row.
    - Warning starts with `"Skipped: total residues {total_res} exceed {threshold}"`.
    - `meta["file_path"] == ""` (for BOTH AF3/Boltz2 AND ColabFold!).
  - When `is_over_limit` is `True` and `skip_over_threshold=False` (default):
    - Write the job file / CSV row normally (`meta["file_path"]` is the written path).
    - Warning is `"Warning: total residues {total_res} exceed {threshold}"` (NEVER `"Skipped:"`!).
  - In `_write_colabfold_csv_jobs`, log the actual number of written rows (not skipped rows).
- **Filter semantics (`ids_a`, `ids_b`) in `_make_iterator` and `generate_single_run`:**
  - Use explicit `is not None` checks (NOT truthiness `if ids_a:` / `ids_a or ...`), so passing `ids_a=[]` yields **0** jobs from Proteome A (and `ids_b=[]` yields **0** jobs from Proteome B), rather than falling back to all proteins!
  - Apply filters consistently across ALL 4 modes:
    - `intra_pairs`: when `ids_a is not None`, keep pairs `(a, b)` where `a in ids_a_set and b in ids_a_set`.
    - `inter_pairs`: when `ids_a is not None`, keep `a in ids_a_set`; when `ids_b is not None`, keep `b in ids_b_set`.
    - `homomers`: when `ids_a is not None`, keep `(pid, copies)` where `pid in ids_a_set`.
    - `single`: forward `ids_a` and `ids_b` with `is not None` semantics to `generate_single_run`.
- **ColabFold input validation (`_write_colabfold_csv_jobs` and `get_colabfold_input`):**
  - `get_colabfold_input(seq_list, residue_threshold=10000, save_path=None)` gains optional `residue_threshold: int = 10000` (matching `_ENGINE_CONFIG["colabfold"]["default_threshold"]`, preserving positional compatibility with `(seq_list, save_path=...)` when called with keyword `save_path` — keep parameter order `(seq_list, save_path=None, residue_threshold=10000)` so positional `get_colabfold_input(seqs, path)` also stays 100% compatible!).
  - Both `_write_colabfold_csv_jobs` and `get_colabfold_input` call `is_valid, err = InteractomeWriter.check_input(seq_list, residue_threshold)` and raise `ValueError(f"Invalid input for ColabFold: {err}")` when `not is_valid` (matching `get_af3_input` / `get_boltz2_input`).
- **Duplicate job name warning (`write_interactome_jobs`):**
  - Tracks seen job `name`s within a `write_interactome_jobs` call; if a duplicate `name` occurs (e.g. `mode="single"` in `inter` mode when `proteome_a` and `proteome_b` share a protein ID), logs a clear `WARNING` that the output/entry collides.
- **`write_pooled_jobs(engine, output_dir, token_limit, ...)`:**
  - Validates `token_limit > 0` (`ValueError`).
  - Raises `ValueError` if any protein ID in `proteome_a` contains `","` (which would corrupt comma-joined `pool_manifest.csv` consumed by `InteractomeProcessor.process_pooled`).
  - Logs a `WARNING` if `self.mode == "inter"` (noting `write_pooled_jobs` pools `proteome_a` only) and if any designed pool has `len(pool) > 26` proteins (PDB single-character chain IDs `A–Z` support at most 26 chains; `mmCIF` supports more).

### 2. `virus_interactome/interactome_runner.py`
- **`__init__(path_of_inputs, path_of_outputs, mode="boltz2")`:**
  - Case-insensitive mode validation; normalizes `"boltz"` → `"boltz2"` (so `"af3"`, `"AF3"`, `"boltz"`, `"boltz2"`, `"Boltz2"`, `"colabfold"`, `"ColabFold"` are all accepted; unsupported modes raise `ValueError` mentioning `"invalid"`).
  - Initializes `self._job_to_input_file: Dict[str, Path] = {}` mapping every discovered `PPI`/job name to its source input `Path`.
- **`PENDING` vs `FAILED` distinction (approved by Daniel on 2026-12-27) in BOTH `check_run()` and `check_colabfold_run()`:**
  - Output directory for job does **not** exist → **`"PENDING"`** (`num_models == 0`).
  - Output directory exists AND has **0** models → **`"FAILED"`** (`num_models == 0`). Docstrings explicitly note that `"FAILED"` also covers an actively running job still computing its MSA before the first model file is written.
  - Output directory exists AND `0 < num_models < expected_models` → **`"RUNNING"`**.
  - Output directory exists AND `num_models >= expected_models` → **`"COMPLETED"`**.
  - Keeps categorical ordering `["FAILED", "RUNNING", "PENDING", "COMPLETED"]`.
- **`check_run(expected_models=None)`:**
  - When `self.mode == "colabfold"`, delegates directly to `self.check_colabfold_run(expected_models=expected_models if expected_models is not None else 5)` (single unambiguous behavior, no `KeyError`).
  - Populates `self._job_to_input_file[job_name] = model_input` while parsing `self.inputs`.
  - For AF3 on case-sensitive Linux: checks `self.output_dir / job_name`, and if absent and `self.mode == "af3"`, checks `self.output_dir / _sanitise_af3_name(job_name)` using AF3's verified `sanitised_name()` rule (`name.lower().replace(" ", "_")` filtered to `[a-z0-9_.-]`, per `google-deepmind/alphafold3` `folding_input.py` and real `adeno/2_AF/output/`).
- **`check_colabfold_run(expected_models=5)`:**
  - Populates `self._job_to_input_file[p.stem] = p` for FASTA inputs.
  - Deduplicates `_unrelaxed_` and `_relaxed_` PDBs by **unique rank number** extracted via regex `_rank_(\d+)` (e.g. `*_unrelaxed_rank_001_*` and `*_relaxed_rank_001_*` count as **1** model, NOT 2, so a crashed run with 3 unrelaxed + 2 relaxed PDBs has `num_models == 3` → `"RUNNING"`, never `"COMPLETED"`!). If no files match `_rank_(\d+)`, falls back to counting `*relaxed*.pdb` files without double-counting.
- **`write_status(file_name=None, update=False)`:**
  - When `update=True`, refreshes via `self.check_colabfold_run()` if `self.mode == "colabfold"`, else `self.check_run()` (no `KeyError: 'colabfold'`).
- **`write_missing_jobs(output_path=None)`:**
  - Copies inputs for every job where `status != "COMPLETED"` (covers `FAILED`, `RUNNING`, and `PENDING`).
  - Supports `af3` (`.json`), `boltz2` (`.yaml`), and `colabfold` per-job FASTA strategy (`.fasta`). In `colabfold` CSV-batch mode where `self.inputs` is empty (no individual `.fasta` files exist), logs a clear warning/error that per-job copying requires FASTA inputs and copies 0 files.
  - Resolves each job's actual source `Path` from `getattr(self, "_job_to_input_file", {}).get(ppi_id)` first (so `InteractomeWriter`'s `af3_{name}.json` and `boltz2_{name}.yaml` are found and copied cleanly, and multi-job AF3 batch JSONs are copied once without duplicate copy errors), falling back to `self.input_dir / f"{ppi_id}{file_ext}"` when `_job_to_input_file` has no entry (preserving `__new__`-constructed test compatibility).
- **`_build_colabfold_command(...)`:**
  - Appends `"--use-gpu-relax"` ONLY when `amber and use_gpu_relax` (verified in `colabfold_batch --help` v1.5.5: `--use-gpu-relax` is OpenMM/Amber on GPU only).
- **`run_colabfold_fastas(...)`:**
  - Raises `ValueError` if `self.mode != "colabfold"`.
  - Refreshes `self.status = self.check_colabfold_run()` after non-dry-run jobs finish so `runner.status` reflects newly generated outputs.
- **`run_colabfold_csv(...)`:**
  - Calls `reorganize_colabfold_outputs(out_path)` **ONLY when `proc.returncode == 0`** (when `returncode != 0`, flat outputs including `.done.txt` / `.a3m` remain untouched at top level for clean inspection/retry; docstring explicitly notes that `check_colabfold_run()` expects per-job subdirs produced after a clean run or an explicit call to `reorganize_colabfold_outputs(out_path)`).

---

## Tests

- `tests/unit/test_interactome_writer.py`:
  - `skip_over_threshold=False` over limit: writes file/CSV row, warning uses `"Warning:"` (NOT `"Skipped:"`), `file_path` non-empty; `skip_over_threshold=True` over limit: does NOT write file/CSV row, warning starts with `"Skipped:"`, `file_path == ""` (tested for AF3, Boltz2, AND ColabFold!).
  - `ids_a` / `ids_b` filters in `inter_pairs`, `homomers`, `intra_pairs`, and `single`, including empty list `ids_a=[]` → 0 jobs (not all!).
  - ColabFold `_write_colabfold_csv_jobs` and `get_colabfold_input` validate via `check_input()` (reject empty list, `count=0`, invalid amino acids) + happy path for `get_colabfold_input()` (currently 0 tests).
  - `"boltz"` alias accepted (case-insensitive) alongside `"boltz2"`; `Path` accepted in `InteractomeWriter.__init__`.
  - Duplicate name warning in `write_interactome_jobs(..., mode="single")` in `inter` mode with shared IDs.
  - `PoolDesigner` & `write_pooled_jobs`: `token_limit <= 0` raises `ValueError`, comma in protein ID raises `ValueError`, `inter` mode logs warning, >26-protein pool logs warning.
- `tests/unit/test_interactome_runner.py`:
  - Update legacy no-output assertions to expect `"PENDING"` when job output dir does not exist, and add explicit `"FAILED"` tests when job output dir exists with 0 models (for AF3, Boltz2, and ColabFold).
  - AF3 lowercased output directory on Linux recognized as `COMPLETED` / `RUNNING`.
  - Case-insensitive mode & `"boltz"` alias normalized to `"boltz2"`.
  - `check_colabfold_run` with 1-based `rank_001`..`005` AND mixed `_unrelaxed_rank_001..003` + `_relaxed_rank_001..002` counts **3** unique ranks (`"RUNNING"`, NOT `"COMPLETED"`!).
  - `write_status(update=True)` works in `colabfold` mode without `KeyError`.
  - `write_missing_jobs` works in `colabfold` mode (copies `.fasta`), works with `InteractomeWriter`-generated `af3_{name}.json` and `boltz2_{name}.yaml` (end-to-end `InteractomeWriter → InteractomeRunner` round-trip test!), and handles multi-job AF3 batch JSONs without duplicating copies.
  - `_build_colabfold_command(amber=False, use_gpu_relax=True)` does NOT emit `"--use-gpu-relax"`.
  - `run_colabfold_fastas()` raises `ValueError` when `mode != "colabfold"`, and refreshes `self.status` after non-dry-run execution.
  - `run_colabfold_csv()`: when `returncode != 0`, does NOT call `reorganize_colabfold_outputs` (verified with spy/mock and flat output files staying in place!); when `returncode == 0`, DOES call `reorganize_colabfold_outputs`.
