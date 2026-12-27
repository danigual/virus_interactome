<!-- Edit this file in place when the intent or contract changes; the git commit message says why. No v2 files. -->
# Task: Block 4B-1 — Proteome Manager & Foldseek Fixes (`proteome_manager.py`, `foldseek.py`)

## Intent

**What.** Fix the audited bugs and test gaps (`wiki/open-questions/2026-12-26-secondary-modules-audit.md`) in `virus_interactome/proteome_manager.py` and `virus_interactome/foldseek.py`, update `tests/unit/test_proteome_manager.py` (removing bug-freezing mocks), and consolidate the 22 existing Foldseek tests previously split across `tests/unit/test_interactome_analyzer.py` (9 in lines 1043–1175 + 13 in lines 1759–1904) into a dedicated, expanded mocked test suite `tests/unit/test_foldseek.py` (removing the migrated Foldseek classes and unused imports from `test_interactome_analyzer.py`).

**Why.**
- **`proteome_manager.py`:** Importing `virus_interactome` currently executes `logging.basicConfig(level=logging.INFO)` at module import time; `load_proteome()` / `filter_proteome()` leave `_ids_cache` stale and retain stale derived state (and `filter_proteome("P1")` iterates characters); `load_model_info()` crashes on monomer `iptm=None` in pandas ≥ 2.0, pickles `self` per worker, and double-counts ColabFold relaxed+unrelaxed PDBs; `screen_proteome_against_pdb()` calls deprecated `mol.sequence()`, crashes with `KeyError: 'alignment_score'` when all hits fall below `score_cutoff`, omits `timeout` on `requests.post`, and lacks a guard on missing entity keys (empirically verified on `moleculekit` CIFread: `label_entity_id → segid`, so RCSB `"return_type": "polymer_entity"` returning `"4HHB_1"` joins cleanly with `mol.getSequence(dict_key="segid")` — correcting the earlier audit hypothesis that `mol.sequence()` used chain letters); `align_sequences()` divides target coverage by query length; `describe_orf()` crashes on 1-ORF proteomes and `iptm=None`; `view()` emits invalid `mm #2-1 to #1`, mismatches sorted models with unsorted PAE, and fails on Boltz.
- **`foldseek.py`:** Currently lacks a dedicated test file (22 legacy tests sit inside `tests/unit/test_interactome_analyzer.py`, several freezing the bugs below); `glob("/*tsv")` silently returns the 1st protein's TSV for every subsequent protein in a shared `out_dir`; pLDDT filtering crashes on empty selection (`mol.filter("()")`), builds fragile `" or "` strings, and mutates `cif_path` before deriving `protein_id` (renaming outputs to `{stem}_filtered.tsv`); stray `print(response.json())` crashes outside `try`; `_submit`/`search` return `None` violating `-> Path` (deliberate contract fix approved by Daniel: switching `None` → `RuntimeError` aligns runtime behavior with the declared `-> Path` return type and docstring; verified no in-package callers depend on `None`); `_poll` drifts from wall-clock time, allows infinite loops on `poll_interval <= 0`, and ignores `"UNKNOWN"`/`"MAINTENANCE"` terminal statuses.

**Never (anti-goals; breaking any of these is a blocker).**
1. Never change parked confidence thresholds (`wiki/decisions/2026-12-20-thresholds-parked-until-reanalysis.md`).
2. Never make live network calls in unit tests (all RCSB and Foldseek HTTP calls in `tests/unit/` must be mocked).
3. Never hard-code machine paths or touch `/media/DATA/ppi_data/aav/`.
4. Never modify external tool integrations (RCSB Search API v2, Foldseek `/api/ticket`, ChimeraX `.cxc`, `moleculekit`) without empirical or official-doc verification (all verified and logged in `bitacora/2026-12-27.md`: RCSB v2 `polymer_entity` `"4HHB_1"` matches `moleculekit` `CIFread` `segid` via `mol.getSequence(dict_key="segid")` verified on local AF3 CIF; `moleculekit` `mol.filter(bool_mask)` filters 3518 → 1738 atoms; ChimeraX v1.12 `view()` `.cxc` exits 0; Foldseek `mmseqs-web` statuses verified).
5. Never silently break public-API contracts without explicit spec documentation and Daniel's approval (the deliberate `FoldseekClient.search()` `None → RuntimeError` fix and `force=False` parameter are explicitly approved here).

**Workflow roles (`specs/WORKFLOW.md`):** Subagent A (Test Writer, without reading implementation bodies) writes/updates tests from this Contract; Subagent B (Test Gap Hunter) audits edge cases; the Orchestrator implements and runs `pytest`; Claude runs `intent` and `code` reviews before commit.

Author: drafted by the agent, approved by Daniel on 2026-12-27.

---

## Contract

### 1. `virus_interactome/proteome_manager.py`
- **No import-time logging hijacking:** Remove module-level `logging.basicConfig(level=logging.INFO)`.
- **`_check_sequence_validity(seq)`:** Returns `False` for empty strings (`bool(seq) and all(r in VALID_AMINO_ACIDS for r in seq)`), matching `utils.check_sequence_validity`.
- **`normalize_fasta_headers(inputpath, outputpath, header_parser=None)`:** Strips both `\r` and `\n` (`line[1:].rstrip("\r\n")`) so CRLF FASTA files produce clean headers.
- **`load_proteome(fasta_file)`:**
  - If `fasta_file is None`, returns `None` unchanged.
  - Parses FASTA into local dicts first (so a parse error leaves prior `sequences` and derived state intact), then atomically resets derived state (`self.invalid_sequences`, `self.high_similarity_pairs = []`, `self.identity_table = None`, `self.sequence_properties = None`, `self.model_info_by_model = None`, `self.model_info_by_orf = None`, `self._model_engine = None`; clears `orf_models` if present) and invalidates `self._ids_cache = None` (via `self.sequences = proteome_dict`).
- **`filter_proteome(orfs_to_keep)`:**
  - Normalizes a bare `str` (`"P1"`) to `[orfs_to_keep]` so single-ORF filtering never iterates characters.
  - Assigns via `self.sequences = filtered_sequences` so `self._ids_cache` is invalidated immediately.
  - Subsets all existing derived state (`identity_table`, `high_similarity_pairs`, `model_info_by_model`, `model_info_by_orf`, `orf_models`, `sequence_properties`) to the retained ORF IDs (mirroring `filter()`), so dropped ORFs never linger in `describe_orf()` or `summary()`.
- **`compute_identity(n_jobs=4, similarity_threshold=0.95)`:**
  - Resets `self.high_similarity_pairs = []` at the start of every call.
  - Checks `similarity_threshold is not None and identity >= similarity_threshold` so `similarity_threshold=None` disables warnings while `similarity_threshold=0.0` is respected as an explicit numeric threshold (approved by Daniel).
- **`summary() -> dict`:** Correct return annotation to `dict`.
- **`search_pdb_sequence(sequence, protein_name="unknown", timeout=30, **kwargs)`:**
  - Queries RCSB Search API v2 with `"return_type": "polymer_entity"` (official format: `"{pdb_code}_{entity_id}"`, e.g. `"4HHB_1"`), which matches `moleculekit`'s `CIFread` `segid` keying (`label_entity_id → segid`).
  - Passes `timeout=timeout` to `requests.post(...)`.
  - Parses `PDB_code` and `PDB_chain` (entity ID, preserving column name for backward compatibility) by splitting on `"_"`.
- **`align_sequences(seq1, seq2)`:**
  - Raises `ValueError` if `seq1` or `seq2` is empty.
  - Computes query `coverage` from `best_alignment.aligned[0]` (query intervals, NOT `aligned[1]` target intervals) divided by `len(seq1)` (`0.0 <= coverage <= 100.0`).
- **`screen_proteome_against_pdb(score_cutoff=0.15, **kwargs)`:**
  - Skips hits with empty `PDB_code` or `PDB_chain` (logging a warning) before calling `Molecule(...)`.
  - Calls non-deprecated `mol.getSequence(dict_key="chain", sel=f"segid {entity_id}")` and takes the first representative chain (`next(iter(entity_chains.values()))`), empirically verified on local CIF (avoids concatenating all copies of homo-oligomeric entities into a single sequence while matching RCSB `polymer_entity` `segid` cleanly).
  - Skips appending empty `df_top` to `all_results` (so when all hits fall below `score_cutoff`, returns an empty `pd.DataFrame()` instead of raising `KeyError: 'alignment_score'`).
  - If `entity_chains` is empty (entity/segid absent), logs a warning and skips that hit cleanly (dropping unaligned rows rather than crashing).
- **`describe_orf(...)`:**
  - In `[MODELS]`, formats numeric values with `:.3f` and prints `"N/A"` when a value is `None` or `NaN` (`pd.isna(val)`).
  - In `[SIMILARITY]`, when `identity_sel` is empty (e.g. 1-ORF proteome, `counts.sum() == 0`), prints a clean message (`"  (no other ORFs to compare)"`) instead of dividing by zero (`NaN` → `ValueError`).
- **`_load_model_info_monomer(model_path, engine)` & `load_model_info(model_dir, engine="AF3")`:**
  - `_load_model_info_monomer` is a `@staticmethod` (picklable without serializing `self` into `ProcessPoolExecutor`).
  - Uses `Path(model_dir) / seq_id` (no glob metacharacter injection in `seq_id`). For `Engine.COLABFOLD`, prefers `sorted(seq_dir.glob("*_unrelaxed_rank_*.pdb"))`, falling back to `sorted(seq_dir.glob("*_relaxed_rank_*.pdb"))`, then `sorted(seq_dir.glob("*.pdb"))`, so relaxed + unrelaxed pairs are never double-counted.
  - Updates docstring to accurately match behaviour when `self.ids` is empty (returns empty DataFrame with warning; preserves `test_load_model_info_no_sequences_returns_empty`).
  - Aggregates with `.groupby("id").mean(numeric_only=True).reset_index()` so monomer rows with `iptm=None` never crash pandas ≥ 2.0.
- **`view(orf_id, mode="plddt")`:**
  - Uses `sorted_paths = sorted(model_paths)` consistently for both `open "{path}"` and `#1`'s PAE (`Model(sorted_paths[0], engine=self._model_engine)`).
  - Emits `mm #2-{len(sorted_paths)} to #1` ONLY when `len(sorted_paths) > 1`.
  - Emits `alphafold pae #1 file "{pae_file}" palette paegreen` ONLY when `self._model_engine in (Engine.AF3, Engine.COLABFOLD, "af3", "colabfold")` and `"scores"` exists in `mod._extra_files` (never for Boltz, whose `scores` is confidence JSON without PAE).
  - Deletes the temporary `.cxc` script in a `try/finally` block after `subprocess.run(["chimerax", tmp_path])`.

### 2. `virus_interactome/foldseek.py`
- **Logging & hygiene:** Use `logging.getLogger(__name__)` (no `print()` calls, including removing the stray `print(response.json())` outside `try`); remove the dead commented-out block at EOF; fix module docstring (`foldseek.py`, document `plddt_threshold` and `force`).
- **`__init__(poll_interval=10, plddt_threshold=0, timeout=600)`:**
  - Validates `poll_interval > 0` (`ValueError`), `timeout > 0` (`ValueError`), and `0 <= plddt_threshold <= 100` (`ValueError`).
- **`search(cif_path, databases, out_dir=".", mode="3diaa", protein_id=None, force=False) -> Path`:**
  - Validates `cif_path.exists()` (`FileNotFoundError`) and `databases` is a non-empty sequence of strings (`ValueError`).
  - Resolves `protein_id = protein_id if protein_id is not None else cif_path.stem` **before** any pLDDT filtering so the output filename is always `{protein_id}.tsv` (never `{stem}_filtered.tsv`).
  - Exact cache check: `expected_tsv = out_dir / f"{protein_id}.tsv"`. Returns `expected_tsv` without submitting ONLY if `not force and expected_tsv.exists() and expected_tsv.stat().st_size > 0` (never `glob("/*tsv")`; documented trade-off: 0-byte TSVs from 0-hit results are re-submitted rather than cached).
  - When `self.plddt_threshold > 0`: loads with `moleculekit.Molecule`, builds a numpy boolean atom mask keeping every residue whose CA has `beta >= self.plddt_threshold` (documented: non-protein residues lacking `CA` atoms are excluded), raises `ValueError` if no residues pass the threshold, filters via `mol.filter(atom_mask)` (empirically verified), writes `{out_dir}/{protein_id}_filtered.pdb`, and submits that filtered structure.
- **`_submit(cif_content, databases, mode="3diaa") -> str`:**
  - Raises `RuntimeError` on non-200 HTTP, malformed JSON, or missing/empty `"id"` (never returns `None`).
- **`_poll(ticket_id, poll_interval=None, timeout=None) -> None`:**
  - Validates `interval > 0` and `limit > 0` (`ValueError`).
  - Uses `time.monotonic()` deadline (`deadline = time.monotonic() + limit`) so HTTP latency does not stretch total wait time.
  - Normalizes HTTP / request / JSON errors to `RuntimeError`.
  - Returns on `"COMPLETE"`; raises `RuntimeError` immediately on `"ERROR"`, `"UNKNOWN"`, or `"MAINTENANCE"`; continues polling on `"PENDING"`, `"RUNNING"`, `"RATELIMIT"`; raises `TimeoutError` when deadline expires.
- **`_download(ticket_id, out_dir, protein_id) -> Path`:**
  - Uses context manager (`with self._requests.get(...) as resp:`), raises `RuntimeError` on non-200 HTTP.
  - For `.tar.gz` archives: extracts `.tsv`/`.m8` members (catching `UnicodeDecodeError` per member and raising `RuntimeError`), strips trailing newlines cleanly before joining (`"\n".join(c.rstrip("\r\n") for c in chunks if c.strip()) + "\n"` if non-empty, or raises `RuntimeError` if the archive contains zero `.tsv`/`.m8` members).
  - On `tarfile.TarError` (plain TSV fallback): decodes UTF-8 catching `UnicodeDecodeError` and raising `RuntimeError`.

---

## Tests

- `tests/unit/test_proteome_manager.py`:
  - Cache invalidation after `load_proteome()` (including resetting derived state) and `filter_proteome()` (including single `str` input `"P1"`).
  - `_check_sequence_validity("")` returns `False` and empty FASTA sequence is rejected into `invalid_sequences`.
  - `normalize_fasta_headers` strips `\r\n` CRLF cleanly.
  - `compute_identity` resets `high_similarity_pairs` across runs and respects `similarity_threshold=0.0`.
  - `search_pdb_sequence` sends `"return_type": "polymer_entity"` with `timeout`, parses `"4HHB_1"` (`PDB_code="4HHB"`, `PDB_chain="1"`); `screen_proteome_against_pdb` returns empty DF when all hits are below `score_cutoff`, skips malformed/empty `PDB_code` or missing `segid` cleanly, calls `getSequence(dict_key="chain", sel=f"segid {entity_id}")` taking a single chain (verified on local CIF simulated as a homo-oligomer so identity stays 100%); `align_sequences` computes query coverage from `aligned[0]` (<= 100% even when target is much longer) and raises `ValueError` on empty sequence.
  - `load_model_info` works with real monomer `iptm=None` (pandas ≥ 2.0), `_load_model_info_monomer` is a staticmethod, ColabFold prefers `_unrelaxed_rank_*` without double-counting `_relaxed_rank_*`, glob metacharacters in `seq_id` are safe.
  - `describe_orf` handles 1-ORF proteome (empty `identity_sel`) and `iptm=None` without crashing.
  - `view()` quotes paths, omits `mm` for 1 model, uses `sorted(model_paths)[0]` for `#1`'s PAE, skips `alphafold pae` for Boltz, and cleans up temp `.cxc` file.
  - Module import does not call `logging.basicConfig` (verified via AST check).
- `tests/unit/test_interactome_analyzer.py`: remove the 22 migrated Foldseek tests (9 in `:1043-1175` + 13 in `:1759-1904`) and the now-unused Foldseek/mock imports.
- `tests/unit/test_foldseek.py` (dedicated mocked unit-test file, consolidating the valid migrated tests + replacing the 3 bug-freezing assertions + adding full coverage):
  - `__init__` validation (`poll_interval <= 0`, `timeout <= 0`, `plddt_threshold` out of `[0, 100]`).
  - `search()` cache isolation across multiple proteins in the same `out_dir` (protein B never reuses protein A's TSV!), 0-byte TSV is not treated as valid cache, `force=True` bypasses cache, empty `databases=[]` raises `ValueError`, missing `cif_path` raises `FileNotFoundError`.
  - pLDDT filtering with real dummy PDB/CIF: preserves original `protein_id` (not `{stem}_filtered.tsv`), uses boolean atom mask (keeps high-pLDDT residues, drops low-pLDDT residues), raises `ValueError` when threshold filters out all residues.
  - `_submit`: non-200 HTTP, malformed JSON, and missing `"id"` all raise `RuntimeError` (never returns `None` or prints to stdout).
  - `_poll`: `COMPLETE` succeeds after `PENDING`/`RUNNING`/`RATELIMIT`, `ERROR`/`UNKNOWN`/`MAINTENANCE` fail fast with `RuntimeError`, HTTP error raises `RuntimeError`, monotonic timeout raises `TimeoutError`, non-positive `poll_interval`/`timeout` raises `ValueError`.
  - `_download`: multi-member `tar.gz` joins cleanly without blank lines, empty `tar.gz` (no `.tsv`/`.m8`) raises `RuntimeError`, plain-TSV fallback succeeds, non-UTF8 garbage raises `RuntimeError`, non-200 HTTP raises `RuntimeError`.
