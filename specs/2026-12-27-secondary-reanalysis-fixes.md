<!-- Edit this file in place when the intent or contract changes; the git commit message says why. No v2 files. -->
# Task: Block 4A — Re-analysis Secondary Modules Fixes (`_peptide_mixin.py`, `plotting.py`, `databases.py`)

## Intent

**What.** Fix the scientific, crash, and read-only safety bugs identified in the secondary-module audit (`wiki/open-questions/2026-12-26-secondary-modules-audit.md`) across the three modules actively used during re-analysis: `virus_interactome/_peptide_mixin.py`, `virus_interactome/plotting.py`, and `virus_interactome/databases.py`, together with their unit tests (`tests/unit/test_peptide_mixin.py`, `tests/unit/test_plotting.py`, `tests/unit/test_databases.py`, and `TestGetCandidateClusters` in `tests/unit/test_interactome_analyzer.py`).

**Why.**
- **Scientific correctness (`_peptide_mixin.py`):** Commit `59fc72c` (2026-01-26) refactored `InteractomeProcessor.cluster_info` to standard matrix/image coordinates (`rows [:, 0] → y` = Chain A, `cols [:, 1] → x` = Chain B, matching `plot_pae_clusters`), but `_get_candidate_clusters` was never updated and still assumes `x` = Chain A and `y` = Chain B. Verified directly on four post-`59fc72c` HAdV-5 runs (`2026_02_26_AF2.3`, `2026_04_06_AF3`, `2026_04_06_Boltz2`, `2026_04_06_AF2.3`) and applies by code path to all runs produced after `59fc72c`: Binder and Peptide are silently swapped and the wrong chain is sliced using 0-based matrix indices as 1-based PDB `resid`s. Existing post-`59fc72c` outputs on read-only `/media/DATA` (e.g. `2026_02_26_AF2.3/analyzer_results/peptide_binder_info.csv`) are invalid and will be regenerated into clean output directories during re-analysis.
- **AF3/Boltz-2 & read-only compatibility (`plotting.py`):** `plot_interactive_landscape` crashes when `msa_depth` or `pLDDT_mean` is absent (AF3/Boltz-2); `batch_plotting_colabfold` writes PNGs into read-only input folders; `plot_plddt(ax=...)` raises `UnboundLocalError`; `plot_paes(ax=...)` destroys caller figures; `plot_boxplots` and `plot_iptm_vs_ptm` crash on default `output_path=None`.
- **Reference-DB integrity (`databases.py`):** `DatabaseClient.from_file` feeds HAdV-5 experimental validation (`_validation_mixin.py`). Currently `keep_default_na=True` silently turns blank cells or literal `"NA"` protein IDs into `"nan"` pairs (corrupting validation recall), whitespace is not stripped, and `extra_cols` overlapping `col_a`/`col_b` silently collapses the DB to bogus pairs. In addition, `__contains__` previously accepted arbitrary iterables (so `"AB" in client` silently checked `frozenset({'A', 'B'})`); deliberately tightening `__contains__` to accept only 2-element `tuple`/`list` or 1–2 element `set`/`frozenset` of `str` (raising `TypeError` otherwise) prevents silent misuse while staying compatible with `_validation_mixin.py:84`.

**Never (anti-goals; breaking any of these is a blocker).**
1. Never change parked confidence thresholds (`ipSAE 0.5`, `pDockQ2 0.23`, `MSA 20`, `LIS 0.203`, `LIA 3432`, `iLIS 0.223`, `cluster_ratio 7.0/5.0`) (`wiki/decisions/2026-12-20-thresholds-parked-until-reanalysis.md`).
2. Never write plots or output files into read-only input directories when an explicit output directory is provided.
3. Never silently accept legacy pre-`59fc72c` `Cluster_ratio` CSVs under the inverted axis convention without raising an explicit error.
4. Never hard-code machine paths or touch `/media/DATA/ppi_data/aav/`.
5. Never modify ChimeraX `.cxc` command syntax without empirical verification against `/usr/bin/chimerax` (already verified on 2026-12-27: `color #1:1,2 "light coral"`, `shape sphere name C1 radius 3 center 0,0,0 color "cornflower blue" model #5.1`, and `save "/path/with space.cxs"` all succeed with exit code 0).

**Workflow roles (`specs/WORKFLOW.md`):** Subagent A (Test Writer, without reading implementation bodies) writes/updates the tests from this Contract; Subagent B (Test Gap Hunter) audits edge cases; the Orchestrator implements and runs `pytest`; Claude runs the `code` review checkpoint before commit.

Author: drafted by the agent, approved by Daniel on 2026-12-27.

---

## Contract

### 1. `virus_interactome/_peptide_mixin.py`
- **`_get_candidate_clusters(cluster_ratio_threshold=5.0, min_peptide_len=5)`:**
  - If `"cluster_ratio"` is absent and legacy uppercase `"Cluster_ratio"` is present in `self._cluster_data`, raise `ValueError` explaining that pre-`59fc72c` `Cluster_ratio` CSVs used the legacy inverted axis convention and must be regenerated with current `InteractomeProcessor`.
  - Follows `InteractomeProcessor.cluster_info` axis convention strictly:
    - **`y` (`y_min`, `y_max`, `y_len`) = Chain A (`orf_a`, 0-based residue indices).**
    - **`x` (`x_min`, `x_max`, `x_len`) = Chain B (`orf_b`, 0-based residue indices).**
  - Role assignment:
    - When `y_len > x_len` (Chain A spans more residues): `Binder_chain = "A"`, `Binder_name = orf_a`, `Binder_start = int(y_min) + 1`, `Binder_end = int(y_max) + 1`; `Peptide_chain = "B"`, `Peptide_name = orf_b`, `Peptide_start = int(x_min) + 1`, `Peptide_end = int(x_max) + 1`.
    - Otherwise (`x_len >= y_len`, Chain B spans more or equal residues): `Binder_chain = "B"`, `Binder_name = orf_b`, `Binder_start = int(x_min) + 1`, `Binder_end = int(x_max) + 1`; `Peptide_chain = "A"`, `Peptide_name = orf_a`, `Peptide_start = int(y_min) + 1`, `Peptide_end = int(y_max) + 1`.
  - All `*_start` / `*_end` values are 1-based PDB `resid`s (`0-based index + 1`) so `_curate_protein_peptide_models` slices the exact residues identified by `np.argwhere` (never `resid 0`).
- **`_curate_protein_peptide_models(data)`:**
  - When `Peptide_chain == "A"`, swaps chains A and B using the first unused single-character chain ID from `"CDEFGHIJKLMNOPQRSTUVWXYZ0123456789"` not present in `set(mol.chain)` (empirically verified with `moleculekit` `mol.set("chain", ...)` and PDB round-trip). Raises `ValueError` if all 34 candidate single-character IDs are already occupied. Then filters `(chain A) or (chain B and resid {peptide_start} to {peptide_end})`.
- **`_create_binder_alignments(model_to_align, reference_model)`:**
  - Extracts unique Chain A `resid`s from `reference_mol` (`reference_mol.chain == "A"` only) and intersects with `tmp_mol`'s Chain A `resid`s. Raises `ValueError` if no common Chain A CA residues exist.
  - Filters `tmp_mol` to `(chain A and resid <common>) or (chain B)` and aligns on `"chain A and name CA"` against `refsel=f"chain A and resid <common> and name CA"` (`mode="index"`), so missing sidechain/terminal atoms never crash alignment.
- **`_get_reference_structure_for_binder(all_structs)`:**
  - Raises `ValueError` if `all_structs` is empty.
  - Streams PDBs one by one (O(1) RAM: tracks only best median Chain A pLDDT and best path, then loads only the winning PDB) instead of holding all `Molecule` instances simultaneously.
- **`cluster_protein_peptides(aligned_models, reference_model, **kwargs)`:**
  - Excludes DBSCAN noise label `-1` from the returned summary `results_df` (clusters with `label >= 0` only; if all points are noise `-1`, `results_df` is an empty DataFrame with the expected columns `["Cluster_label", "Center_X", "Center_Y", "Center_Z", "Residues"]`, while `extra_info["cluster_labels"]` still records `-1` for unclassified models).
  - For models lacking Chain B CA atoms, stores `[np.nan, np.nan, np.nan]` (not `[0, 0, 0]`) in `extra_info["peptide_centers"]`.
- **`analyze_peptide_proteins_pairs(overwrite=False, **kwargs)`:**
  - Accepts `overwrite: bool = False` (default preserves resume behaviour; when `overwrite=True`, regenerates `filtered/`, `reference_{binder}.pdb`, and `aligned/` files even if they already exist, preventing silent reuse of stale pre-fix PDB caches).
  - Uses `Path` construction (`base_dir / "aligned" / Path(filtered_path).name`) instead of `.replace("filtered", "aligned")`, and stores `aligned_path` explicitly as a column in `ppi_data` before calling `_create_chimera_session`.
  - All-noise binders (`tmp_df.empty` because all models got DBSCAN label `-1`) are **excluded** from `peptide_binder_info.csv` (skip `tmp_df.insert` / `concat` when `tmp_df.empty`), so `peptide_binder_info.csv` contains only real spatial clusters (`Cluster_label >= 0`). Sets `self._binder_data = binder_df` in addition to writing `peptide_binder_info.csv`.
  - Still generates the ChimeraX session (showing the `Unclassified` group) whenever `len(labels) > 0`; skips ChimeraX with a warning only when `len(labels) == 0` (zero valid Chain B CA centroids).
- **`_create_chimera_session(ppi_data, ref_model, cluster_info)`:**
  - Uses `ppi_data["aligned_path"]` when present, falling back to `Path(p).parent.parent / "aligned" / Path(p).name` (never `.str.replace("filtered", "aligned")`).
  - Only emits `color #1:{tmp_sel_str} "{color_str}"` when `tmp_sel_str` is non-empty (no invalid `color #1: ...` syntax).
  - Quotes **every** color argument (`color #1:... "{color_str}"`, `color {pep_id} "{color_str}"`, `shape sphere ... color "{color_str}" model {id}`) and `save "{session_path}"` (all forms empirically verified with `/usr/bin/chimerax --nogui`, exit code 0).
  - Skips emitting a centroid sphere (`shape sphere`) for any row whose `Center_X/Y/Z` is NaN (no bogus `[0, 0, 0]` sphere), and omits `rename #4.{k} ...` / `rename #4 Peptide_centers` when no `#4` sphere was emitted for that group / overall.

### 2. `virus_interactome/plotting.py`
- **`plot_paes(pae_matrix, chain_boundaries=None, chain_ids=None, title=None, save_name=None, ax=None)`:**
  - Tracks `created_fig = ax is None`. Only calls `plt.show()` / `plt.close(fig)` when `created_fig` is `True` (never destroys caller's figure when `ax` is passed). Uses `try/finally` when `created_fig` is `True` so exceptions never leak figures.
- **`plot_plddt(plddts, chain_boundaries=None, chain_ids=None, save_name=None, ax=None)`:**
  - Guard empty `plddts` (`len(plddts) == 0` → raise `ValueError`).
  - Sets `fig = ax.figure` when `ax` is passed and only calls `plt.show()` / `plt.close(fig)` when `created_fig` is `True` (fixes `UnboundLocalError` and caller-figure destruction).
  - Chain boundary loop (`chain_boundaries` uses 0-based inclusive `(start, end)` indices, matching `utils.py:282` where the final chain has `end == len(plddts) - 1`): always appends `chain_id` and midpoint `(start + end) / 2 + 1` (1-based x-axis) for every chain, and draws the red dashed separator `ax.axvline(x=end + 1.5, ...)` only between chains (i.e. when `end + 1 < max_length`, never past the final residue).
  - Legend uses explicit `matplotlib.patches.Patch` handles with the 4 AlphaFold colors and labels (fixing the broken single-item legend).
- **`plot_pae_clusters(submatrix, low_pae_coords, cluster_labels_pae, save_name=None)`:**
  - Coerces `low_pae_coords = np.asarray(low_pae_coords)` so Python lists work as documented; closes `fig` in `try/finally`.
- **`plot_boxplots(data_type, value_matrix, orf_labels, output_path=None)`:**
  - Validates `data_type.lower() in {"plddt", "pae"}`, raising `ValueError` otherwise (matching docstring).
  - When `output_path is None`, calls `plt.show()` instead of crashing in `os.path.join(None, ...)`; wraps in `try/finally: plt.close(fig)`.
- **`plot_iptm_vs_ptm(df, output_path=None)`:**
  - When `output_path is None`, calls `plt.show()` instead of crashing; distinguishes the two `ipTM` vline labels (`ipTM 0.6`, `ipTM 0.8`); wraps in `try/finally: plt.close(fig)`.
- **`batch_plotting_colabfold(ppi_folder, force=False, output_dir=None)`:**
  - When `output_dir` is provided, writes PNGs into `Path(output_dir) / Path(ppi_folder).name` (creating it if needed) and NEVER writes into `ppi_folder`. When `output_dir is None`, preserves legacy sibling-file behavior.
  - Checks if both target PNGs already exist (when `not force`) **before** calling `process_full_data_colabfold`, avoiding unnecessary PDB+JSON parsing. Uses `logger.warning` instead of `print`.
- **`plot_confidence_landscape`:**
  - Wraps figure lifecycle in `try/finally: plt.close(fig)`.
- **`plot_interactive_landscape`:**
  - Uses `include_lowest=True` in `pd.cut(..., bins=[0, 50, 70, 90, 100], include_lowest=True)` so `pLDDT_mean == 0.0` is not dropped to `NaN`.
  - Dynamically constructs `hover_data` including `"ORF_A"`, `"ORF_B"`, `msa_col`, `"Confidence_Level"` only when those columns actually exist in `df`, and passes `hover_name="PPI" if "PPI" in df.columns else None`. Never passes `{None: True}` to `px.scatter`.
- **`plot_network`:**
  - Uses `G[u][v].get("weight", 1.0)` when computing edge widths, safely handles missing `"is_hub"` / `"is_bottleneck"` columns (default `False`), and wraps figure lifecycle in `try/finally: plt.close(fig)`.

### 3. `virus_interactome/databases.py`
- **`DatabaseClient.from_file(path, col_a="protein_A", col_b="protein_B", filters=None, extra_cols=None)`:**
  - Case-insensitive delimiter check: `path.suffix.lower() in {".tsv", ".txt"}`.
  - Reads with `pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)` so literal protein IDs like `"NA"` or `"None"` are preserved verbatim.
  - Validates `filters`: if any filter value is a bare `str` or `bytes` (not a list/set/tuple), raise `TypeError` (preventing silent character iteration). Does not rename CSV header names.
  - Strips leading/trailing whitespace from values in `col_a`, `col_b`, and any column referenced in `filters` (and strips `str(v)` in `filters` values).
  - Applies `filters` first, then drops rows where `col_a == ""` or `col_b == ""` (after `.strip()`) with a warning log showing the dropped count, so blank cells never create `"nan"` or `""` ghost pairs.
  - Deduplicates `keep` columns preserving order (`dict.fromkeys([col_a, col_b] + [c for c in requested_extra if c in df.columns])`), so overlapping `extra_cols` never create duplicate-column DataFrames.
- **`DatabaseClient.__contains__(pair)`:**
  - Accepts either a 2-element `tuple`/`list` `(id_a, id_b)` of `str` (including homodimer `(id_a, id_a)`), OR a `frozenset`/`set` of 1 or 2 `str` (1 for homodimer, 2 for heterodimer).
  - Rejects `str`, `bytes`, non-iterables, wrong-length tuples/lists (e.g. `("A",)` or `("A", "B", "C")`), empty sets, or non-`str` elements (e.g. `float('nan')`, `None`, `int`) by raising `TypeError`. Verified compatible with `_validation_mixin.py:84` for both heterodimers and homodimers.

---

## Tests

- `tests/unit/test_peptide_mixin.py`: updated axis convention tests (`y = Chain A`, `x = Chain B`) including real-data-shaped regression fixtures (`V__pol`: `len(A)=368, len(B)=1198, x=[1007..1168], y=[2..13]` and `E4_ORF3__pVI`: `len(A)=116, len(B)=250, x=[231..237], y=[48..109]`) that fail under the old inverted code; 0-based→1-based slicing; legacy `Cluster_ratio` `ValueError`; `overwrite=True` regenerates stale PDB caches; `output_path` containing `"filtered"`; Chain C collision-safe swap; Chain A CA alignment with missing sidechain atoms; O(1) reference selection & empty guard; `self.binder_data` populated; DBSCAN noise `-1` excluded from `results_df` & all-noise binder excluded from CSV while ChimeraX still writes `Unclassified`; missing Chain B `NaN` centroid (no `[0, 0, 0]` sphere); ChimeraX empty `Residues`, quoted colors on all commands (`color` & `shape sphere`), quoted `save`.
- `tests/unit/test_interactome_analyzer.py`: updated `TestGetCandidateClusters` to match `y = Chain A`, `x = Chain B`, 1-based `*_start`/`*_end`, and legacy `Cluster_ratio` `ValueError`.
- `tests/unit/test_plotting.py`: `plot_paes(ax=...)`, `plot_plddt(ax=...)` + explicit test verifying 0-based inclusive `{"A": (0, 9), "B": (10, 19)}` with `len(plddts) == 20` draws exactly 1 red dashed separator (not at `x = 20`) and keeps both `"A"` and `"B"` x-tick labels + legend `Patch` handles + empty array `ValueError`, `plot_pae_clusters` with Python `list`, `plot_boxplots(output_path=None)` & invalid `data_type`, `plot_iptm_vs_ptm(output_path=None)`, `batch_plotting_colabfold` with `output_dir` (read-only input untouched) and cache skip before parsing, `plot_interactive_landscape` without `msa_depth` / `pLDDT_mean` / `ORF_A` and with `pLDDT_mean == 0.0`, `plot_network` with missing `weight`/`is_hub`/`is_bottleneck`, plus real assertions on the 3 formerly assertion-free tests.
- `tests/unit/test_databases.py`: blank cells dropped after filters (no `"nan"`), literal `"NA"` preserved, whitespace stripped, overlapping `extra_cols` deduplicated, multi-key ANDed `filters`, bare-string `filters` raises `TypeError`, `"AB" in client` / `("A",)` / `(float('nan'), "B")` raise `TypeError`, homodimers `(A, A)` including end-to-end compatibility with `InteractomeAnalyzer.validate_against_database`, reversed duplicates `(A, B)`+`(B, A)`, `.TSV`/`.TXT` uppercase extensions.
