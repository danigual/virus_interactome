<!-- Edit in place when intent or contract changes; explain why in the commit message. No parallel "v2" files. -->
# Block 2: `interactome_processor.py` Audit Fixes and Unit Tests

- Date: 2026-12-26
- Scope: `virus_interactome/interactome_processor.py`, `tests/unit/test_interactome_processor.py`
- Workflow: follows `specs/WORKFLOW.md` (Subagent A Test Writer blind to implementation → Subagent B Test Gap Hunter → Orchestrator implements → `code` review by cross-model reviewer).

## Intent

**What.** Fix the 6 implementation and safety bugs in `virus_interactome/interactome_processor.py` identified in
`tfm-vault/wiki/open-questions/2026-12-23-core-code-and-tests-audit.md` (Block 2), plus `None` handling for
`iptm_chain_pair`/`ptm`/`iptm` flagged in `tfm-vault/tfm/reviews/2026-12-24-model-utils-audit-fixes-code.md`,
fix the stale `__init__` docstring, and strengthen `tests/unit/test_interactome_processor.py` (including real
`ProcessPoolExecutor` execution). (Out of scope: `cluster_info` internal 2-decimal rounding at `L192-194`.)

**Why.** Currently `process_monomers` crashes on every real (unmocked) run due to an unpicklable local closure,
`process_models` writes PNGs directly into read-only input directories (breaking on `/media/DATA/ppi_data`),
`.round(2)` truncates 0–1 confidence metrics (`ipSAE`, `iLIS`, `ipTM`, `pDockQ2`), `.replace(prefix, "")` corrupts
the second protein name, `_extract_monomer_plddt` swallows invalid engines silently, and `_process_pool_model`
contaminates pair means with unrelated pool chains and creates duplicate rows when pair order reverses across pools.

**Never (anti-goals; breaking one is a BLOCKER).**
1. Never change any parked confidence threshold, DBSCAN defaults (`threshold=15.0, eps=10.0, min_samples=5`), or
   `_size_correct_iptm` coefficients (`-0.036255571`, `0.004470512`).
2. Never write PNGs or any other file into the input model directory when running `process_models`.
3. Never change existing CSV column names, add/remove columns, break `process_pooled` schema compatibility with
   `InteractomeAnalyzer`, or change public positional parameter order.
4. Never change metric calls (`calculate_ipsae`, `calculate_LIS_family`, `calculate_pdockq2`, `calculate_all_metrics`)
   or `metrics_input` dict keys.
5. Never hard-code machine paths, parameters, or `/media/DATA/ppi_data/aav/`.
6. Never commit data files or add AI/agent attribution in commits.

Author: drafted by the agent, approved by Daniel in conversation on 2026-12-26

## Contract

### Public signatures (existing positional args preserved; optional keyword args added at end)
- `InteractomeProcessor(model_list: List[Union[str, Path]], engine: Engine | str = Engine.COLABFOLD, mode: InteractomeMode | str = InteractomeMode.INTRA_PAIRS)`
- `_process_ppi(self, model_file: Union[str, Path], prefix: str = "", plot_dir: Union[str, Path, None] = None, save_plots: bool = True) -> Tuple[Dict[str, Any], pd.DataFrame]`
- `process_models(self, output_path: Union[str, Path] = ".", prefix: str = "", save_plots: bool = True, **kwargs) -> None`
- `_extract_monomer_plddt(cif_path: Union[str, Path], engine: Union[Engine, str]) -> Dict[str, Any]`
- `_monomer_worker(cif_path: Path, engine: Engine, prefix: str = "") -> Dict[str, Any]` (picklable `@staticmethod`)
- `process_monomers(self, output_path: Union[str, Path] = ".", prefix: str = "", **kwargs) -> pd.DataFrame`
- `_process_pool_model(cif_path: Path, chain_to_protein: Dict[str, str], engine: Engine, ppi_separator: str = "__") -> List[Dict[str, Any]]`
- `process_pooled(cls, pool_manifest_path: Union[str, Path], colabfold_output_dir: Union[str, Path], output_path: Union[str, Path], *, ppi_separator: str = "__") -> pd.DataFrame`

### Required behaviour fixes
1. **Picklable `process_monomers` worker:**
   - Replace the local `def _worker` closure with a picklable `@staticmethod` (`_monomer_worker`) invoked via
     `functools.partial(InteractomeProcessor._monomer_worker, engine=self._engine, prefix=prefix)` so real
     `concurrent.futures.ProcessPoolExecutor` runs succeed without `AttributeError: Can't pickle local object`.
2. **Never write PNGs into input directories from `process_models`:**
   - `_process_ppi` accepts `plot_dir: Union[str, Path, None] = None` and `save_plots: bool = True`.
   - If `save_plots` is `False`, no PNG files are written.
   - If `save_plots` is `True` and `plot_dir` is provided, PNGs (`{stem}_plddt.png`, `{stem}_pae.png`,
     `{stem}_cluster.png`) are written to `Path(plot_dir) / path_obj.parent.name` (created automatically),
     leaving `path_obj.parent` untouched (safe on read-only input dirs; assumes unique folder names per run).
   - `process_models` passes `plot_dir=out_dir / "plots"` and `save_plots=save_plots` to `_process_ppi`,
     so `process_models` never writes into the input model directory.
   - Direct calls `_process_ppi(model_file)` without `plot_dir` deliberately preserve the legacy target `path_obj.parent`.
3. **Safe prefix stripping (`removeprefix`):**
   - Both `_process_ppi` and `_monomer_worker` use `dir_name.removeprefix(prefix)` (never `dir_name.replace(prefix, "")`),
     so `"ProtA__ProtB"` with `prefix="Prot"` produces `"A__ProtB"` (not `"A__B"`).
   - Legacy `TestProcessPpi.test_prefix_stripping` (which froze the `.replace` bug) is updated to assert `"A__ProtB"`.
4. **Consistent 4-decimal rounding (`.round(4)`):**
   - `process_models` rounds `interactome_data.csv` and `clusters_data.csv` with `.round(4)` (not `.round(2)`).
   - `process_monomers` rounds `monomer_data.csv` with `.round(4)` (not `.round(2)`).
   - `process_pooled` continues rounding `interactome_data.csv` with `.round(4)`.
   - Note: existing pre-re-analysis 2-decimal CSVs will be regenerated during re-analysis; resume appends cleanly.
5. **Safe `None` metrics, `model.model_num`, docstring alignment, and strict engine validation in `_extract_monomer_plddt`:**
   - `_process_ppi` uses `model.model_num` (so ColabFold `Model_num` is the 1-based rank, matching Daniel's
     2026-12-24 decision; `None` is stored as-is when absent), wraps `chain_ids = np.asarray(md.token_chain_ids)`,
     formats `None` `iptm`/`ptm` as `"N/A"` in the PAE plot title (while storing `m.iptm`/`m.ptm` as-is in row dicts),
     and sets `pTM_chain_A = np.nan`, `pTM_chain_B = np.nan` when `m.iptm_chain_pair is None`.
   - `_extract_monomer_plddt` validates `engine` **before** the `try:` block: normalizes `"boltz2"` (case-insensitive)
     to `Engine.BOLTZ`, converts string `engine` via `Engine(engine.lower())` (raising `ValueError` on invalid
     engines such as `"rosettafold"`), and passes the normalized `Engine` enum member (e.g. `Engine.BOLTZ`) to
     `Model(cif_path, engine=engine_enum)`. Inside `try:`, reads public `model.metrics.ca_plddts` (not private
     `model._metrics.ca_plddts`), keeping `except Exception` only for corrupt/unreadable CIF files (returning NaN).
   - Legacy `TestExtractMonomerpLDDT.test_unsupported_engine_returns_nan` is updated to expect `ValueError`.
   - Fix `__init__` docstring to match actual defaults (`Engine.COLABFOLD`, `InteractomeMode.INTRA_PAIRS`, `'single'`).
6. **Canonical pair naming & pair-scoped means in `_process_pool_model` / `process_pooled`:**
   - In `_process_pool_model`, for every unordered chain pair `(chain_a, chain_b)` with mapped proteins
     `(protein_a, protein_b)`, if `protein_a > protein_b` swap `(chain_a, chain_b)` and `(protein_a, protein_b)`
     so `ORF_A <= ORF_B` and `PPI == f"{ORF_A}{ppi_separator}{ORF_B}"`. (If `protein_a == protein_b`, keep original
     chain order.) Every oriented column (`ipTM = m.iptm_chain_pair[idx_a, idx_b]`, `pTM_chain_A`/`B`,
     `pLDDT_mean_A`/`B`, `pLDDT_median_A`/`B`, `pae_mean_A`/`B`, `pDockQ2_AB`/`BA`, `LIS_AB`/`BA`, `LIA_AB`/`BA`,
     `cLIS_AB`/`BA`, `cLIA_AB`/`BA`, `iLIS_AB`/`BA`, `iLIA_AB`/`BA`, `LIR_AB`, `cLIR_AB`, `ipSAE_AB`/`BA`,
     `ipSAE_d0chn_AB`/`BA`, `ipSAE_d0dom_AB`/`BA`) follows the canonical `(chain_a, chain_b)` order.
   - `pLDDT_mean` is computed over the pair's two chains (`np.concatenate([m.cb_plddts[mask_a], m.cb_plddts[mask_b]])`)
     and `pae_mean` over the pair's combined submatrix (`m.pae[np.ix_(pair_mask, pair_mask)]` where
     `pair_mask = mask_a | mask_b`), unaffected by other chains in the pool. (Old pooled CSVs on disk must be
     regenerated during re-analysis.)
   - If `m.iptm_chain_pair is None`, set `ipTM`, `size_corrected_ipTM`, `pTM_chain_A`, `pTM_chain_B` to `np.nan`.

## Required Test Coverage Checklist (`tests/unit/test_interactome_processor.py`)
1. `process_monomers` with a **real** `concurrent.futures.ProcessPoolExecutor(max_workers=2)` (not `_SyncPool`)
   on real/copied monomer files → succeeds, writes `monomer_data.csv` rounded to 4 decimals, `removeprefix` does
   not strip interior substrings.
2. `process_models` on a read-only input directory (`chmod 0o555`, verified with `not os.access(in_dir, os.W_OK)`
   or skipped if root, restored in `finally`) → succeeds without `PermissionError`, writes PNGs under
   `output_path/plots/<dir_name>/` (zero files created in input dir), and writes `interactome_data.csv` +
   `clusters_data.csv` rounded to 4 decimals (e.g. `0.2234` preserved, not `0.22`). Also test `save_plots=False`
   writes zero PNGs.
3. `_process_ppi`:
   - `prefix="Prot"` on `"ProtA__ProtB"` → `PPI == "A__ProtB"`, `ORF_A == "A"`, `ORF_B == "ProtB"`.
   - `m.iptm_chain_pair is None` → `pTM_chain_A` and `pTM_chain_B` are `np.nan` (no `TypeError`); `m.iptm is None`
     / `m.ptm is None` does not crash plotting or row creation.
   - ColabFold filename (`..._unrelaxed_rank_002_alphafold2_multimer_v3_model_5_seed_000.pdb`) uses `model.model_num`
     (`2`, 1-based rank).
   - `InteractomeMode.MONOMER` and `InteractomeMode.HOMOMERS` early-return branch tested.
4. `_extract_monomer_plddt`:
   - Invalid engine (`"rosettafold"`) raises `ValueError`.
   - `"boltz2"` passes `Engine.BOLTZ` to `Model` and reads public `model.metrics.ca_plddts` (not `_metrics`).
5. `_process_pool_model` & `process_pooled`:
   - 3-chain pool (`A=prot_Z`, `B=prot_A`, `C=prot_M`) with distinct per-chain pLDDTs/PAEs and asymmetric
     `iptm_chain_pair`:
     - Pair `(A, B)` is canonicalized to `PPI == "prot_A__prot_Z"`, `ORF_A == "prot_A"`, `ORF_B == "prot_Z"`,
       with `pLDDT_mean_A` matching `prot_A` (chain B), `pLDDT_mean_B` matching `prot_Z` (chain A), and `ipTM`
       matching `iptm_chain_pair[idx_B, idx_A]`.
     - `pLDDT_mean` and `pae_mean` for `prot_A__prot_Z` depend ONLY on chains A & B (unaffected by extreme
       values in chain C).
   - `process_pooled` across 2 pools where pool 1 lists `prot_A,prot_B` and pool 2 lists `prot_B,prot_A` →
     produces **1** aggregated row (`prot_A__prot_B`, `n_pools == 2`), not 2 duplicate rows.
