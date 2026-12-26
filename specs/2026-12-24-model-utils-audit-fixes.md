<!-- Edit in place when intent or contract changes; explain why in the commit message. No parallel "v2" files. -->
# Block 1B: `model.py` and `utils.py` Audit Fixes and Unit Tests

- Date: 2026-12-24
- Scope: `virus_interactome/model.py`, `virus_interactome/utils.py`, `tests/unit/test_model.py`, `tests/unit/test_utils.py`
- Workflow: follows `specs/WORKFLOW.md` (Subagent A Test Writer blind to implementation → Subagent B Test Gap Hunter → Orchestrator implements → `code` review by cross-model reviewer).

## Intent

**What.** Fix the 5 parsing, monomer-safety, and validation bugs in `virus_interactome/model.py` and
`virus_interactome/utils.py` identified in `tfm-vault/wiki/open-questions/2026-12-23-core-code-and-tests-audit.md`
(Block 1B), and strengthen `tests/unit/test_model.py` and `tests/unit/test_utils.py` with independent behavioural
tests. (Out of scope for Block 1B: Boltz ChimeraX visualization helper `model.py:210`.)

**Why.** Real HAdV-5 outputs inspected on 2026-12-24 (e.g. `adeno/5_AF2_multimer/output/E1B_55K__hexon/E1B_55K__hexon.a3m`,
`adeno/2_AF/output/e3_cr1_alpha0__3mer/fold_e3_cr1_alpha0_3mer_model_2.cif`) trigger silent parsing bugs:
`parse_msa_metrics` treats ColabFold's `#496,952\t1,1` header as the query sequence (clamping `msa_coverage` to
`1.0`), `Model.id` returns `""` on AF3 `fold_*` filenames, `reorganize_colabfold_outputs` splits protein IDs
containing underscores (`E1B_55K`), `_relaxed_` ColabFold PDBs silently get `msa_depth == 0`, and monomer / `Path`
inputs crash or fabricate `iptm`.

**Never (anti-goals; breaking one is a BLOCKER).**
1. Never change ColabFold's `iptm_chain_pair` manual estimation formula (`virus_interactome@33a33d0:virus_interactome/model.py:353-373`,
   `utils.py:368-387`) or any parked confidence threshold. (Note: fixing `parse_msa_metrics` fixes inflated depth
   and forced `1.0` coverage on ColabFold `.a3m` files; previously computed CSVs stay untouched until re-analysis.)
2. Keep `Model.model_num` extracting the **1-based rank** for ColabFold (`_rank_001_` → `1`, best-ranked model,
   confirmed by Daniel on 2026-12-24; AF3/Boltz use 0-based `model_0`). Document this explicitly.
3. Never change existing public parameter names, positional parameter order, or return dictionary key names.
   (Allowed widening: `str | Path` input support in `parse_msa_metrics` and `process_full_data_af3`; returning `None`
   instead of fabricated `0` for absent `ptm`/`iptm` and raising `KeyError`/`ValueError` when required `"pae"` is
   missing or Boltz shapes mismatch.)
4. Never hard-code machine paths, parameters, or `/media/DATA/ppi_data/aav/`.
5. Never commit data files or add AI/agent attribution in commits.

Author: drafted by the agent, approved by Daniel in conversation on 2026-12-24

## Contract

### Exact public signatures (parameter order and names preserved)
In `virus_interactome/utils.py`:
- `parse_msa_metrics(a3m_path: str | Path) -> Dict[str, float]`
- `process_full_data_boltz(mol_file: str, pae_file: str | None = None, plddt_file: str | None = None, pde_file: str | None = None, confidence_file: str | None = None) -> dict`
- `process_full_data_colabfold(mol_file: str, scores_json_path: str | None = None) -> dict`
- `process_full_data_af3(mol_file: str | Path, json_path: str | Path | None = None, summary_json_path: str | Path | None = None) -> dict`
- `reorganize_colabfold_outputs(output_dir: str | Path, dry_run: bool = False) -> int`

In `virus_interactome/model.py`:
- `Model(model_path: str | Path, engine: Engine | str = Engine.COLABFOLD, is_complex: bool | None = None, extra_files: dict[str, Path] | None = None)`
- Properties: `id`, `model_num`, `metrics`, `data`, `molecule`, `pae`, `plddt`, `plddt_summary`, `pae_summary`

### Required behaviour fixes
1. **`parse_msa_metrics(a3m_path)` (`utils.py`):**
   - Accepts `str | Path`; returns `{"msa_depth": 0, "msa_coverage": 0.0}` if file does not exist or has no valid
     query sequence.
   - Properly parses standard FASTA / ColabFold `.a3m`:
     - Ignores comment/header lines starting with `#` (e.g. `#496,952\t1,1`) and blank lines.
     - Joins wrapped multi-line sequence lines between `>` headers into one sequence record.
     - Strips lowercase A3M insertion letters (`a-z`) from sequences before counting aligned non-gap residues
       (characters other than `-` and `.`).
   - `query` = first FASTA sequence record; `query_len` = length of query after stripping lowercase, `-`, `.`.
     If `query_len == 0` → return `{"msa_depth": 0, "msa_coverage": 0.0}` (no `ZeroDivisionError`).
   - `msa_depth = len(sequences) - 1`.
   - `msa_coverage = round(mean(min(1.0, aligned_non_gaps / query_len) for hit in hits), 3)` if `msa_depth > 0`
     else `0.0`.
2. **AF3 `Model.id`, tail-anchored `_model_` parsing, and ColabFold `Model.model_num` (`model.py`):**
   - For `Engine.AF3`: `_get_id_from_path()` uses `stem.rsplit("_model_", 1)[0].removeprefix("fold_")`, so
     `fold_e3_cr1_alpha0_3mer_model_2.cif` → `"e3_cr1_alpha0_3mer"`, `my_model_prot_model_0.cif` → `"my_model_prot"`,
     and `e3_cr1_model_0.cif` → `"e3_cr1"` (never `""`).
   - For `Engine.BOLTZ`: `_get_id_from_path()` uses `stem.rsplit("_model_", 1)[0]`.
   - For `Engine.AF3` / `Engine.BOLTZ`: `_get_model_num_from_path()` parses the integer after the last `_model_`
     (returning `None` if absent or non-integer).
   - For `Engine.COLABFOLD`: `_get_model_num_from_path()` extracts the 1-based rank integer after `_rank_`
     (e.g. `_rank_004_` → `4`), returning `None` if absent or non-integer.
3. **`reorganize_colabfold_outputs(output_dir, dry_run=False)` (`utils.py`):**
   - Preserves underscores and dots in both protein A and protein B (e.g. `hexon__E1B_55K_unrelaxed_rank_001_...pdb`,
     `hexon__E1B_55K.a3m`, `hexon__E1B_55K_coverage.png`, `hexon__E1B_55K_env/` → `hexon__E1B_55K/`;
     `protA__P12345.1_unrelaxed_rank_001.pdb`, `protA__P12345.1.a3m` → `protA__P12345.1/`).
   - Matches `{protA}__{protB}` anchored before known ColabFold output suffixes:
     `_(?:unrelaxed|relaxed|scores)_rank_`, `_predicted_aligned_error`, `_coverage\.png$`, `_pae\.png$`,
     `_plddt\.png$`, `_env$`, `\.(?:a3m|json|png|pdb|cif|bibtex|txt|csv)$` (and `.done.txt` skipped).
   - Bare already-created directories (e.g. `ORF52__3`, `hexon__E1B_55K`) are untouched; re-runs are idempotent;
     `dry_run=True` creates zero directories and moves nothing; existing `_env` dir merges cleanly.
4. **Anchored ColabFold `_(unrelaxed|relaxed)_rank_` handling (`utils.py` and `model.py`):**
   - Anchor all ColabFold relaxed/unrelaxed parsing to `_(?:unrelaxed|relaxed)_(?=rank_)` (regex), so protein IDs
     containing `relaxed` or `unrelaxed` (e.g. `unrelaxed_prot__relaxed_partner_relaxed_rank_001.pdb`) are never
     corrupted:
     - `Model._get_id_from_path()` → `"unrelaxed_prot__relaxed_partner"`
     - `Model._resolve_extra_files()` → `unrelaxed_prot__relaxed_partner_scores_rank_001.json`
     - `process_full_data_colabfold()` → finds `unrelaxed_prot__relaxed_partner.a3m` and
       `unrelaxed_prot__relaxed_partner_scores_rank_001.json` for both `_unrelaxed_` and `_relaxed_` PDBs.
5. **Monomer safety, `Path` support, non-protein chain safety, and validation parity (`model.py` and `utils.py`):**
   - `Model._load_colabfold_metrics()`: when `"iptm"` is absent (monomer), `iptm = None` (never `iptm_chain_pair[0,0]`);
     when `"ptm"` is absent, `ptm = None` (not `0`). Missing `"pae"` raises `KeyError`.
   - `process_full_data_boltz()`: when `"pair_chains_iptm"` is missing or `None` (monomer), `iptm_chain_pair = None`
     (no `TypeError`); iterate `np.unique(chain_by_res)` for chain boundaries (so non-protein chains without CA
     never crash `np.min`); remove duplicate `chain_boundaries[chain_id]` assignment.
   - `Model._load_boltz_metrics()`: validate `pae_data.shape[0] == len(plddt_data) == len(chain_by_res)` (raising
     `ValueError` on mismatch); return `None` when `"ptm"` or `"iptm"` is absent in `confidence.json` (not `0`);
     when `"pair_chains_iptm"` is missing/None, `iptm_chain_pair = None`.
   - `process_full_data_af3()`: accept `str | Path` for `mol_file`, `json_path`, `summary_json_path` (using
     `Path` and `rsplit("_model_", 1)` for auto-inference); return `summary_data.get("ptm", None)` and
     `summary_data.get("iptm", None)`; iterate `np.unique(chain_by_res)` and store Python `int` tuples in
     `chain_boundaries_by_atom`.
   - `Model._load_af3_metrics()`: raise `KeyError` if `"pae"` is missing from `full_data` (no silent `array(100)`),
     return `None` when `"ptm"`/`"iptm"` is absent from `summary_data`, iterate `np.unique(chain_by_res)` for
     chain boundaries, and store Python `int` tuples in `chain_boundaries_by_atom`.

## Required Test Coverage Checklist (`tests/unit/test_model.py`, `tests/unit/test_utils.py`)
1. `parse_msa_metrics`:
   - Real-style ColabFold multimer `.a3m` (`#496,952\t1,1`, `>101\t102`, wrapped multi-line query + hits with
     lowercase insertions and gaps, blank lines) → exact analytic `msa_depth` and `msa_coverage` (`< 1.0`).
   - Empty / `#`-only / all-gap query `.a3m` → `{"msa_depth": 0, "msa_coverage": 0.0}` without `ZeroDivisionError`.
2. `Model.id` & `Model.model_num`:
   - AF3 `fold_e3_cr1_alpha0_3mer_model_2.cif` → `id == "e3_cr1_alpha0_3mer"`, `model_num == 2`.
   - AF3 `my_model_prot_model_0.cif` → `id == "my_model_prot"`, `model_num == 0`.
   - ColabFold `protA__protB_unrelaxed_rank_004_alphafold2_multimer_v3_model_5_seed_000.pdb` → `model_num == 4`.
   - Non-matching stem → `model_num is None` (no exception).
3. `reorganize_colabfold_outputs`:
   - Underscores in both protein A and protein B (`E1B_55K__hexon_1_unrelaxed_rank_001.pdb`, `hexon__E1B_55K.a3m`,
     `hexon__E1B_55K_coverage.png`, `hexon__E1B_55K_env/`) → grouped cleanly without truncating at `_`.
   - Dots in protein B (`protA__P12345.1_unrelaxed_rank_001.pdb`, `protA__P12345.1.a3m`) → `protA__P12345.1/`.
   - Idempotent re-run returns `0`; `dry_run=True` creates zero directories; merging existing `_env` dir succeeds;
     `*.done.txt` and bare directories untouched.
4. Anchored ColabFold `_(unrelaxed|relaxed)_rank_` handling:
   - `unrelaxed_prot__relaxed_partner_relaxed_rank_001_alphafold2_multimer_v3_model_1.pdb`:
     - `Model.id == "unrelaxed_prot__relaxed_partner"`, `_resolve_extra_files()["scores"]` ends with
       `unrelaxed_prot__relaxed_partner_scores_rank_001_alphafold2_multimer_v3_model_1.json`.
     - `process_full_data_colabfold` finds `unrelaxed_prot__relaxed_partner.a3m` and computes non-zero `msa_depth`.
5. Monomer safety, `Path` support, and validation parity:
   - ColabFold monomer (`scores.json` without `"iptm"`/`"ptm"`) in `Model` → `metrics.iptm is None`, `metrics.ptm is None`.
   - Boltz monomer (`confidence.json` without `"pair_chains_iptm"`) in `process_full_data_boltz` and `Model` →
     succeeds with `iptm_chain_pair is None`.
   - Boltz shape mismatch in `Model._load_boltz_metrics` → raises `ValueError`.
   - `process_full_data_af3(Path(...))` accepts `Path` and auto-infers JSON paths.
   - AF3 missing `"pae"` in `Model._load_af3_metrics` raises `KeyError`; `chain_boundaries_by_atom` holds Python `int`s.
