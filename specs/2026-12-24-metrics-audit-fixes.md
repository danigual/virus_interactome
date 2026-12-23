<!-- Edit in place when intent or contract changes; explain why in the commit message. No parallel "v2" files. -->
# Block 1A: `metrics.py` Audit Fixes and Analytic Unit Tests

- Date: 2026-12-24
- Scope: `virus_interactome/metrics.py` and `tests/unit/test_metrics.py`

## Intent

**What.** Fix the 5 implementation and test-quality issues identified in the 2026-12-23 core audit of
`virus_interactome/metrics.py` (`tfm-vault/wiki/open-questions/2026-12-23-core-code-and-tests-audit.md`), and
upgrade `tests/unit/test_metrics.py` with independent, hand-verifiable analytic tests plus full coverage of
`calculate_all_metrics` and edge cases.

**Why.** Every downstream interactome table, validation score, and figure in the TFM depends on `metrics.py`.
Currently `calculate_all_metrics` has 0% test coverage, `calculate_ipsae` passes mismatched atom/residue arrays
to `classify_chains`, `calculate_LIS` crashes on monomers, and unscaled `[0, 1]` Boltz-2 pLDDTs would silently
collapse `pDockQ`/`pDockQ2` near zero if passed directly.

**Never (anti-goals; breaking one is a BLOCKER).**
1. Never change any parked confidence threshold or frozen formula constant (`virus_interactome@aaa5e9d:virus_interactome/metrics.py`:
   Bryant 2022 pDockQ, Zhu 2023 pDockQ2, Kim 2024/2025 LIS/cLIS/iLIS, Dunbrack 2025 ipSAE `d0` formula, and
   frozen code choices: 10 Å ipSAE PAE cutoff and `iLIS = 0` when `cLIA == 0`; see
   `tfm-vault/wiki/open-questions/thresholds-code-vs-papers.md`).
2. Never change numerical outputs for valid protein heterodimers on `[0, 100]` pLDDT scale: keep the existing
   AF3 dimer regression checks (`tests/conftest.py` `dummy_mol_path` / `dummy_json_path`, baseline
   `virus_interactome@aaa5e9d`, `atol=1e-6` for `pDockQ`/`pDockQ2`/`LIS`/`LIS_family` and `atol=1e-4` for `ipSAE`).
3. Never change output DataFrame column names/order, dict keys of `calculate_all_metrics`, or public parameter names.
4. Never hard-code machine paths, parameters, or `/media/DATA/ppi_data/aav/`.
5. Never commit data files or add AI/agent attribution in commits.

Author: drafted by the agent, approved by Daniel in conversation on 2026-12-24

## Contract

### Exact public signatures (parameter names preserved)
- `ptm_func(x: float | np.ndarray, d0: float) -> float | np.ndarray`
- `calc_d0(L: float, pair_type: str) -> float`
- `calc_d0_array(L: np.ndarray, pair_type: str) -> np.ndarray`
- `classify_chains(chains: np.ndarray, residue_types: np.ndarray) -> dict`
- `calculate_pdockq(mol_file, plddt_by_res: np.ndarray, pDockQ_cutoff: float = 8.0) -> pd.DataFrame`
- `calculate_pdockq2(mol_file, plddt_by_res: np.ndarray, pae_matrix: np.ndarray, pDockQ_cutoff: float = 8.0) -> pd.DataFrame`
- `calculate_LIS_family(mol_file, pae_matrix: np.ndarray, pae_cutoff: float = 12.0, contact_dist: float = 8.0) -> pd.DataFrame`
- `calculate_LIS(mol_file, pae_matrix: np.ndarray, threshold: float = 12.0) -> pd.DataFrame`
- `calculate_ipsae(mol_file, pae_matrix: np.ndarray, pae_cutoff: float = 10.0) -> pd.DataFrame`
- `calculate_all_metrics(mol_file, all_metrics: dict) -> dict`

### Required behaviour fixes
1. **Atom vs residue alignment in `classify_chains` (`calculate_ipsae`):**
   - `calculate_ipsae` passes `mol.resname[cb_mask]` (same length as `chains = mol.chain[cb_mask]`), never
     unmasked atom-level `mol.resname`.
   - `classify_chains` raises `ValueError` if `len(chains) != len(residue_types)`.
   - Note: because `cb_mask` selects protein `CB` (or `GLY CA`), nucleic-acid residues do not appear in `cb_mask`;
     nucleic-acid classification and `d0` clamping (`min_value=2.0`) are verified directly via `classify_chains`
     and `calc_d0`/`calc_d0_array`.
2. **Monomer safety in `calculate_LIS_family` and `calculate_LIS`:**
   - For structures with `< 2` unique chains, `calculate_LIS_family` returns an empty DataFrame with explicit
     columns `["chain1", "chain2", "LIS", "LIA", "cLIS", "cLIA", "iLIS", "iLIA", "LIR", "cLIR"]`.
   - `calculate_LIS` returns an empty DataFrame with explicit columns `["chain1", "chain2", "LIS"]` (no `KeyError`).
3. **Robust `calculate_all_metrics`:**
   - Converts `all_metrics["pae"]`, `all_metrics["cb_plddts"]`, and `all_metrics["token_chain_ids"]` via
     `np.asarray(...)` so plain Python lists work identically to NumPy arrays.
   - Validates shapes: `pae` is 2D square `N × N`, `len(cb_plddts) == N`, `len(token_chain_ids) == N`, and
     `N == int(cb_mask.sum())`; raises `ValueError` on mismatch.
   - Derives `unique_chains` from sorted `np.unique(mol.chain[cb_mask])`; raises `ValueError` if `< 2` chains.
     For `>= 2` chains, uses `chain_a, chain_b = unique_chains[0], unique_chains[1]` (documented heterodimer /
     first-two-chains behaviour) while preserving all existing output dict keys:
     `pLDDT_mean`, `pLDDT_mean_A`, `pLDDT_mean_B`, `pLDDT_median_A`, `pLDDT_median_B`, `pae_mean`, `pae_mean_A`,
     `pae_mean_B`, `pae_mean_AB`, `pDockQ`, `pDockQ2_AB`, `pDockQ2_BA`, `LIS_AB`, `LIS_BA`, `LIA_AB`, `LIA_BA`,
     `cLIS_AB`, `cLIS_BA`, `cLIA_AB`, `cLIA_BA`, `iLIS_AB`, `iLIS_BA`, `iLIA_AB`, `iLIA_BA`, `Best_LIS`,
     `Best_LIA`, `Best_iLIS`, `Best_iLIA`, `LIR_AB`, `cLIR_AB`, `ipSAE_AB`, `ipSAE_BA`, `max_ipSAE`,
     `ipSAE_d0chn_AB`, `ipSAE_d0chn_BA`, `ipSAE_d0dom_AB`, `ipSAE_d0dom_BA`.
   - Missing string columns (`LIR_AB`, `cLIR_AB`) default to `""` (never `0.0`).
4. **pLDDT `[0, 100]` scale guard in `calculate_pdockq` and `calculate_pdockq2`:**
   - Both convert `plddt_by_res` via `np.asarray(plddt_by_res, dtype=float)` and validate scale at function entry
     (before any `npairs == 0` short-circuit).
   - If the array has any value `> 0.0` and `np.nanmax(plddt) <= 1.0` (e.g., raw unscaled Boltz-2 `[0, 1]` pLDDT),
     raise `ValueError` stating that pLDDT must be on the `[0, 100]` scale.
   - Accepted edge risk: a hypothetical 0–100 model where every residue has pLDDT `<= 1.0` would trigger this
     guard (biologically negligible; all-zero arrays remain allowed for synthetic tests).
5. **Warning-free DataFrame construction and `calculate_ipsae`:**
   - Avoid `RuntimeWarning: Mean of empty slice` in `calculate_ipsae` by computing per-residue means only over
     chain1 rows that have at least one valid `< pae_cutoff` pair (numerically identical).
   - Build output DataFrames from a list of row dicts (`pd.DataFrame(rows, columns=...)`) instead of `pd.concat`
     onto an empty DataFrame, avoiding pandas `FutureWarning`.
   - Return `0.0` (float) when `interface_pae_mask.any()` is `False`.

### Self-sufficient analytic formulas (for independent synthetic tests)
- `ptm_func(x, d0) = 1.0 / (1.0 + (x / d0) ** 2)`
- `calc_d0(L, pair_type)`:
  - `L_clamped = max(float(L), 27.0)`
  - `min_val = 2.0 if pair_type == "nucleic_acid" else 1.0`
  - `max(min_val, 1.24 * (L_clamped - 15.0) ** (1.0 / 3.0) - 1.8)`
- `calculate_pdockq` (unordered `combinations(unique_chains, 2)`):
  - Interface = inter-chain Cβ (or GLY Cα) pairs with Euclidean distance `<= pDockQ_cutoff` (default `8.0` Å).
  - `npairs = count(interface_matrix)`. If `npairs == 0` → `0.0`.
  - Otherwise `mean_plddt` = mean of unique interface residues of chain1 concatenated with unique interface residues
    of chain2; `x = mean_plddt * log10(npairs)`; `0.724 / (1 + exp(-0.052 * (x - 152.611))) + 0.018`.
- `calculate_pdockq2` (ordered `permutations(unique_chains, 2)`):
  - Same `<= pDockQ_cutoff` contact mask; `interface_pae = pae[chain1_idx, chain2_idx]`. If `npairs == 0` → `0.0`.
  - `mean_ptm = sum(ptm_func(interface_pae[mask], 10.0)) / npairs`; `mean_plddt` as in `pDockQ`;
    `x = mean_plddt * mean_ptm`; `1.31 / (1 + exp(-0.075 * (x - 84.733))) + 0.005`.
- `calculate_LIS_family` (ordered `permutations(unique_chains, 2)`):
  - `LIS` mask: inter-chain `pae <= pae_cutoff` (inclusive `<=`, default `12.0`). `LIA = count(mask)`.
    `LIS = mean((pae_cutoff - pae[mask]) / pae_cutoff)` if `LIA > 0` else `0.0`.
  - `cLIS` mask: `(pae <= pae_cutoff) & (dist <= contact_dist)` (default `8.0`). `cLIA = count(mask)`.
    `cLIS = mean((pae_cutoff - pae[mask]) / pae_cutoff)` if `cLIA > 0` else `0.0`.
  - Frozen code behaviour: `iLIS = sqrt(LIS * cLIS)` if `(LIA > 0 and cLIA > 0)` else `0.0`;
    `iLIA = sqrt(LIA * cLIA)` if `(LIA > 0 and cLIA > 0)` else `0.0`.
  - `LIR` / `cLIR`: comma-joined sorted unique 0-based chain1-local residue indices with at least one valid pair
    (e.g. `"0,2"`), or `""` when none.
- `calculate_ipsae` (ordered `permutations(unique_chains, 2)`):
  - Interface mask: inter-chain `pae < pae_cutoff` (strict `<`, default `10.0` — frozen code choice).
  - If no pair passes → `ipSAE = ipSAE_d0chn = ipSAE_d0dom = 0.0`.
  - Otherwise, for each variant `d0`:
    - `d0chn = calc_d0(n_chain1 + n_chain2, pair_type)` (scalar)
    - `d0dom = calc_d0(n_unique_iface_chain1 + n_unique_iface_chain2, pair_type)` (scalar)
    - `d0res[i] = calc_d0(count(pae[i, chain2_cols] < pae_cutoff), pair_type)` (per chain1 residue `i`)
  - For each chain1 residue `i` that has ≥1 valid pair in chain2, take the mean of `ptm_func(pae[i, valid_j], d0)`
    over its valid `j` in chain2; then take the **max** over all such chain1 residues `i`.

## Required Test Coverage Checklist (`tests/unit/test_metrics.py`)
1. Analytic synthetic dimer tests (small hand-constructed PDB/CIF or `Molecule` with known coords, PAE, pLDDT):
   - `ptm_func`, `calc_d0`, `calc_d0_array` (including `L < 27` clamp and `"nucleic_acid"` `min_value=2.0`).
   - `classify_chains` (protein vs nucleic acid; length-mismatch `ValueError`).
   - `calculate_pdockq` and `calculate_pdockq2` (exact analytic match + `npairs == 0` returns `0.0` + `[0, 1]` scale `ValueError`).
   - `calculate_LIS_family` (exact analytic match for `LIS`, `LIA`, `cLIS`, `cLIA`, `iLIS`, `iLIA`, `LIR`, `cLIR`;
     `LIA > 0` with `cLIA == 0` yields `LIS > 0`, `cLIS == 0.0`, `iLIS == 0.0`, `cLIR == ""`).
   - `calculate_ipsae` (exact analytic match for `ipSAE`, `ipSAE_d0chn`, `ipSAE_d0dom`; asymmetric `A→B` vs `B→A`;
     no-interface returns float `0.0`; zero `RuntimeWarning` when some residues have no valid pairs).
2. Monomer topology: `calculate_LIS_family`, `calculate_LIS`, `calculate_pdockq`, `calculate_pdockq2`, `calculate_ipsae`
   return empty DataFrames with expected columns; `calculate_all_metrics` raises `ValueError`.
3. `calculate_all_metrics` end-to-end:
   - Non-`A`/`B` chain IDs (e.g. `"X"`, `"Y"`).
   - Plain Python lists for `pae`, `cb_plddts`, `token_chain_ids`.
   - Shape mismatch raises `ValueError`.
   - Missing contacts give `""` (str, not `0.0`) for `LIR_AB`/`cLIR_AB`.
   - Exact numerical checks for `pLDDT_mean_*`, `pae_mean_*`, `Best_*`, `max_ipSAE`.
4. Preserved AF3 dimer regression tests (`dummy_mol_path` / `dummy_json_path`) remain passing within baseline tolerances.
