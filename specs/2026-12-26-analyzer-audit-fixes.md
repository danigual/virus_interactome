<!-- Edit in place when intent or contract changes; explain why in the commit message. No parallel "v2" files. -->
# Block 3: `interactome_analyzer.py` + Mixins Audit Fixes and Unit Tests

- Date: 2026-12-26
- Scope: `virus_interactome/interactome_analyzer.py`, `virus_interactome/_network_mixin.py`, `virus_interactome/_validation_mixin.py`, `virus_interactome/_stats_mixin.py`, `tests/unit/test_interactome_analyzer.py`
- Workflow: follows `specs/WORKFLOW.md` (Subagent A Test Writer blind to implementation → Subagent B Test Gap Hunter → Orchestrator implements → `code` review by cross-model reviewer).

## Intent

**What.** Fix the 6 logic and crash bugs across `InteractomeAnalyzer` and its three mixins (`_network_mixin`,
`_validation_mixin`, `_stats_mixin`) identified in `tfm-vault/wiki/open-questions/2026-12-23-core-code-and-tests-audit.md`
(Block 3), and strengthen `tests/unit/test_interactome_analyzer.py` with independent behavioural assertions.

**Why.** These modules produce every downstream network centrality table, database validation score, cross-engine
comparison, and K-Means clustering table for the TFM. Currently `betweenness_centrality` is inverted on weighted
graphs (treating confidence as distance), `validate_against_database(model_agg="best")` always crashes,
`validation_summary` returns `recall = NaN` whenever `id_map` is used, homodimers (`A__A`) are double-counted in
protein summaries and network degrees, `compare_engines` creates 5×5 Cartesian products and drops reversed pairs,
`cluster_interactome_by_metrics` crashes on AF3/Boltz-2 all-NaN `msa_depth`, and `models_path.setter` corrupts
every path character when `_models_path == ""`.

**Never (anti-goals; breaking one is a BLOCKER).**
1. Never change any parked confidence threshold in `get_confidence_tiers` or `get_ilis_tiers` (ipSAE 0.5, MSA 20,
   pDockQ2 0.23, LIS 0.203 / LIA 3432, iLIS 0.223).
2. Never change existing output DataFrame column names or positional parameter order of public methods.
   (Intentional bug-fix behaviour changes: `compare_engines` aggregates multi-rank tables to 1 row per canonical
   PPI by default; `_aggregate_per_ppi` canonicalizes `A__B`/`B__A` into one row.)
3. Never hard-code machine paths, parameters, or access the excluded data directory per
   `wiki/decisions/2026-12-21-model-agnostic-agent-workflow`.
4. Never commit data files or add AI/agent attribution in commits.

Author: drafted by the agent, approved by Daniel in conversation on 2026-12-26

## Contract

### Public signatures (existing positional args preserved; optional keyword args added at end)
- `InteractomeAnalyzer._aggregate_df_per_ppi(df: pd.DataFrame, model_agg: str = "mean", weight_col: Optional[str] = None, ppi_separator: str = "__") -> pd.DataFrame` (static helper)
- `InteractomeAnalyzer._aggregate_per_ppi(self, model_agg: str = "mean", weight_col: Optional[str] = None, ppi_separator: str = "__") -> pd.DataFrame`
- `_NetworkMixin._build_ppi_graph(self, weight_col: str, min_weight: float, ppi_separator: str, model_agg: str, include_self_loops: bool = False)`
- `_NetworkMixin.compute_network_properties(self, weight_col: str = "Best_iLIS", min_weight: float = 0.0, ppi_separator: str = "__", model_agg: str = "mean", include_self_loops: bool = False) -> pd.DataFrame`
- `_ValidationMixin.validate_against_database(self, known_ppis: DatabaseClient, id_map: Optional[Dict[str, str]] = None, ppi_separator: str = "__", model_agg: str = "mean", weight_col: Optional[str] = None) -> pd.DataFrame`
- `_ValidationMixin.validation_summary(self, validated_df: pd.DataFrame, group_by: str = "Tier", known_ppis: Optional[DatabaseClient] = None, ppi_separator: str = "__", id_map: Optional[Dict[str, str]] = None) -> pd.DataFrame`
- `_StatsMixin.summarize_by_protein(self, ppi_separator: str = "__") -> pd.DataFrame`
- `_StatsMixin.compare_engines(self, other_df: pd.DataFrame, suffix_self: str = "_a", suffix_other: str = "_b", on: str = "PPI", model_agg: Optional[str] = "mean", weight_col: Optional[str] = None, ppi_separator: str = "__") -> pd.DataFrame`
- `_StatsMixin.cluster_interactome_by_metrics(self, n_clusters: int = 4, metric_cols: Optional[List[str]] = None, random_state: int = 42) -> pd.DataFrame`
- `InteractomeAnalyzer.models_path` setter

### Required behaviour fixes
1. **Correct weighted `betweenness_centrality` & `is_bottleneck` (`_network_mixin.py`):**
   - `weight_col` (`Best_iLIS`, `ipSAE_AB`, `ipTM`, etc.) is a positive confidence/strength score (larger = stronger).
     For every edge with finite `w > max(min_weight, 0.0)`, store both `weight=w` (strength, for `degree(weight="weight")`,
     `eigenvector_centrality`, `clustering`) and `distance=1.0 / w` (cost, smaller = stronger). Skip `NaN` weights
     (never coerce `NaN` to `0.0`).
   - Compute `nx.betweenness_centrality(G, weight="distance", normalized=True)` so shortest paths route through
     the **strongest** interactions, not the weakest ones. (`closeness_centrality(G)` stays unweighted.)
2. **Validation fixes (`_validation_mixin.py`):**
   - `validate_against_database`: accepts optional `weight_col: Optional[str] = None`. When `model_agg == "best"`
     and `weight_col is None`, auto-resolve the first available column in
     `("ipSAE_AB", "ipSAE", "max_ipSAE", "ipTM", "Best_iLIS")` (prioritising ipSAE/ipTM per active decision
     `2026-12-20-thresholds-parked-until-reanalysis`); pass `weight_col=weight_col` and `ppi_separator=ppi_separator`
     to `self._aggregate_per_ppi(...)`.
   - `validation_summary`: accepts optional `id_map: Optional[Dict[str, str]] = None`. When computing
     `n_reachable_experimental` (with `known_ppis`), map each protein ID parsed from `validated_df["PPI"]` through
     `id_map` if provided (ignoring unmapped `None` entries) before checking `pair.issubset(interactome_proteins)`.
     This yields exact non-zero `n_reachable_experimental`, `recall`, and `f1` when `id_map` is used.
3. **Eliminate homodimer (`A__A`) double-counting (`_stats_mixin.py`, `_network_mixin.py`):**
   - In `summarize_by_protein`: when `prot_a == prot_b` (homodimer), record the interaction **once** (not twice)
     for that protein so `mean_ipSAE` and `mean_pDockQ2` are not 2× weighted (`partners` still records `prot_a` as
     a distinct partner).
   - In `_build_ppi_graph` / `compute_network_properties`: default `include_self_loops: bool = False` skips edges
     where `source == target` so homodimer self-loops do not inflate `degree` (+2) or `weighted_degree` (+2w) and
     distort `is_hub`. Setting `include_self_loops=True` includes them.
4. **Canonical `A__B` vs `B__A` pairing & multi-rank aggregation (`interactome_analyzer.py`, `_stats_mixin.py`):**
   - Static helper `_canonicalize_ppi(ppi: str, sep: str = "__") -> tuple[str, bool]`: splits on the first `sep`
     (`split(sep, 1)`); if 2 parts and `a > b`, returns `(f"{b}{sep}{a}", True)`, else `(ppi, False)` (handles IDs
     without `sep` cleanly).
   - `_aggregate_df_per_ppi(df, model_agg, weight_col, ppi_separator)`:
     - Canonicalizes `"PPI"` and, for any row where `was_swapped` is `True`, swaps paired directional columns
       present in `df` (`ORF_A`↔`ORF_B`, `*_AB`↔`*_BA`, and paired `*_A`↔`*_B` columns) before grouping, keeping
       directionality consistent with `interactome_processor.py`.
     - For `model_agg == "best"`, if a PPI group has all-`NaN` `weight_col`, fall back to the group's first row
       instead of crashing on `NaN` index from `idxmax()`.
   - `_aggregate_per_ppi` delegates to `_aggregate_df_per_ppi(self._interactome_data, ...)`.
   - `compare_engines`:
     - When `on == "PPI"`, canonicalizes `"PPI"` (and directional columns) on both `self._interactome_data` and
       `other_df`, and when `model_agg is not None` aggregates both DataFrames via `_aggregate_df_per_ppi` before
       merging so multi-rank tables produce **1 row per canonical PPI** (no Cartesian product) and reversed pairs
       match cleanly.
     - Computes `delta_<col>` only when `pd.api.types.is_numeric_dtype` is `True` on **both** DataFrames.
5. **AF3/Boltz-2 all-`NaN` column safety in `cluster_interactome_by_metrics` (`_stats_mixin.py`):**
   - After selecting `metric_cols`, drop any column that is 100% `NaN` (e.g. `msa_depth` in AF3/Boltz-2) and log
     a `WARNING` naming the dropped columns.
   - If no columns remain after dropping all-NaN columns, raise `ValueError("No non-empty numeric metric columns available for clustering.")`.
   - Remaining partial-NaN cells are imputed with column medians before `StandardScaler` / `KMeans`.
6. **Guard `models_path.setter` against empty `_models_path` (`interactome_analyzer.py`):**
   - Keep `RuntimeError` check (data not loaded) first.
   - If `not self._models_path` (`None` or `""`), raise `ValueError("Cannot relocate models_path: current models_path is empty or unset.")`.
   - Replace only leading prefix on non-`NaN` string entries (preserving `NaN` values rather than converting them
     to `"nan"` via `.astype(str)`).
   - Update legacy `TestModelsPathSetter.test_models_path_relocation` (remove `or old == ""` escape hatch and
     verify both `cluster_data["path"]` and `interactome_data["Folder"]`).

## Required Test Coverage Checklist (`tests/unit/test_interactome_analyzer.py`)
1. `_network_mixin`:
   - Non-uniform weighted diamond graph (`A--B--D` strong `0.9`, `A--C--D` weak `0.1`): `B` has strictly higher
     `betweenness_centrality` than `C` (proving `distance = 1/w`, not inverted).
   - Homodimer `A__A` excluded by default (`include_self_loops=False`, `degree` not inflated by +2); included
     when `include_self_loops=True`.
   - `NaN` weight skipped cleanly even when `min_weight < 0`.
2. `_validation_mixin`:
   - `validate_against_database(..., model_agg="best")` succeeds (both auto-resolved `weight_col` prioritising
     ipSAE/ipTM and explicit `weight_col`) and selects the best rank row per PPI.
   - `validate_against_database(..., id_map=...)` → `validation_summary(..., known_ppis=..., id_map=...)` returns
     exact non-zero `n_reachable_experimental`, `recall`, and `f1`.
   - Reversed duplicates (`A__B` + `B__A`) collapse to 1 canonical row so TP is NOT double-counted (`recall <= 1.0`).
3. `_stats_mixin`:
   - `summarize_by_protein` with homodimer `A__A` (`ipSAE=0.8`) and heterodimer `A__B` (`ipSAE=0.2`): `mean_ipSAE`
     for `A` is `0.5` (`(0.8 + 0.2) / 2`), NOT `0.6`.
   - `compare_engines` on multi-rank tables (3 ranks per PPI in each engine) + reversed pair (`B__A` in `other_df`)
     → 1 row per canonical PPI, directional `_AB`/`_BA` aligned before delta, exact `delta_ipSAE_AB`, and skips
     columns that are string/object in `other_df` without raising `TypeError`.
   - `cluster_interactome_by_metrics` on AF3/Boltz-2 DataFrame where `msa_depth` is 100% `NaN` → logs a warning,
     succeeds, and assigns `km_cluster`; all-NaN across all metric cols raises `ValueError`.
4. `InteractomeAnalyzer`:
   - `_aggregate_per_ppi(model_agg="best", weight_col="ipSAE_AB")` handles a PPI group whose `weight_col` is
     all-`NaN` without crashing, and canonicalizes `B__A` → `A__B` while swapping `_AB`/`_BA` and `ORF_A`/`ORF_B`.
   - `models_path` setter raises `RuntimeError` when unloaded, raises `ValueError` when `_models_path` is `""` or
     `None`, replaces leading prefix on both `cluster_data["path"]` and `interactome_data["Folder"]`, and preserves
     `NaN` entries.
