# Virus Interactome Analysis Pipeline

Complete description of the pipeline for viral proteome interactome analysis, from proteome preparation to downstream structural, network and database-validation analysis. Implemented in the `virus_interactome` package around five core classes: `ProteomeManager`, `InteractomeWriter` (+ `PoolDesigner`), `InteractomeRunner`, `InteractomeProcessor`, and `InteractomeAnalyzer` (composed of a core class + 4 mixins: peptide pipeline, stats, network, validation — see `_peptide_mixin.py`, `_stats_mixin.py`, `_network_mixin.py`, `_validation_mixin.py`). `interactome.py` was split into per-class modules (commit `ed405f7`); no shim — import directly from the package root.

---

## Stage 0 — Proteome Preparation (`ProteomeManager`)

**Input:** FASTA file of the viral proteome.

```python
from virus_interactome import ProteomeManager

pm = ProteomeManager("<virus>_proteome.fa")
```

**Actions:**
1. Load sequences from FASTA (`ProteomeManager(fasta_path)`).
2. Validate residues — only standard amino acids accepted; invalid sequences quarantined in `invalid_sequences`.
3. (Optional) Compute pairwise sequence identity matrix to detect high-similarity pairs (`high_similarity_pairs`) that may inflate the interactome with redundant predictions.
4. (Optional) Compute per-protein physicochemical properties (MW, pI, instability index) via BioPython.

**Key output:** A `ProteomeManager` instance with a clean `sequences` dict `{id: aa_sequence}`.

---

## Stage 1 — Input Generation (`InteractomeWriter`)

**Goal:** Generate one input file per protein pair (heterodimer) to be submitted to a folding engine.

```python
from virus_interactome import InteractomeWriter

writer = InteractomeWriter(proteome_a="<virus>_proteome.fa")
writer.write_interactome_jobs(
    engine="af3",           # or "boltz2", "colabfold"
    output_dir="2_AF/input/",
    mode="intra_pairs",     # all unique (A, B) pairs within the proteome
)
```

**Internal logic:**
- `generate_intra_pairs()` — `combinations(ids, 2)`, canonical ordering (alphabetical) to avoid duplicates `(A,B)` vs `(B,A)`.
- For each pair, builds a `seq_list = [(idA, seqA, countA), (idB, seqB, countB)]`.
- Residue count validation: pairs exceeding the engine limit (`af3`: 5000 aa, `boltz2`: 1600 aa, `colabfold`: 10000 aa) are logged. Files are still written unless `skip_over_threshold=True` (default `False`).
- Writes one `.json` (AF3) or `.yaml` (Boltz2) per pair, or one `colabfold_input.csv` for all ColabFold jobs.
- Naming convention: `{idA}__{idB}` (double underscore).
- Saves an `index.csv` with metadata: `engine, mode, name, idA, idB, countA, countB, total_residues, warnings, file_path`.

**Also supports:**
- `mode="homomers"` — generates `(protein, n_copies)` for n in `[nmin, nmax]`.
- `mode="single"` — monomeric folding.
- `mode="inter_pairs"` — all pairs between two different proteomes (virus–host).

Engine configuration is managed via `_ENGINE_CONFIG` class dict (extension, default threshold). Override per-run with `residue_threshold: Optional[int]`.

---

## Stage 1b — Monomer Input Generation (`InteractomeWriter`, `mode='single'`)

Monomeric folding jobs generated alongside or independently of interactome pairs:

```python
writer = InteractomeWriter("<virus>_proteome.fa")
writer.write_interactome_jobs(
    engine="boltz2",       # or "af3", "colabfold"
    output_dir="2_mono/input/",
    mode="single",
)
```

- Produces one `.yaml` (Boltz2) / `.json` (AF3) per protein; ColabFold writes a single `colabfold_input.csv`.
- `index.csv` metadata: `idA` = protein ID, `idB` = `""`, `countB` = `""`.
- For run monitoring: `InteractomeRunner.check_run(expected_models=1)` (Boltz2) or `expected_models=5` (AF3).

---

## Stage 1c — Pooled ColabFold Input Generation (`PoolDesigner`, Todor et al. 2026)

**Goal:** For large proteomes, instead of one job per pair, partition the proteome into multi-protein "pools" that jointly cover every pairwise combination within a token budget — drastically reducing the number of ColabFold runs.

```python
from virus_interactome import PoolDesigner, InteractomeWriter

writer = InteractomeWriter(proteome_a="<virus>_proteome.fa")
pools = writer.write_pooled_jobs(
    engine="colabfold",
    output_dir="2_pooled/input/",
    token_limit=4000,   # VRAM-dependent — not fixed; ≈4000 aa for ~50 GB GPU
    seed=42,
)
```

- `PoolDesigner.design_pools()` — greedy partitioning algorithm; `coverage_report()` summarizes which pairs are covered. Pairs whose combined length exceeds `token_limit` are uncoverable and logged/excluded.
- `InteractomeWriter.write_pooled_jobs(...)` (ColabFold only) writes:
  - `colabfold_pooled_input.csv` — `id`, colon-separated concatenated sequences (one row per pool).
  - `pool_manifest.csv` — `pool_id`, ordered protein list, `total_aa`, `n_pairs`. Protein order = chain-letter assignment (A, B, C, …).

---

## Stage 2 — Structure Prediction (External)

Prediction runs are submitted externally to the folding engines. The pipeline monitors and manages these runs via `InteractomeRunner`.

### AF3 (AlphaFold 3)
- Input: `.json` files generated in Stage 1.
- Output per pair: subdirectory `{idA}__{idB}/` containing up to **10 models** in `.cif` format (`*model_0.cif` … `*model_9.cif`).

### Boltz2
- Input: `.yaml` files.
- Output per pair: a subdirectory with up to **5 models** in `.cif` format.

### ColabFold (AlphaFold-Multimer)
- Input: `colabfold_input.csv` generated by `InteractomeWriter`.
- Output: ColabFold batch (CSV strategy) dumps all files flat in `output/`. `InteractomeRunner.run_colabfold_csv()` automatically calls `reorganize_colabfold_outputs()` after completion to group files into `{idA}__{idB}/` subdirectories. `.done.txt` marker files are left at the top level so ColabFold can skip completed jobs on re-runs.
- `InteractomeProcessor` supports `engine="colabfold"` and `InteractomeRunner` has dedicated methods (`run_colabfold_fastas`, `run_colabfold_csv`, `check_colabfold_run`).

### Run monitoring (`InteractomeRunner.check_run`)
```python
from virus_interactome import InteractomeRunner

runner = InteractomeRunner(
    path_of_inputs="2_AF/input/",
    path_of_outputs="2_AF/output/",
    mode="af3",
)
status_df = runner.check_run(expected_models=10)
# Returns DataFrame: PPI | num_chain | num_aa | num_models | status
# status ∈ {COMPLETED, RUNNING, PENDING, FAILED}
```

Missing/failed jobs can be re-queued with `runner.write_missing_jobs()`.

---

## Stage 3 — Per-Model Processing (`InteractomeProcessor`)

**Goal:** Parse every `.cif` model, compute all quality metrics, cluster the PAE interface matrix, and save consolidated CSVs. Runs in parallel via `ProcessPoolExecutor`.

```python
from glob import glob
from virus_interactome import InteractomeProcessor

model_files = glob("2_AF/output/**/*model*.cif", recursive=True)

processor = InteractomeProcessor(model_list=model_files, engine="af3")
processor.process_models(output_path="3_results/", max_workers=8)
```

### Per-model pipeline (`process_ppi`)

For each `.cif` file:

1. **Metadata parsing** — extracts `PPI` id and model number from the directory/filename convention:
   - **AF3 / Boltz-2:** 0-based `model_N` (AF3 strips a leading `fold_` via `removeprefix` and splits with `rsplit("_model_", 1)`).
   - **ColabFold:** 1-based rank extracted from the anchored `_(unrelaxed|relaxed)_rank_NNN_` token (`rank_001` = best-ranked model).

2. **Full data loading** — engine-specific parsers (`process_full_data_af3`, `process_full_data_boltz`, `process_full_data_colabfold`) extract:
   - `pae` — full PAE matrix (N×N, Å).
   - `ca_plddts` — per-residue pLDDT scores.
   - `token_chain_ids` — chain assignment per residue.
   - `chain_boundaries_by_res` — chain boundary indices.
   - `iptm`, `ptm` — global confidence scalars.
   - `iptm_chain_pair` — per-chain-pair ipTM matrix.
   - `msa_depth`, `msa_coverage` — MSA statistics.

3. **Plotting (per model, when `save_plots=True`, default):**
   - Written under `{output_path}/plots/{idA}__{idB}/` (the input directory is treated as read-only).
   - pLDDT profile → `*_plddt.png`
   - PAE matrix with chain delimiters → `*_pae.png`

4. **Interface metrics** (only for heterodimers, i.e., 2-chain models):
   - `calculate_all_metrics()` from `metrics.py` — computes:
     - `ipSAE_AB`, `ipSAE_d0dom_AB`, `ipSAE_BA`, `max_ipSAE`, `ipSAE_d0chn_AB/BA`, `ipSAE_d0dom_BA`
     - `pDockQ2_AB`, `pDockQ2_BA`, `pDockQ`
     - `LIS_AB`, `LIS_BA`, `LIA_AB`, `LIA_BA` — Local Interaction Score/Area (Kim et al., 2024)
     - `cLIS_AB/BA`, `cLIA_AB/BA` — contact-filtered LIS/LIA (Cβ–Cβ ≤ 8 Å AND PAE ≤ 12 Å)
     - `iLIS_AB/BA`, `iLIA_AB/BA` — geometric mean of LIS×cLIS and LIA×cLIA (Kim et al., 2025)
     - `Best_LIS`, `Best_iLIS`, `Best_LIA`, `Best_iLIA`
     - `pLDDT_mean`, `pLDDT_mean_A/B`, `pLDDT_median_A/B`
     - `pae_mean`, `pae_mean_A/B/AB`
     - `ipTM`, `pTM_chain_A/B`

5. **PAE interface clustering (DBSCAN):**
   - Extracts the inter-chain PAE submatrix (A→B and B→A, symmetrized by mean).
   - Thresholds low-PAE regions (default < 15 Å) and runs DBSCAN (`eps=10.0`, `min_samples=5`).
   - `cluster_info()` computes per-cluster geometry: `x_len`, `y_len`, `center_x`, `center_y`, `cluster_ratio` (aspect ratio = max_side / min_side).
   - Cluster plot → `{output_path}/plots/{idA}__{idB}/*_cluster.png` (when `save_plots=True`)

6. **Resume logic** — if `interactome_data.csv` already exists, already-processed folders are skipped.

### Outputs

| File | Content |
|---|---|
| `interactome_data.csv` | One row per model — full column list below |
| `clusters_data.csv` | One row per PAE cluster: `PPI, model_num, path, cluster_id, num_points, x_len, y_len, x_min, x_max, y_min, y_max, center_x, center_y, cluster_ratio` |

**`interactome_data.csv` columns (complete):**

| Column | Source |
|---|---|
| `PPI`, `ORF_A`, `ORF_B`, `Folder`, `Model_num` | metadata |
| `ipTM`, `pTM`, `pTM_chain_A`, `pTM_chain_B` | engine output |
| `msa_depth`, `msa_coverage` | engine output |
| `pLDDT_mean`, `pLDDT_mean_A/B`, `pLDDT_median_A/B` | metrics.py |
| `pae_mean`, `pae_mean_A/B/AB` | metrics.py |
| `pDockQ`, `pDockQ2_AB/BA` | metrics.py |
| `LIS_AB/BA`, `LIA_AB/BA` | metrics.py (Kim et al. 2024) |
| `cLIS_AB/BA`, `cLIA_AB/BA` | metrics.py (contact-filtered) |
| `iLIS_AB/BA`, `iLIA_AB/BA` | metrics.py (geometric mean) |
| `Best_LIS`, `Best_iLIS`, `Best_LIA`, `Best_iLIA` | metrics.py |
| `ipSAE_AB/BA`, `max_ipSAE` | metrics.py (Dunbrack 2025) |
| `ipSAE_d0chn_AB/BA`, `ipSAE_d0dom_AB/BA` | metrics.py |

---

## Stage 3b — Monomer Processing (`InteractomeProcessor.process_monomers`)

```python
from glob import glob
from virus_interactome import InteractomeProcessor

mono_cifs = glob("2_mono/output/**/*model*.cif", recursive=True)

processor = InteractomeProcessor(model_list=mono_cifs, engine="boltz2")
processor.process_monomers(output_path="3_mono_results/", max_workers=4)
```

Output: `monomer_data.csv`

| Column | Content |
|---|---|
| `protein_id` | Parsed from parent folder name |
| `cif_path` | Absolute path to the `.cif` file |
| `n_residues` | Sequence length |
| `plddt_mean` | Mean per-residue pLDDT |
| `plddt_median` | Median per-residue pLDDT |

Resume-logic identical to `process_models`: already-processed CIF paths are skipped on re-runs.

---

## Stage 3c — Pooled ColabFold Processing (`InteractomeProcessor.process_pooled`)

**Prerequisite:** run `reorganize_colabfold_outputs()` on the ColabFold output directory first (groups flat output into `{pool_id}/` subdirectories).

```python
from virus_interactome import InteractomeProcessor

InteractomeProcessor.process_pooled(
    pool_manifest="2_pooled/input/pool_manifest.csv",
    cf_output_dir="2_pooled/output/",
    output_path="3_pooled_results/",
)
```

**Pipeline (`_process_pool_model`, classmethod `process_pooled`):**
1. Reads the manifest → finds `{cf_output_dir}/{pool_id}/*.cif` for every pool.
2. Loads each pool CIF once, computes the full metric set, then slices it per chain pair → one dict per canonical protein pair (`A__B` == `B__A`, sorted alphabetically, with pair-scoped `pLDDT_mean` and `pae_mean`), plus `ipTM` and `size_corrected_ipTM` (Todor et al. 2026 size correction: `iptm − (−0.0363 + 0.00447 × sqrt(len_a + len_b))`, applied via `_size_correct_iptm`).
3. Averages metrics over ranks within a pool, then over pools for pairs that appear in more than one (tracked via `n_pools`). Numeric columns are rounded to 4 decimals (consistent with `process_models` and `process_monomers`).
4. Writes `interactome_data.csv` with the **same schema** as `process_models` — `InteractomeAnalyzer` loads it unchanged, no special-casing needed downstream.

---

## Stage 4 — Analysis and Prioritization (`InteractomeAnalyzer`)

**Goal:** Load the processed CSVs and apply biological filters to identify high-confidence interactions and candidate peptide-binding sites.

```python
from virus_interactome import InteractomeAnalyzer

analyzer = InteractomeAnalyzer(output_path="4_analysis/")
analyzer.interactome_path = "3_results/interactome_data.csv"
analyzer.cluster_path    = "3_results/clusters_data.csv"
```

### 4.1 Confidence Tier Classification

```python
tiered_df = analyzer.get_confidence_tiers(
    ipsae_threshold=0.5,
    pdockq2_threshold=0.23,
    msa_threshold=20
)
```

**ipSAE tiers (`Tier` column):**

| Tier | Criteria |
|---|---|
| **Tier 1 — High Confidence** | ipSAE > 0.5 AND pDockQ2 > 0.23 AND msa_depth > 20 |
| **Tier 2 — Specific/Novel** | ipSAE > 0.5 AND pDockQ2 > 0.23 AND msa_depth ≤ 20 |
| **Tier 3 — Weak/Dynamic** | ipSAE > 0.5 AND pDockQ2 ≤ 0.23 |
| **Low Confidence** | ipSAE ≤ 0.5 |

**LIS-based tiers (added alongside, not replacing):**

| Column | Threshold | Source |
|---|---|---|
| `LIS_Tier` | Best LIS ≥ 0.203 AND Best LIA ≥ 3432 | Kim 2024; Qi et al. 2026 (Atlas) |
| `iLIS_Tier` | Best iLIS ≥ 0.223 | Kim 2025 |

### 4.2 Generic Analysis Methods

```python
# Multi-metric range filter
filtered = analyzer.filter_by_metrics({"ipSAE_AB": (0.5, 1.0), "pDockQ2_AB": (0.23, 1.0)})

# Top-N ranking
top = analyzer.get_top_interactions(metric="ipSAE_AB", top_n=20)

# Per-protein summary (degree, mean/max ipSAE, best partner)
summary = analyzer.summarize_by_protein()

# Export edge list for Cytoscape or Gephi
edges = analyzer.export_to_network(output_format="cytoscape")

# Compare two engine runs
merged = analyzer.compare_engines(other_df=boltz_df)

# K-Means clustering on metric space
clustered = analyzer.cluster_interactome_by_metrics(n_clusters=4)
```

### 4.2b Network Topology Analysis

Builds a weighted PPI graph (`networkx`) and computes per-protein centrality metrics — useful for identifying hub proteins (many interactions) and bottlenecks (high betweenness, few but critical connections):

```python
network_df = analyzer.compute_network_properties(weight_col="ipSAE_d0dom_AB", min_weight=0.5)
analyzer.plot_network(network_df, color_by="degree", size_by="weighted_degree")
```

- `_build_ppi_graph(..., include_self_loops=False)` — private helper; canonicalises `A__B`/`B__A`, aggregates multi-rank rows per PPI (`_aggregate_per_ppi`, shared with validation), and builds an undirected weighted `nx.Graph` (homodimer self-loops excluded by default).
- `compute_network_properties(..., include_self_loops=False)` — returns a DataFrame with 8 metrics per protein: `degree`, `weighted_degree`, `betweenness`, `closeness`, `eigenvector`, `clustering_coefficient`, `is_hub`, `is_bottleneck`. Weighted `betweenness` converts confidence weights to shortest-path distances via `distance = 1 / weight` (filtering non-finite/non-positive weights); hub/bottleneck flags use adaptive thresholds (mean + 1σ).
- `plot_network(..., include_self_loops=False)` — spring layout; node size/colour configurable; red border = hub, blue border = bottleneck; labels shown for top-N nodes only.

### 4.2c Database Cross-validation

Cross-checks predicted PPIs against a reference set of experimentally validated interactions (e.g. curated literature CSV, BioGRID/STRING export):

```python
from virus_interactome import DatabaseClient

known = DatabaseClient.from_file(
    "experimental_ppis.csv", col_a="protein_A", col_b="protein_B",
    filters={"confidence": ["medium", "high"]},
)
validated_df = analyzer.validate_against_database(known_ppis=known)
summary = analyzer.validation_summary(validated_df, group_by="Tier", known_ppis=known)
```

- `DatabaseClient.from_file(path, col_a, col_b, filters, extra_cols)` — loads a reference PPI table; pairs are normalised to a directionality-agnostic `frozenset`/sorted-tuple representation (`{A,B}` == `{B,A}`).
- `validate_against_database(known_ppis, id_map=None, ppi_separator="__", model_agg="mean", weight_col=None)` — canonicalises `A__B`/`B__A` and adds an `experimental_support` column (`True`/`False`/`NaN`) to a per-PPI aggregated DataFrame (`model_agg="best"` selects the row with highest `weight_col` per pair). `id_map` translates IDs when the reference DB uses a different naming scheme (default `None` = IDs already match).
- `validation_summary(validated_df, group_by, known_ppis, id_map=None)` — precision / recall / F1 per group (e.g. per `Tier`) plus an `Overall` row. Applies `id_map` when computing the recall denominator (experimental PPIs where **both** proteins are reachable in the predicted interactome, avoiding penalising for proteins never modeled).

### 4.3 Confidence Landscape Visualization

```python
analyzer.plot_confidence_landscape(title="<Virus> Confidence Landscape")
analyzer.plot_interactive_landscape(title="<Virus> Confidence Landscape")
```

- X-axis: pDockQ2 | Y-axis: `ipSAE_d0dom_AB` | Size: √msa_depth | Color: pLDDT (AF colorscale).
- Reference lines: `x=0.23`, `y=0.4`.

### 4.4 Candidate Peptide-Protein Detection (`_get_candidate_clusters`)

Applies geometric filtering on PAE clusters to identify elongated interfaces characteristic of linear peptide-binding motifs:

```python
candidates = analyzer._get_candidate_clusters(
    cluster_ratio_threshold=5.0,
    min_peptide_len=5
)
```

For each candidate: shorter dimension → **Peptide**, longer → **Binder** (receptor protein).

### 4.5 Peptide-Protein Structural Analysis (`analyze_peptide_proteins_pairs`)

For each candidate binder protein:

1. **Structure curation** — extract peptide + binder interface residues from `.cif` using `moleculekit`; save trimmed `.pdb` to `prot_peptide/{binder}/filtered/`.
2. **Reference selection** — model with best pLDDT per binder → `prot_peptide/{binder}/reference_{binder}.pdb`.
3. **Backbone alignment** — align filtered models onto reference by binder Cα atoms → `prot_peptide/{binder}/aligned/`.
4. **Spatial clustering (DBSCAN)** on peptide centroid coordinates across aligned models.
5. **ChimeraX session** (`_create_chimera_session`) — loads reference + aligned models, colors by cluster, displays centroids as spheres.
6. **Summary CSV** — `peptide_binder_info.csv`.

### 4.6 Full Pipeline Entry Point

```python
analyzer.run_full_pipeline(
    ipsae_filter=0.5,
    cluster_ratio_threshold=7.0,
    min_peptide_len=5
)
```

---

## Stage 4b — Structural Homology Search (`FoldseekClient`)

Searches protein monomer structures against Foldseek databases using `FoldseekClient` from `virus_interactome.foldseek`.

```python
from virus_interactome.foldseek import FoldseekClient
from pathlib import Path

client = FoldseekClient(poll_interval=10, timeout=600)
out_dir = Path("4_analysis/foldseek_results")

for protein_id in ["protA", "protB"]:
    cif_path = Path(f"2_mono/output/{protein_id}/{protein_id}_model_0.cif")
    tsv_path = client.search(
        cif_path=cif_path,
        databases=["afdb-swissprot", "pdb100"],
        out_dir=out_dir / protein_id,
        protein_id=protein_id,
    )
    print(f"{protein_id}: {tsv_path}")
```

Expected `monomer_cif_dir` layout (output of `process_monomers`):
```
2_mono/output/
├── protA/
│   └── protA_model_0.cif
└── protB/
    └── protB_model_0.cif
```

`FoldseekClient.search()` is idempotent: if a `.tsv` already exists in `out_dir`, the job is skipped.

### Output per protein

| File | Content |
|---|---|
| `{out_dir}/{protein_id}.tsv` | Raw Foldseek hits (tab-separated, Foldseek m8 format) |

**TSV columns:** `query`, `target`, `fident`, `alnlen`, `mismatch`, `gapopen`, `qstart`, `qend`, `tstart`, `tend`, `evalue`, `bits`

---

## Data Flow Summary

```
<virus>_proteome.fa
    │
    ▼
[ProteomeManager]
    │  clean sequences dict
    ├──────────────────────────────────────────────┐
    ▼                                              ▼
[InteractomeWriter mode=intra_pairs]    [InteractomeWriter mode=single]
    │  {idA}__{idB}.json/.yaml/.csv           │  {pid}.json/.yaml/.csv
    ▼                                          ▼
[AF3 / Boltz2 / ColabFold]          [AF3 / Boltz2 / ColabFold]
    │  {idA}__{idB}/*model_N.cif           │  {pid}/*model_0.cif
    ▼                                          ▼
[InteractomeRunner.check_run]       [InteractomeRunner.check_run
    │  monitors, re-queues                  expected_models=1 or 5]
    ▼                                          ▼
[InteractomeProcessor.process_models]  [InteractomeProcessor.process_monomers]
    │  interactome_data.csv                │  monomer_data.csv
    │  clusters_data.csv                   ▼
    ▼                             [FoldseekClient.search() — per protein]
[InteractomeAnalyzer]                      └  foldseek_results/{pid}.tsv
    ├── get_confidence_tiers()
    ├── filter_by_metrics() / get_top_interactions() / summarize_by_protein()
    ├── export_to_network() / compare_engines() / cluster_interactome_by_metrics()
    ├── compute_network_properties() ──► plot_network()           [Step 1: topology]
    ├── validate_against_database() ──► validation_summary()      [Step 2: DB cross-validation]
    ├── plot_confidence_landscape() / plot_interactive_landscape()
    └── analyze_peptide_proteins_pairs()
            ├── filtered PDBs
            ├── aligned PDBs
            ├── ChimeraX sessions
            └── peptide_binder_info.csv

[Pooled ColabFold path — Todor et al. 2026, large proteomes]
[PoolDesigner.design_pools] ──► [InteractomeWriter.write_pooled_jobs]
    │  pool_manifest.csv               │  colabfold_pooled_input.csv
    ▼
[ColabFold] ──► reorganize_colabfold_outputs() ──► [InteractomeProcessor.process_pooled]
                                                        │  interactome_data.csv (same schema)
                                                        ▼
                                                  [InteractomeAnalyzer]  (loads unchanged)
```

---

## Key Metrics Reference

| Metric | Source | Meaning |
|---|---|---|
| `ipSAE_AB` | `metrics.py` | Interface Symmetrized Aligned Error — TM-score-like, range [0,1], higher = better |
| `ipSAE_d0dom_AB` | `metrics.py` | ipSAE with domain-length-normalized d0 — preferred for ranking short interfaces |
| `ipSAE_d0chn_AB` | `metrics.py` | ipSAE with combined-chain-length-normalized d0 |
| `max_ipSAE` | `metrics.py` | max(ipSAE_AB, ipSAE_BA) |
| `pDockQ2_AB` | `metrics.py` | Docking quality score v2 |
| `pDockQ` | `metrics.py` | Original pDockQ (v1) |
| `LIS_AB/BA` | `metrics.py` | Local Interaction Score: mean of `(1−PAE/12)` for Cβ pairs with PAE ≤ 12 Å |
| `LIA_AB/BA` | `metrics.py` | Count of Cβ pairs with PAE ≤ 12 Å |
| `cLIS_AB/BA` | `metrics.py` | Contact-filtered LIS: same + Cβ–Cβ dist ≤ 8 Å |
| `cLIA_AB/BA` | `metrics.py` | Count of contact-filtered Cβ pairs |
| `iLIS_AB/BA` | `metrics.py` | sqrt(LIS × cLIS) — Kim et al. 2025 |
| `iLIA_AB/BA` | `metrics.py` | sqrt(LIA × cLIA) |
| `Best_LIS` | `metrics.py` | max(LIS_AB, LIS_BA) |
| `Best_iLIS` | `metrics.py` | max(iLIS_AB, iLIS_BA) |
| `pLDDT_mean` | `metrics.py` | Mean per-residue confidence across the complex |
| `pae_mean_AB` | `metrics.py` | Mean PAE of cross-chain submatrix (symmetrized) |
| `ipTM` | engine output | Inter-chain predicted TM-score |
| `msa_depth` | engine output | Effective sequences in MSA — evolutionary support |
| `cluster_ratio` | `InteractomeProcessor` | PAE cluster aspect ratio — high value → peptide-like linear interface |

### Literature-validated thresholds

| Use case | Threshold | Source |
|---|---|---|
| High-confidence heterodimer (dual) | Best LIS ≥ 0.203 AND Best LIA ≥ 3432 | Kim 2024; Qi et al. 2026 (Atlas) |
| High-confidence heterodimer (single) | Best iLIS ≥ 0.223 | Kim 2025 |
| High-quality for ML training | Best LIS ≥ 0.4 AND pLDDT ≥ 80 | Qi et al. 2026 (MPBind) |
| ~90% precision (low recall) | Best LIS ≥ 0.6 | Qi et al. 2026 |

---

## File and Directory Conventions

```
ppi_data/{virus}/
├── 0_proteomes/curated/
│   └── <virus>_proteome.fa
├── 2_{engine}/
│   ├── input/
│   │   ├── index.csv
│   │   ├── {engine}_{idA}__{idB}.json/.yaml
│   │   └── colabfold_input.csv       (ColabFold only)
│   └── output/                       (read-only input to InteractomeProcessor)
│       └── {idA}__{idB}/
│           └── *model_0.cif ... *model_N.cif
├── 2_mono/
│   ├── input/
│   └── output/
│       └── {protein_id}/
│           └── *model_0.cif
└── 3_results/
    ├── interactome_data.csv
    ├── clusters_data.csv
    ├── monomer_data.csv
    ├── plots/
    │   └── {idA}__{idB}/
    │       ├── *_plddt.png
    │       ├── *_pae.png
    │       └── *_cluster.png
    └── prot_peptide/
        └── {binder}/
            ├── reference_{binder}.pdb
            ├── filtered/
            └── aligned/
```
