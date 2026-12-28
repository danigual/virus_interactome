"""Re-run HAdV-5 peptide-protein binding analysis with fixed `_peptide_mixin.py`.

Uses the clean Step-1 ``interactome_data.csv`` and ``clusters_data.csv`` tables
for AF3 and AF2.3 (``analysis/hadv5/outputs/{af3,af23}/``) and runs
``InteractomeAnalyzer.analyze_peptide_proteins_pairs`` (post-Block-4A fixed
PAE ``y = Chain A / x = Chain B`` and 1-based PDB ``resid`` slicing) into
git-ignored ``analysis/hadv5/outputs/peptides/{af3,af23}/``.

Also cross-references peptide-binding candidates against the curated HAdV-5
reference set and Step-3 multi-engine consensus scores.

Usage:
    python analysis/hadv5/analyze_peptides.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from virus_interactome.interactome_analyzer import InteractomeAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
OUTPUTS_ROOT = REPO_ROOT / "analysis" / "hadv5" / "outputs"
PEPTIDES_OUT = OUTPUTS_ROOT / "peptides"


def canonical_ppi(ppi: str) -> str:
    parts = str(ppi).strip().lower().replace("-", "_").split("__")
    return "__".join(sorted(parts))


def run_engine_peptides(engine_key: str, ratio_threshold: float = 5.0) -> dict:
    eng_in = OUTPUTS_ROOT / engine_key
    eng_out = PEPTIDES_OUT / engine_key
    eng_out.mkdir(parents=True, exist_ok=True)

    analyzer = InteractomeAnalyzer(
        output_path=eng_out,
        interactome_path=eng_in / "interactome_data.csv",
        cluster_path=eng_in / "clusters_data.csv",
    )
    analyzer.analyze_peptide_proteins_pairs(
        overwrite=True,
        cluster_ratio_threshold=ratio_threshold,
        min_peptide_len=5,
    )

    cand = analyzer._candidate_clusters.copy()
    cand_csv = eng_out / "candidate_clusters.csv"
    cand.to_csv(cand_csv, index=False)

    binder_csv = eng_out / "prot_peptide" / "binder_clusters.csv"
    binder_df = pd.read_csv(binder_csv) if binder_csv.exists() else pd.DataFrame()
    return {
        "engine": engine_key,
        "ratio_threshold": ratio_threshold,
        "n_candidate_clusters": len(cand),
        "n_unique_ppis": int(cand["PPI"].nunique()) if not cand.empty else 0,
        "n_unique_binders": int(cand["Binder_name"].nunique()) if not cand.empty else 0,
        "n_binder_cluster_rows": len(binder_df),
        "cand_df": cand,
        "binder_df": binder_df,
    }


def main() -> None:
    PEPTIDES_OUT.mkdir(parents=True, exist_ok=True)
    cons = pd.read_csv(OUTPUTS_ROOT / "consensus" / "hadv5_consensus_all_630.csv").set_index("PPI")

    for eng in ["af3", "af23"]:
        res = run_engine_peptides(eng, ratio_threshold=5.0)
        cand = res["cand_df"]
        bdf = res["binder_df"]
        print(f"\n================ PEPTIDE PIPELINE [{eng.upper()}] (ratio > 5.0) ================")
        print(
            f"Candidate clusters: {res['n_candidate_clusters']} | "
            f"Unique PPIs: {res['n_unique_ppis']} | "
            f"Unique binders: {res['n_unique_binders']} | "
            f"DBSCAN 3D pocket rows: {res['n_binder_cluster_rows']}"
        )
        if not cand.empty:
            cand["canon"] = cand["PPI"].map(canonical_ppi)
            cand["n_med"] = cand["canon"].map(cons["n_med"])
            cand["n_high"] = cand["canon"].map(cons["n_high"])
            cand["ref_status"] = cand["canon"].map(cons["ref_status"])
            cand["consensus_score"] = cand["canon"].map(cons["consensus_score"])
            # Aggregate unique (Binder_name, Peptide_name) pairs
            summary = (
                cand.groupby(["Binder_name", "Peptide_name", "canon", "ref_status", "n_high", "n_med", "consensus_score"], as_index=False)
                .agg(
                    n_models=("model_num", "nunique"),
                    max_ratio=("cluster_ratio", "max"),
                    pep_start=("Peptide_start", "min"),
                    pep_end=("Peptide_end", "max"),
                    binder_start=("Binder_start", "min"),
                    binder_end=("Binder_end", "max"),
                )
                .sort_values(["n_high", "n_med", "consensus_score"], ascending=[False, False, False])
            )
            summary.to_csv(PEPTIDES_OUT / eng / "peptide_pairs_summary.csv", index=False)
            print("\nTop binder proteins (by # unique peptide partners with >=2 Med consensus):")
            cons_sub = summary[summary["n_med"] >= 2]
            print(cons_sub.groupby("Binder_name")["Peptide_name"].apply(list).to_string())
            print(f"\nTop 20 peptide-protein pairs ({eng.upper()}):")
            print(
                summary[
                    ["Binder_name", "Peptide_name", "n_high", "n_med", "n_models", "max_ratio", "pep_start", "pep_end", "ref_status"]
                ]
                .head(20)
                .to_string(index=False)
            )
        if not bdf.empty:
            print("\n3D binding-site clusters (binder_clusters.csv):")
            print(bdf.to_string(index=False))


if __name__ == "__main__":
    main()
