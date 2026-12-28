"""Full downstream re-analysis for TsV-N1 (AF2.3 pairs, homomers, Foldseek, peptides).

Transfers the HAdV-5 calibrated AF2.3 two-tier thresholds
(Medium: ipTM >= 0.40 or max_ipSAE >= 0.20; High: ipTM >= 0.55 or max_ipSAE >= 0.40)
to the clean 5-model/complex TsV-N1 ColabFold AF2.3 tables, checks 5-model
consistency (max vs mean) and monomer-fold confounds (vs AF3 monomer pTM from
``foldseek_summary.csv``), computes network topology via ``InteractomeAnalyzer``,
summarizes homomer stoichiometries (2mer-6mer), and runs the fixed
``_peptide_mixin.py`` pipeline.

Usage:
    python analysis/tsv_n1/analyze_tsv_n1.py
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from virus_interactome.interactome_analyzer import InteractomeAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
OUT_ROOT = REPO_ROOT / "analysis" / "tsv_n1" / "outputs"
ANA_OUT = OUT_ROOT / "analysis"
PEP_OUT = OUT_ROOT / "peptides"


def load_data_dir() -> Path:
    with open(PATHS_CONFIG, "r", encoding="utf-8") as fh:
        return Path(json.load(fh)["data_dir"])


def canonical_ppi(ppi: str) -> str:
    parts = str(ppi).strip().lower().replace("-", "_").split("__")
    return "__".join(sorted(parts))


def main() -> None:
    ANA_OUT.mkdir(parents=True, exist_ok=True)
    PEP_OUT.mkdir(parents=True, exist_ok=True)
    data_dir = load_data_dir()

    pairs_df = pd.read_csv(OUT_ROOT / "pairs" / "interactome_data.csv")
    hom_df = pd.read_csv(OUT_ROOT / "homomers" / "interactome_data.csv")
    fs_df = pd.read_csv(data_dir / "tsv_n1" / "3_analysis" / "foldseek" / "foldseek_summary.csv")
    fs_df["monomer"] = fs_df["monomer"].str.strip().str.lower()
    fs_map = fs_df.set_index("monomer").to_dict(orient="index")

    # 1. Pair-level aggregation (max-of-5, mean-of-5, rank-1)
    pairs_df["canon"] = pairs_df["PPI"].map(canonical_ppi)
    cols = ["ipTM", "pTM", "max_ipSAE", "pDockQ", "Best_iLIS", "pLDDT_mean"]
    agg_max = pairs_df.groupby("canon")[cols].max()
    agg_mean = pairs_df.groupby("canon")[["ipTM", "max_ipSAE", "pDockQ"]].mean().add_suffix("_mean5")
    r1 = pairs_df[pairs_df["Model_num"] == 1].set_index("canon")[["ipTM", "max_ipSAE"]].add_suffix("_rank1")
    tbl = agg_max.join(agg_mean).join(r1)

    # Number of models (out of 5) passing Medium threshold per pair
    pairs_df["model_med"] = (pairs_df["ipTM"] >= 0.40) | (pairs_df["max_ipSAE"] >= 0.20)
    tbl["n_models_med"] = pairs_df.groupby("canon")["model_med"].sum()

    # HAdV-5 calibrated AF2.3 tiers (applied to max-of-5 and mean-of-5)
    tbl["af23_med_max"] = (tbl["ipTM"] >= 0.40) | (tbl["max_ipSAE"] >= 0.20)
    tbl["af23_high_max"] = (tbl["ipTM"] >= 0.55) | (tbl["max_ipSAE"] >= 0.40)
    tbl["af23_med_mean5"] = (tbl["ipTM_mean5"] >= 0.40) | (tbl["max_ipSAE_mean5"] >= 0.20)
    tbl["af23_high_mean5"] = (tbl["ipTM_mean5"] >= 0.55) | (tbl["max_ipSAE_mean5"] >= 0.40)

    # Annotate with monomer AF3 pTM and Foldseek best hit
    tbl["orf_a"] = [c.split("__")[0] for c in tbl.index]
    tbl["orf_b"] = [c.split("__")[1] for c in tbl.index]
    tbl["ptm_mono_a"] = [fs_map.get(a, {}).get("ptm", np.nan) for a in tbl["orf_a"]]
    tbl["ptm_mono_b"] = [fs_map.get(b, {}).get("ptm", np.nan) for b in tbl["orf_b"]]
    tbl["mean_mono_ptm"] = tbl[["ptm_mono_a", "ptm_mono_b"]].mean(axis=1)
    tbl["min_mono_ptm"] = tbl[["ptm_mono_a", "ptm_mono_b"]].min(axis=1)
    tbl["fs_target_a"] = [str(fs_map.get(a, {}).get("target", ""))[:45] for a in tbl["orf_a"]]
    tbl["fs_target_b"] = [str(fs_map.get(b, {}).get("target", ""))[:45] for b in tbl["orf_b"]]

    tbl.index.name = "PPI"
    tbl = tbl.sort_values(["af23_high_mean5", "af23_high_max", "ipTM_mean5", "max_ipSAE_mean5"], ascending=False)
    tbl.to_csv(ANA_OUT / "tsv_n1_pairs_276.csv")

    # 2. Monomer-fold confound check
    confound = {}
    for metric in ["ipTM", "ipTM_mean5", "max_ipSAE", "max_ipSAE_mean5", "pDockQ"]:
        valid = tbl[[metric, "mean_mono_ptm", "min_mono_ptm", "pLDDT_mean"]].dropna()
        r_mean, p_mean = spearmanr(valid[metric], valid["mean_mono_ptm"])
        r_min, p_min = spearmanr(valid[metric], valid["min_mono_ptm"])
        r_plddt, p_plddt = spearmanr(valid[metric], valid["pLDDT_mean"])
        confound[metric] = {
            "rho_vs_mean_mono_ptm": round(float(r_mean), 4),
            "p_mean_mono_ptm": float(f"{p_mean:.2e}"),
            "rho_vs_min_mono_ptm": round(float(r_min), 4),
            "rho_vs_pLDDT_mean": round(float(r_plddt), 4),
        }
    (ANA_OUT / "monomer_confound_check.json").write_text(json.dumps(confound, indent=2) + "\n", encoding="utf-8")

    # 3. Network topology via InteractomeAnalyzer on Medium (max-of-5) pairs
    med_edges = tbl[tbl["af23_med_max"]].reset_index()
    if not med_edges.empty:
        net_df = pd.DataFrame(
            {
                "PPI": med_edges["PPI"],
                "Folder": med_edges["PPI"],
                "ipTM": med_edges["ipTM_mean5"],
                "pTM": med_edges["pTM"],
                "Model_num": 1,
                "ipTM_max": med_edges["ipTM"],
                "max_ipSAE_mean5": med_edges["max_ipSAE_mean5"],
                "n_models_med": med_edges["n_models_med"],
            }
        )
        net_csv = ANA_OUT / "network_edges_med.csv"
        net_df.to_csv(net_csv, index=False)
        analyzer = InteractomeAnalyzer(output_path=ANA_OUT, interactome_path=net_csv)
        node_props = analyzer.compute_network_properties(
            weight_col="ipTM", min_weight=0.0, model_agg="mean", include_self_loops=False
        )
        node_props.to_csv(ANA_OUT / "network_node_properties_med.csv")

        G = nx.Graph()
        for _, r in med_edges.iterrows():
            a, b = r["PPI"].split("__")
            G.add_edge(a, b, weight=float(r["ipTM_mean5"]))
        comms = [
            {"community": i + 1, "size": len(c), "proteins": sorted(c)}
            for i, c in enumerate(nx.community.greedy_modularity_communities(G, weight="weight"))
        ]
        (ANA_OUT / "network_communities_med.json").write_text(json.dumps(comms, indent=2) + "\n", encoding="utf-8")
    else:
        node_props = pd.DataFrame()
        comms = []

    # 4. Homomers summary (2mer-6mer, max-of-5 & mean-of-5)
    hom_df["protein"] = hom_df["ORF"].str.strip().str.lower()
    hom_df["copies"] = hom_df["Num_copies"].map(lambda x: int(re.search(r"(\d+)", str(x)).group(1)))
    hom_by_k = hom_df.groupby(["protein", "copies"], as_index=False).agg(
        ipTM_max=("ipTM", "max"),
        ipTM_mean5=("ipTM", "mean"),
        pTM_max=("pTM", "max"),
        plddt_max=("mean_plddt", "max"),
    )
    hom_by_k.to_csv(ANA_OUT / "tsv_n1_homomers_by_k.csv", index=False)
    idx_best = hom_by_k.groupby("protein")["ipTM_mean5"].idxmax()
    hom_best = hom_by_k.loc[idx_best].set_index("protein").sort_values("ipTM_mean5", ascending=False)
    hom_best["mono_ptm"] = [fs_map.get(p, {}).get("ptm", np.nan) for p in hom_best.index]
    hom_best["fs_target"] = [str(fs_map.get(p, {}).get("target", ""))[:50] for p in hom_best.index]
    hom_best.to_csv(ANA_OUT / "tsv_n1_homomers_best_24.csv")

    # 5. Fixed peptide-binder pipeline on TsV-N1 pairs
    pep_analyzer = InteractomeAnalyzer(
        output_path=PEP_OUT,
        interactome_path=OUT_ROOT / "pairs" / "interactome_data.csv",
        cluster_path=OUT_ROOT / "pairs" / "clusters_data.csv",
    )
    pep_analyzer.analyze_peptide_proteins_pairs(
        overwrite=True, cluster_ratio_threshold=5.0, min_peptide_len=5
    )
    cand = pep_analyzer._candidate_clusters.copy()
    cand.to_csv(PEP_OUT / "candidate_clusters.csv", index=False)
    if not cand.empty:
        cand["canon"] = cand["PPI"].map(canonical_ppi)
        cand["ipTM_mean5"] = cand["canon"].map(tbl["ipTM_mean5"])
        cand["max_ipSAE_mean5"] = cand["canon"].map(tbl["max_ipSAE_mean5"])
        cand["af23_med_max"] = cand["canon"].map(tbl["af23_med_max"])
        pep_sum = (
            cand.groupby(["Binder_name", "Peptide_name", "canon", "af23_med_max", "ipTM_mean5", "max_ipSAE_mean5"], as_index=False)
            .agg(
                n_models=("model_num", "nunique"),
                max_ratio=("cluster_ratio", "max"),
                pep_start=("Peptide_start", "min"),
                pep_end=("Peptide_end", "max"),
            )
            .sort_values(["af23_med_max", "ipTM_mean5"], ascending=[False, False])
        )
        pep_sum.to_csv(PEP_OUT / "peptide_pairs_summary.csv", index=False)
    else:
        pep_sum = pd.DataFrame()

    # Print concise report
    print("=== TsV-N1 HETERODIMER COUNTS (276 pairs) ===")
    print(f"  AF2.3 Medium (max-of-5):   {int(tbl['af23_med_max'].sum())}/276")
    print(f"  AF2.3 High   (max-of-5):   {int(tbl['af23_high_max'].sum())}/276")
    print(f"  AF2.3 Medium (mean-of-5):  {int(tbl['af23_med_mean5'].sum())}/276")
    print(f"  AF2.3 High   (mean-of-5):  {int(tbl['af23_high_mean5'].sum())}/276")

    print("\n=== MONOMER-FOLD CONFOUND CHECK (Spearman rho across 276 pairs) ===")
    for m, d in confound.items():
        print(f"  {m:16s}: rho(mean_mono_pTM)={d['rho_vs_mean_mono_ptm']:+.3f} (p={d['p_mean_mono_ptm']:.1e}) | rho(pLDDT)={d['rho_vs_pLDDT_mean']:+.3f}")

    print("\n=== TOP 15 HETERODIMER CANDIDATES ===")
    show = ["ipTM", "ipTM_mean5", "max_ipSAE", "max_ipSAE_mean5", "pDockQ", "n_models_med", "ptm_mono_a", "ptm_mono_b"]
    print(tbl[show].head(15).to_string())

    print("\n=== TOP 12 HOMOMERS (best stoichiometry by ipTM_mean5) ===")
    print(hom_best[["copies", "ipTM_max", "ipTM_mean5", "pTM_max", "mono_ptm", "fs_target"]].head(12).to_string())

    if not node_props.empty:
        print(f"\n=== NETWORK (Medium max-of-5: {len(node_props)} nodes, {len(med_edges)} edges) ===")
        print(node_props.sort_values(["degree", "weighted_degree"], ascending=False).head(8).to_string())

    print(f"\n=== PEPTIDE BINDERS (ratio > 5.0): {len(pep_sum)} unique (Binder, Peptide) pairs ===")
    if not pep_sum.empty:
        print(pep_sum.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
