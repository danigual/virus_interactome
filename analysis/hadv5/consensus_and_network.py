"""Multi-engine consensus, network topology, and novel PPI candidates for HAdV-5.

Applies Daniel's approved two-tier per-engine thresholds
(``wiki/decisions/2026-12-28-hadv5-two-tier-confidence-thresholds.md``) to the
clean Step-1 tables (``analysis/hadv5/outputs/{af23,af3,boltz2}/``), computes
multi-engine consensus precision/recall lift, builds the consensus network via
``InteractomeAnalyzer.compute_network_properties``, audits recovered vs missed
reference PPIs, and ranks top novel candidates.

Outputs are written under git-ignored ``analysis/hadv5/outputs/consensus/``.

Usage:
    python analysis/hadv5/consensus_and_network.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Set

import networkx as nx
import numpy as np
import pandas as pd

from virus_interactome.interactome_analyzer import InteractomeAnalyzer

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
OUTPUTS_ROOT = REPO_ROOT / "analysis" / "hadv5" / "outputs"
CONSENSUS_OUT = OUTPUTS_ROOT / "consensus"


def load_vault_dir(config_path: Path = PATHS_CONFIG) -> Path:
    with open(config_path, "r", encoding="utf-8") as fh:
        return Path(json.load(fh)["vault_dir"])


def canonical_ppi(ppi: str) -> str:
    parts = str(ppi).strip().lower().replace("-", "_").split("__")
    return "__".join(sorted(parts))


def load_max_table(engine_key: str) -> pd.DataFrame:
    df = pd.read_csv(OUTPUTS_ROOT / engine_key / "interactome_data.csv")
    df["canon"] = df["PPI"].map(canonical_ppi)
    cols = ["ipTM", "pTM", "max_ipSAE", "pDockQ", "Best_iLIS", "pLDDT_mean"]
    agg_max = df.groupby("canon")[cols].max()
    agg_mean = df.groupby("canon")[["ipTM", "max_ipSAE", "pDockQ"]].mean().add_suffix("_mean5")
    out = agg_max.join(agg_mean)
    return out.add_prefix(f"{engine_key}_")


def eval_mask(mask: pd.Series, pos_set: Set[str], label: str) -> Dict[str, object]:
    n_total = len(mask)
    y = mask.index.isin(pos_set)
    n_pos = int(y.sum())
    n_pred = int(mask.sum())
    tp = int((mask & y).sum())
    recall = tp / n_pos if n_pos else 0.0
    precision = tp / n_pred if n_pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    base = n_pos / n_total if n_total else 0.0
    enrichment = precision / base if base else 0.0
    return {
        "rule": label,
        "n_pred": n_pred,
        "tp": tp,
        "n_pos": n_pos,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "enrichment": round(enrichment, 2),
    }


def main() -> None:
    CONSENSUS_OUT.mkdir(parents=True, exist_ok=True)
    vault_dir = load_vault_dir()
    ref_csv = vault_dir / "wiki" / "findings" / "hadv5-reference-set-curated.csv"
    ref = pd.read_csv(ref_csv)
    ref["canon"] = ref.apply(
        lambda r: canonical_ppi(f"{r['protein_A']}__{r['protein_B']}"), axis=1
    )
    ref_map = ref.set_index("canon").to_dict(orient="index")

    direct_clean = set(
        ref.loc[(ref["evidence_tier"] == "direct_hadv5") & (ref["has_caveat"] == "no"), "canon"]
    )
    species_c_clean = set(
        ref.loc[
            ref["evidence_tier"].isin(["direct_hadv5", "homologous_adeno"])
            & ref["serotype_group"].isin(["HAdV-5", "HAdV-2"])
            & (ref["has_caveat"] == "no"),
            "canon",
        ]
    )
    all_pos = set(ref.loc[ref["evidence_tier"].isin(["direct_hadv5", "homologous_adeno"]), "canon"])
    excluded_legacy = set(
        ref.loc[ref["evidence_tier"].isin(["excluded_contradicted", "excluded_unverified"]), "canon"]
    )

    af3 = load_max_table("af3")
    af23 = load_max_table("af23")
    b2 = load_max_table("boltz2")

    merged = af3.join(af23, how="inner").join(b2, how="left")
    merged["in_boltz2"] = merged["boltz2_pDockQ"].notna()

    # Two-tier per-engine flags (2026-12-28 decision)
    merged["af3_med"] = (
        (merged["af3_ipTM"] >= 0.40)
        | (merged["af3_max_ipSAE"] >= 0.20)
        | (merged["af3_pDockQ"] >= 0.35)
    )
    merged["af3_high"] = (
        (merged["af3_ipTM"] >= 0.50)
        | (merged["af3_max_ipSAE"] >= 0.30)
        | (merged["af3_pDockQ"] >= 0.40)
    )
    merged["af23_med"] = (merged["af23_ipTM"] >= 0.40) | (merged["af23_max_ipSAE"] >= 0.20)
    merged["af23_high"] = (merged["af23_ipTM"] >= 0.55) | (merged["af23_max_ipSAE"] >= 0.40)
    merged["b2_med"] = (merged["boltz2_pDockQ"] >= 0.35).fillna(False)
    merged["b2_high"] = (merged["boltz2_pDockQ"] >= 0.40).fillna(False)

    merged["n_med"] = (
        merged["af3_med"].astype(int)
        + merged["af23_med"].astype(int)
        + merged["b2_med"].astype(int)
    )
    merged["n_high"] = (
        merged["af3_high"].astype(int)
        + merged["af23_high"].astype(int)
        + merged["b2_high"].astype(int)
    )
    merged["af_both_med"] = merged["af3_med"] & merged["af23_med"]
    merged["af_both_high"] = merged["af3_high"] & merged["af23_high"]

    # Composite consensus score for ranking & network edge weight
    # Average of available normalized signals: AF3 (ipTM, pDockQ), AF2.3 (ipTM, max_ipSAE), Boltz-2 (pDockQ if present)
    merged["consensus_score"] = merged[
        ["af3_ipTM", "af3_pDockQ", "af23_ipTM", "af23_max_ipSAE", "boltz2_pDockQ"]
    ].mean(axis=1, skipna=True).round(4)

    # Annotate reference status
    def ref_status(c: str) -> str:
        if c in direct_clean:
            return "direct_hadv5_clean"
        if c in species_c_clean:
            return "species_c_clean_hadv2"
        if c in all_pos:
            tier = ref_map[c]["evidence_tier"]
            cav = "caveat" if ref_map[c]["has_caveat"] == "yes" else "clean"
            return f"{tier}_{cav}"
        if c in excluded_legacy:
            return str(ref_map[c]["evidence_tier"])
        return "novel_unlabeled"

    merged["ref_status"] = [ref_status(c) for c in merged.index]
    merged["is_protease_substrate"] = [
        ref_map[c]["is_protease_substrate"] if c in ref_map else "no" for c in merged.index
    ]
    merged.index.name = "PPI"
    merged.to_csv(CONSENSUS_OUT / "hadv5_consensus_all_630.csv")

    # 1. Consensus precision/recall lift table
    rules = [
        ("AF3 Medium (any)", merged["af3_med"]),
        ("AF2.3 Medium (any)", merged["af23_med"]),
        ("Boltz-2 Medium (pDockQ>=0.35)", merged["b2_med"]),
        ("AF3 High (any)", merged["af3_high"]),
        ("AF2.3 High (any)", merged["af23_high"]),
        ("Boltz-2 High (pDockQ>=0.40)", merged["b2_high"]),
        ("Consensus >=1 engine Med", merged["n_med"] >= 1),
        ("Consensus >=2 engines Med", merged["n_med"] >= 2),
        ("Consensus 3/3 engines Med", merged["n_med"] == 3),
        ("AF3 + AF2.3 both Med", merged["af_both_med"]),
        ("Consensus >=2 engines High", merged["n_high"] >= 2),
        ("AF3 + AF2.3 both High", merged["af_both_high"]),
        ("Consensus 3/3 engines High", merged["n_high"] == 3),
    ]
    lift_sc = pd.DataFrame([eval_mask(m, species_c_clean, lbl) for lbl, m in rules])
    lift_all = pd.DataFrame([eval_mask(m, all_pos, lbl) for lbl, m in rules])
    lift_sc.to_csv(CONSENSUS_OUT / "consensus_lift_species_c_clean.csv", index=False)
    lift_all.to_csv(CONSENSUS_OUT / "consensus_lift_all_pos.csv", index=False)

    # 2. Network topology via InteractomeAnalyzer.compute_network_properties on consensus >=2 Med
    cons_edges = merged[merged["n_med"] >= 2].reset_index()
    net_df = pd.DataFrame(
        {
            "PPI": cons_edges["PPI"],
            "Folder": cons_edges["PPI"],
            "ipTM": cons_edges["af3_ipTM"],
            "pTM": cons_edges["af3_pTM"],
            "Model_num": 0,
            "consensus_score": cons_edges["consensus_score"],
            "n_med": cons_edges["n_med"],
            "n_high": cons_edges["n_high"],
            "ref_status": cons_edges["ref_status"],
        }
    )
    net_edges_csv = CONSENSUS_OUT / "network_edges_ge2med.csv"
    net_df.to_csv(net_edges_csv, index=False)
    analyzer = InteractomeAnalyzer(
        output_path=CONSENSUS_OUT,
        interactome_path=net_edges_csv,
    )
    node_props = analyzer.compute_network_properties(
        weight_col="consensus_score",
        min_weight=0.0,
        model_agg="mean",
        include_self_loops=False,
    )
    node_props.to_csv(CONSENSUS_OUT / "network_node_properties_ge2med.csv")

    # Community detection (greedy modularity) on >=2 Med consensus graph
    G = nx.Graph()
    for _, row in cons_edges.iterrows():
        a, b = row["PPI"].split("__")
        G.add_edge(a, b, weight=float(row["consensus_score"]))
    comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
    comm_summary = [
        {"community": i + 1, "size": len(c), "proteins": sorted(c)}
        for i, c in enumerate(comms)
    ]
    with open(CONSENSUS_OUT / "network_communities_ge2med.json", "w", encoding="utf-8") as fh:
        json.dump(comm_summary, fh, indent=2)
        fh.write("\n")

    # 3. Reference PPIs recovery vs missed (species_c_clean + all_pos)
    ref_view = merged.loc[merged.index.isin(all_pos)].sort_values(
        ["n_high", "n_med", "consensus_score"], ascending=[False, False, False]
    )
    ref_view.to_csv(CONSENSUS_OUT / "reference_ppis_scores.csv")

    # 4. Top novel candidates (not in all_pos)
    novel = merged.loc[~merged.index.isin(all_pos) & (merged["n_med"] >= 2)].sort_values(
        ["n_high", "n_med", "consensus_score"], ascending=[False, False, False]
    )
    novel.to_csv(CONSENSUS_OUT / "novel_candidates_ge2med.csv")

    # Print concise summary
    print("=== CONSENSUS LIFT (species_c_clean: 37 pairs in 630) ===")
    print(lift_sc.to_string(index=False))

    print("\n=== CONSENSUS LIFT (all_pos: 51 pairs in 630) ===")
    print(lift_all[["rule", "n_pred", "tp", "n_pos", "recall", "precision", "f1", "enrichment"]].to_string(index=False))

    print(f"\n=== CONSENSUS NETWORK (>=2 engines Med): {G.number_of_nodes()} proteins, {G.number_of_edges()} edges, {nx.number_connected_components(G)} components ===")
    print("Top 12 hubs (by degree / weighted_degree / betweenness):")
    print(node_props.sort_values(["degree", "weighted_degree"], ascending=False).head(12).to_string())
    print("\nCommunities:")
    for c in comm_summary:
        print(f"  C{c['community']} ({c['size']}): {', '.join(c['proteins'])}")

    print(f"\n=== NOVEL CANDIDATES (>=2 engines Med, not in 51 positive ref): {len(novel)} pairs ===")
    cols_show = [
        "n_high", "n_med", "af3_ipTM", "af3_max_ipSAE", "af3_pDockQ",
        "af23_ipTM", "af23_max_ipSAE", "boltz2_pDockQ", "consensus_score", "ref_status"
    ]
    print(novel[cols_show].head(25).to_string())

    print("\n=== MISSED species_c_clean PPIs (0 engines Med) ===")
    missed_sc = merged.loc[merged.index.isin(species_c_clean) & (merged["n_med"] == 0)].sort_values(
        "consensus_score", ascending=False
    )
    print(f"Count: {len(missed_sc)}/{len(species_c_clean)}")
    print(missed_sc[["af3_ipTM", "af3_max_ipSAE", "af3_pDockQ", "af23_ipTM", "af23_max_ipSAE", "boltz2_pDockQ", "in_boltz2", "is_protease_substrate"]].to_string())


if __name__ == "__main__":
    main()
