"""Benchmark HAdV-5 confidence metrics across AF2.3, AF3, and Boltz-2.

Evaluates ROC-AUC, PR-AUC (Average Precision), and threshold trade-offs against
the curated HAdV-5 experimental reference set
(``wiki/findings/hadv5-reference-set-curated.csv``) using the clean Step-1 CSVs
under ``analysis/hadv5/outputs/{af23,af3,boltz2}/``.

Reads ``vault_dir`` from ``config/paths.json`` (never hard-coded) and writes
summary CSVs + JSON under git-ignored ``analysis/hadv5/outputs/benchmark/``.

Usage:
    python analysis/hadv5/benchmark_metrics.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
OUTPUTS_ROOT = REPO_ROOT / "analysis" / "hadv5" / "outputs"
BENCHMARK_OUT = OUTPUTS_ROOT / "benchmark"


def load_vault_dir(config_path: Path = PATHS_CONFIG) -> Path:
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    return Path(cfg["vault_dir"])


def canonical_ppi(ppi: str) -> str:
    parts = str(ppi).strip().lower().replace("-", "_").split("__")
    return "__".join(sorted(parts))


def load_reference_subsets(ref_csv: Path) -> Dict[str, Set[str]]:
    """Build standard HAdV-5 positive reference subsets from the curated CSV."""
    ref = pd.read_csv(ref_csv)
    ref["canon"] = ref.apply(
        lambda r: canonical_ppi(f"{r['protein_A']}__{r['protein_B']}"), axis=1
    )

    direct = ref["evidence_tier"] == "direct_hadv5"
    homol = ref["evidence_tier"] == "homologous_adeno"
    pos = direct | homol
    species_c = pos & ref["serotype_group"].isin(["HAdV-5", "HAdV-2"])
    clean = ref["has_caveat"] == "no"

    return {
        "direct_clean": set(ref.loc[direct & clean, "canon"]),
        "direct_all": set(ref.loc[direct, "canon"]),
        "species_c_clean": set(ref.loc[species_c & clean, "canon"]),
        "species_c_all": set(ref.loc[species_c, "canon"]),
        "all_pos_clean": set(ref.loc[pos & clean, "canon"]),
        "all_pos": set(ref.loc[pos, "canon"]),
    }


def prepare_engine_df(engine_dir: Path, engine_key: str) -> pd.DataFrame:
    """Load interactome_data.csv + clusters_data.csv and add symmetric derived metrics."""
    df = pd.read_csv(engine_dir / "interactome_data.csv")
    clus = pd.read_csv(engine_dir / "clusters_data.csv")

    df["canon"] = df["PPI"].map(canonical_ppi)
    df["afm_score"] = 0.8 * df["ipTM"] + 0.2 * df["pTM"]
    df["max_pDockQ2"] = df[["pDockQ2_AB", "pDockQ2_BA"]].max(axis=1)
    df["min_pDockQ2"] = df[["pDockQ2_AB", "pDockQ2_BA"]].min(axis=1)
    df["max_ipSAE_d0dom"] = df[["ipSAE_d0dom_AB", "ipSAE_d0dom_BA"]].max(axis=1)
    df["max_ipSAE_d0chn"] = df[["ipSAE_d0chn_AB", "ipSAE_d0chn_BA"]].max(axis=1)

    # Merge max cluster_ratio per (canon, Model_num); pairs without clusters get 0.0
    clus["canon"] = clus["PPI"].map(canonical_ppi)
    clus_max = (
        clus.groupby(["canon", "model_num"], as_index=False)["cluster_ratio"]
        .max()
        .rename(columns={"model_num": "Model_num"})
    )
    df = df.merge(clus_max, on=["canon", "Model_num"], how="left")
    df["cluster_ratio"] = df["cluster_ratio"].fillna(0.0)

    # Rank-1 flag: 1 for ColabFold, 0 for AF3/Boltz-2
    rank1_val = 1 if engine_key == "af23" else 0
    df["is_rank1"] = df["Model_num"] == rank1_val
    return df


METRICS: List[str] = [
    "ipTM",
    "pTM",
    "afm_score",
    "max_ipSAE",
    "max_ipSAE_d0dom",
    "max_ipSAE_d0chn",
    "pDockQ",
    "max_pDockQ2",
    "Best_iLIS",
    "Best_LIS",
    "Best_iLIA",
    "Best_LIA",
    "pLDDT_mean",
    "cluster_ratio",
]


def aggregate_per_pair(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Aggregate 5 models per pair into a single pair-level table."""
    if mode == "max":
        return df.groupby("canon")[METRICS].max()
    if mode == "mean":
        return df.groupby("canon")[METRICS].mean()
    if mode == "rank1":
        return df.loc[df["is_rank1"]].set_index("canon")[METRICS]
    raise ValueError(f"Unknown aggregation mode: {mode}")


def compute_auc_table(
    engine_tables: Dict[str, pd.DataFrame],
    subsets: Dict[str, Set[str]],
    restrict_pairs: Set[str] | None = None,
    scope_label: str = "full",
) -> pd.DataFrame:
    rows = []
    for eng_name, tbl in engine_tables.items():
        sub_tbl = tbl.loc[tbl.index.isin(restrict_pairs)] if restrict_pairs is not None else tbl
        for subset_name, pos_set in subsets.items():
            y = sub_tbl.index.isin(pos_set).astype(int)
            n_total = len(sub_tbl)
            n_pos = int(y.sum())
            for metric in METRICS:
                scores = sub_tbl[metric].to_numpy(dtype=float)
                roc = roc_auc_score(y, scores)
                pr = average_precision_score(y, scores)
                rows.append(
                    {
                        "scope": scope_label,
                        "engine_agg": eng_name,
                        "subset": subset_name,
                        "n_total": n_total,
                        "n_pos": n_pos,
                        "metric": metric,
                        "roc_auc": round(float(roc), 4),
                        "pr_auc": round(float(pr), 4),
                    }
                )
    return pd.DataFrame(rows)


THRESHOLD_GRID: Dict[str, List[float]] = {
    "ipTM": [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    "afm_score": [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    "pTM": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    "max_ipSAE": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70],
    "max_pDockQ2": [0.10, 0.15, 0.20, 0.23, 0.30, 0.40, 0.50],
    "Best_iLIS": [0.15, 0.20, 0.223, 0.25, 0.30, 0.339, 0.40, 0.50],
    "Best_LIS": [0.15, 0.203, 0.25, 0.30, 0.35, 0.40, 0.50],
}


def compute_threshold_tradeoffs(
    engine_max_tables: Dict[str, pd.DataFrame],
    pos_set: Set[str],
    subset_name: str,
) -> pd.DataFrame:
    rows = []
    for eng, tbl in engine_max_tables.items():
        y = tbl.index.isin(pos_set).astype(int)
        n_total = len(tbl)
        n_pos = int(y.sum())
        base_rate = n_pos / n_total
        for metric, cutoffs in THRESHOLD_GRID.items():
            scores = tbl[metric].to_numpy(dtype=float)
            for thr in cutoffs:
                pred = scores >= thr
                n_pred = int(pred.sum())
                tp = int((pred & (y == 1)).sum())
                fp = n_pred - tp
                recall = tp / n_pos if n_pos else 0.0
                precision = tp / n_pred if n_pred else 0.0
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if (precision + recall) > 0
                    else 0.0
                )
                fpr = fp / (n_total - n_pos) if (n_total - n_pos) else 0.0
                youden_j = recall - fpr
                enrichment = precision / base_rate if base_rate else 0.0
                rows.append(
                    {
                        "engine": eng,
                        "subset": subset_name,
                        "metric": metric,
                        "threshold": thr,
                        "n_pred": n_pred,
                        "tp": tp,
                        "n_pos": n_pos,
                        "recall": round(recall, 4),
                        "precision": round(precision, 4),
                        "f1": round(f1, 4),
                        "fpr": round(fpr, 4),
                        "youden_j": round(youden_j, 4),
                        "enrichment": round(enrichment, 2),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    BENCHMARK_OUT.mkdir(parents=True, exist_ok=True)
    vault_dir = load_vault_dir()
    ref_csv = vault_dir / "wiki" / "findings" / "hadv5-reference-set-curated.csv"
    subsets = load_reference_subsets(ref_csv)

    raw_dfs = {
        key: prepare_engine_df(OUTPUTS_ROOT / key, key)
        for key in ["af23", "af3", "boltz2"]
    }

    # Verify every reference pair exists in AF2.3/AF3 630 space
    all_630 = set(raw_dfs["af3"]["canon"].unique())
    shared_571 = set(raw_dfs["boltz2"]["canon"].unique()) & all_630
    coverage = {}
    for name, s in subsets.items():
        missing_630 = sorted(s - all_630)
        missing_571 = sorted(s - shared_571)
        coverage[name] = {
            "total": len(s),
            "in_630": len(s & all_630),
            "in_571_boltz2": len(s & shared_571),
            "missing_from_630": missing_630,
            "missing_from_boltz2": missing_571,
        }

    # Build pair-level tables for max, mean, rank1
    engine_tables: Dict[str, pd.DataFrame] = {}
    engine_max: Dict[str, pd.DataFrame] = {}
    for eng in ["af23", "af3", "boltz2"]:
        for mode in ["max", "mean", "rank1"]:
            tbl = aggregate_per_pair(raw_dfs[eng], mode)
            engine_tables[f"{eng}_{mode}"] = tbl
            if mode == "max":
                engine_max[eng] = tbl

    auc_full = compute_auc_table(engine_tables, subsets, restrict_pairs=None, scope_label="full")
    auc_571 = compute_auc_table(engine_tables, subsets, restrict_pairs=shared_571, scope_label="shared_571")
    auc_all = pd.concat([auc_full, auc_571], ignore_index=True)
    auc_all.to_csv(BENCHMARK_OUT / "auc_summary.csv", index=False)

    # Threshold trade-offs on key subsets (strict direct_clean, species_c_clean, all_pos)
    thr_frames = [
        compute_threshold_tradeoffs(engine_max, subsets[s], s)
        for s in ["direct_clean", "species_c_clean", "all_pos"]
    ]
    thr_df = pd.concat(thr_frames, ignore_index=True)
    thr_df.to_csv(BENCHMARK_OUT / "threshold_tradeoffs.csv", index=False)

    # Cross-engine Spearman/Pearson correlation on shared 571 pairs (max-of-5)
    corr_rows = []
    for metric in METRICS:
        for e1, e2 in [("af23", "af3"), ("af23", "boltz2"), ("af3", "boltz2")]:
            s1 = engine_max[e1].loc[sorted(shared_571), metric]
            s2 = engine_max[e2].loc[sorted(shared_571), metric]
            corr_rows.append(
                {
                    "metric": metric,
                    "pair": f"{e1}_vs_{e2}",
                    "pearson_r": round(float(s1.corr(s2, method="pearson")), 4),
                    "spearman_rho": round(float(s1.corr(s2, method="spearman")), 4),
                }
            )
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(BENCHMARK_OUT / "engine_correlations.csv", index=False)

    with open(BENCHMARK_OUT / "coverage.json", "w", encoding="utf-8") as fh:
        json.dump(coverage, fh, indent=2)
        fh.write("\n")

    # Print concise report to stdout
    print("=== REFERENCE COVERAGE ===")
    for k, v in coverage.items():
        print(f"  {k:16s}: {v['in_630']:2d}/{v['total']:2d} in 630 | {v['in_571_boltz2']:2d}/{v['total']:2d} in Boltz-2 571 | missing_630={v['missing_from_630']}")

    print("\n=== ROC-AUC & PR-AUC (max-of-5, direct_clean [29] & all_pos [51], FULL scope) ===")
    for sub in ["direct_clean", "species_c_clean", "all_pos"]:
        print(f"\n--- Subset: {sub} (full) ---")
        p = auc_full[(auc_full["subset"] == sub) & (auc_full["engine_agg"].str.endswith("_max"))]
        piv_roc = p.pivot(index="metric", columns="engine_agg", values="roc_auc")
        piv_pr = p.pivot(index="metric", columns="engine_agg", values="pr_auc")
        comb = pd.concat({"ROC": piv_roc, "PR": piv_pr}, axis=1)
        print(comb.sort_values(("PR", "af3_max"), ascending=False).to_string())

    print("\n=== SHARED 571 PAIRS (apples-to-apples, max-of-5, direct_clean) ===")
    p571 = auc_571[(auc_571["subset"] == "direct_clean") & (auc_571["engine_agg"].str.endswith("_max"))]
    comb571 = pd.concat(
        {
            "ROC": p571.pivot(index="metric", columns="engine_agg", values="roc_auc"),
            "PR": p571.pivot(index="metric", columns="engine_agg", values="pr_auc"),
        },
        axis=1,
    )
    print(comb571.sort_values(("PR", "af3_max"), ascending=False).to_string())

    print("\n=== AGGREGATION COMPARISON (max vs mean vs rank1 on direct_clean, full) ===")
    agg_sub = auc_full[
        (auc_full["subset"] == "direct_clean")
        & (auc_full["metric"].isin(["ipTM", "afm_score", "max_ipSAE", "max_pDockQ2", "Best_iLIS"]))
    ]
    print(agg_sub.pivot(index="metric", columns="engine_agg", values="pr_auc").to_string())


if __name__ == "__main__":
    main()
