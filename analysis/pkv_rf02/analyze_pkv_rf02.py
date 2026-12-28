"""Comprehensive PkV-RF02 re-analysis:
1. ITR-canonicalized heterodimer <-> XL-MS merge & coverage audit
2. AF2.3-Multimer recovery of XL-MS pairs across HAdV-5 thresholds, CSM tiers, and clusters
3. Monomer-fold confound check (Spearman rho vs min monomer pTM / pLDDT) & pLDDT>=80 filter audit
4. Homo-oligomer (k=2..6) stoichiometry audit & deduplication
5. Targeted-screen gap & priority table (missing XL-MS pairs ranked by CSM support)

Usage:
    ~/miniconda3/envs/virus_interactome/bin/python analysis/pkv_rf02/analyze_pkv_rf02.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CFG = json.loads((REPO_ROOT / "config" / "paths.json").read_text())
DATA_DIR = Path(PATHS_CFG["data_dir"]) / "pkv_rf02"
VAULT_DIR = Path(PATHS_CFG["vault_dir"])
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def _parse_fasta(fasta_path: Path) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    cur = None
    for line in fasta_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            cur = line[1:].split()[0]
            seqs[cur] = []
        elif cur is not None:
            seqs[cur].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def _build_itr_canon_map(seqs: dict[str, str]) -> dict[str, str]:
    by_seq: dict[str, list[str]] = defaultdict(list)
    for orf, seq in seqs.items():
        by_seq[seq].append(orf)
    canon_map: dict[str, str] = {}
    for _, orfs in by_seq.items():
        rep = sorted(orfs, key=lambda x: int(x.replace("ORF", "")))[0]
        for o in orfs:
            canon_map[o] = rep
    return canon_map


def _canon_pair(a: str, b: str, canon_map: dict[str, str]) -> str:
    ca, cb = sorted((canon_map.get(a, a), canon_map.get(b, b)))
    return f"{ca}__{cb}"


def main() -> None:
    seqs = _parse_fasta(DATA_DIR / "0_proteomes" / "PkV_RF02_protein_clean.fasta")
    canon_map = _build_itr_canon_map(seqs)

    # 1. Load recomputed heterodimer model-level scores
    het_models = pd.read_csv(OUT_DIR / "heterodimers" / "interactome_data.csv")
    het_models["max_ipSAE_d0chn"] = het_models[["ipSAE_d0chn_AB", "ipSAE_d0chn_BA"]].max(axis=1)
    het_models["max_pDockQ2"] = het_models[["pDockQ2_AB", "pDockQ2_BA"]].max(axis=1)
    het_models["canon_pair"] = [
        _canon_pair(a, b, canon_map)
        for a, b in zip(het_models["Protein_A"], het_models["Protein_B"])
    ]
    het_models["raw_pair"] = [
        "__".join(sorted((a, b)))
        for a, b in zip(het_models["Protein_A"], het_models["Protein_B"])
    ]

    # Per-folder (pair) aggregation: max, mean5, rank1, model consistency
    het_models["pass_med"] = (het_models["ipTM"] >= 0.40) | (het_models["max_ipSAE"] >= 0.20)
    het_models["pass_high"] = (het_models["ipTM"] >= 0.55) | (het_models["max_ipSAE"] >= 0.40)

    agg_rows = []
    for folder, g in het_models.groupby("Folder", sort=True):
        g = g.sort_values("Model_num")
        r1 = g.iloc[0]
        best_idx = g["ipTM"].idxmax()
        best = g.loc[best_idx]
        pa, pb = r1["Protein_A"], r1["Protein_B"]
        agg_rows.append(
            {
                "Folder": folder,
                "Protein_A": pa,
                "Protein_B": pb,
                "raw_pair": r1["raw_pair"],
                "canon_pair": r1["canon_pair"],
                "n_models": len(g),
                "len_A": len(seqs.get(pa, "")),
                "len_B": len(seqs.get(pb, "")),
                "len_total": len(seqs.get(pa, "")) + len(seqs.get(pb, "")),
                "ipTM_max": float(g["ipTM"].max()),
                "ipTM_mean5": float(g["ipTM"].mean()),
                "ipTM_rank1": float(r1["ipTM"]),
                "pTM_max": float(g["pTM"].max()),
                "pTM_mean5": float(g["pTM"].mean()),
                "max_ipSAE_max": float(g["max_ipSAE"].max()),
                "max_ipSAE_mean5": float(g["max_ipSAE"].mean()),
                "max_ipSAE_rank1": float(r1["max_ipSAE"]),
                "max_ipSAE_d0chn_max": float(g["max_ipSAE_d0chn"].max()),
                "max_ipSAE_d0chn_mean5": float(g["max_ipSAE_d0chn"].mean()),
                "pDockQ_max": float(g["pDockQ"].max()),
                "pDockQ_mean5": float(g["pDockQ"].mean()),
                "pDockQ2_max": float(g["max_pDockQ2"].max()),
                "pDockQ2_mean5": float(g["max_pDockQ2"].mean()),
                "Best_LIS_max": float(g["Best_LIS"].max()),
                "Best_LIS_mean5": float(g["Best_LIS"].mean()),
                "Best_iLIS_max": float(g["Best_iLIS"].max()),
                "Best_iLIS_mean5": float(g["Best_iLIS"].mean()),
                "pLDDT_mean_A_best": float(best["pLDDT_mean_A"]),
                "pLDDT_mean_B_best": float(best["pLDDT_mean_B"]),
                "pae_mean_AB_best": float(best["pae_mean_AB"]),
                "n_models_med": int(g["pass_med"].sum()),
                "n_models_high": int(g["pass_high"].sum()),
                "tier_max": (
                    "High"
                    if (g["ipTM"].max() >= 0.55 or g["max_ipSAE"].max() >= 0.40)
                    else ("Medium" if (g["ipTM"].max() >= 0.40 or g["max_ipSAE"].max() >= 0.20) else "Below")
                ),
                "tier_mean5": (
                    "High"
                    if (g["ipTM"].mean() >= 0.55 or g["max_ipSAE"].mean() >= 0.40)
                    else ("Medium" if (g["ipTM"].mean() >= 0.40 or g["max_ipSAE"].mean() >= 0.20) else "Below")
                ),
            }
        )
    pairs = pd.DataFrame(agg_rows)

    # Check if any canonical pair appears >1 time among the 445 folders
    dup_canon_folders = pairs[pairs.duplicated("canon_pair", keep=False)][["Folder", "canon_pair"]]

    # 2. Load XL-MS 561 pairs & merge on canon_pair
    xlms = pd.read_csv(VAULT_DIR / "wiki" / "findings" / "pkv-xlms-561-ppis.csv")
    xlms["raw_pair"] = ["__".join(sorted((str(a), str(b)))) for a, b in zip(xlms["orf_a"], xlms["orf_b"])]
    xlms["canon_pair"] = [_canon_pair(str(a), str(b), canon_map) for a, b in zip(xlms["orf_a"], xlms["orf_b"])]
    xlms["cluster_pair"] = [
        f"{min(int(a), int(b))}-{max(int(a), int(b))}"
        for a, b in zip(xlms["cluster_a"], xlms["cluster_b"])
    ]
    xlms_dup_canon = int(xlms["canon_pair"].duplicated().sum())

    # Load monomer table (candidates_high + medium + disordered)
    mon = pd.concat(
        [
            pd.read_csv(DATA_DIR / "3_analysis" / "data" / f"candidates_{t}.csv").assign(mon_tier=t)
            for t in ("high", "medium", "disordered")
        ],
        ignore_index=True,
    )
    mon_map = mon.set_index("orf_id").to_dict(orient="index")

    # Load local annotation & Foldseek best hit
    ann = pd.read_csv(DATA_DIR / "info_pkv_sara" / "PkV_RF02_annotation.csv")
    ann_map = ann.set_index("ORF")["Annotation"].fillna("").to_dict()
    ms_map = ann.set_index("ORF")["Mass specotrometry"].notna().to_dict()

    fs = pd.read_csv(DATA_DIR / "3_analysis" / "data" / "foldseek_best_hit.csv")
    fs_id_col = fs.columns[0]
    fs_map = fs.set_index(fs_id_col)["description"].fillna("").to_dict()

    # Enrich pairs with XL-MS, monomer metrics, and annotations
    xlms_by_canon = xlms.drop_duplicates("canon_pair").set_index("canon_pair")
    pairs["in_xlms_raw"] = pairs["raw_pair"].isin(set(xlms["raw_pair"]))
    pairs["in_xlms_canon"] = pairs["canon_pair"].isin(xlms_by_canon.index)
    for col in ("cluster_pair", "residue_pairs", "csms", "scout_score_max"):
        pairs[col] = pairs["canon_pair"].map(xlms_by_canon[col])

    for side, col in (("A", "Protein_A"), ("B", "Protein_B")):
        pairs[f"mon_plddt_{side}"] = pairs[col].map(lambda o: mon_map.get(o, {}).get("mean_plddt", np.nan))
        pairs[f"mon_ptm_{side}"] = pairs[col].map(lambda o: mon_map.get(o, {}).get("ptm", np.nan))
        pairs[f"ann_{side}"] = pairs[col].map(lambda o: ann_map.get(o, ""))
        pairs[f"fs_{side}"] = pairs[col].map(lambda o: fs_map.get(canon_map.get(o, o), ""))

    pairs["min_mon_ptm"] = pairs[["mon_ptm_A", "mon_ptm_B"]].min(axis=1)
    pairs["min_mon_plddt"] = pairs[["mon_plddt_A", "mon_plddt_B"]].min(axis=1)
    pairs["both_mon_plddt_ge80"] = pairs["min_mon_plddt"] >= 80.0

    pairs.to_csv(OUT_DIR / "pkv_heterodimers_summary.csv", index=False)

    # 3. Recovery stats on XL-MS pairs
    xl = pairs[pairs["in_xlms_canon"]].copy()
    non_xl = pairs[~pairs["in_xlms_canon"]].copy()

    def _recovery_block(sub: pd.DataFrame) -> dict:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "high_max": int((sub["tier_max"] == "High").sum()),
            "high_max_pct": round(100.0 * (sub["tier_max"] == "High").mean(), 1),
            "med_or_high_max": int(sub["tier_max"].isin(["High", "Medium"]).sum()),
            "med_or_high_max_pct": round(100.0 * sub["tier_max"].isin(["High", "Medium"]).mean(), 1),
            "high_mean5": int((sub["tier_mean5"] == "High").sum()),
            "high_mean5_pct": round(100.0 * (sub["tier_mean5"] == "High").mean(), 1),
            "med_or_high_mean5": int(sub["tier_mean5"].isin(["High", "Medium"]).sum()),
            "med_or_high_mean5_pct": round(100.0 * sub["tier_mean5"].isin(["High", "Medium"]).mean(), 1),
            "consistent_5of5_high": int((sub["n_models_high"] == 5).sum()),
            "consistent_ge3of5_high": int((sub["n_models_high"] >= 3).sum()),
            "ipsae_ge_05_max": int((sub["max_ipSAE_max"] >= 0.50).sum()),
            "iptm_ge_05_max": int((sub["ipTM_max"] >= 0.50).sum()),
            "iptm_ge_07_max": int((sub["ipTM_max"] >= 0.70).sum()),
        }

    by_csm = {
        "all_ge1": _recovery_block(xl),
        "csm_1_2": _recovery_block(xl[xl["csms"] <= 2]),
        "csm_3_4": _recovery_block(xl[(xl["csms"] >= 3) & (xl["csms"] <= 4)]),
        "csm_5_9": _recovery_block(xl[(xl["csms"] >= 5) & (xl["csms"] <= 9)]),
        "csm_ge10": _recovery_block(xl[xl["csms"] >= 10]),
        "csm_ge20": _recovery_block(xl[xl["csms"] >= 20]),
    }
    by_cluster = {
        cp: _recovery_block(g) for cp, g in xl.groupby("cluster_pair", sort=True)
    }
    by_plddt80 = {
        "both_mon_plddt_ge80": _recovery_block(xl[xl["both_mon_plddt_ge80"]]),
        "at_least_one_mon_lt80": _recovery_block(xl[~xl["both_mon_plddt_ge80"]]),
    }

    # Spearman correlations: interface metrics vs XL-MS support & vs monomer fold
    metric_cols = [
        "ipTM_max", "ipTM_mean5", "max_ipSAE_max", "max_ipSAE_mean5",
        "max_ipSAE_d0chn_max", "pDockQ_max", "pDockQ2_max", "Best_LIS_max", "Best_iLIS_max",
    ]
    corr_xlms = {}
    for m in metric_cols:
        r_csm, p_csm = spearmanr(xl[m], xl["csms"])
        r_res, p_res = spearmanr(xl[m], xl["residue_pairs"])
        r_sc, p_sc = spearmanr(xl[m], xl["scout_score_max"])
        corr_xlms[m] = {
            "rho_csms": round(float(r_csm), 4), "p_csms": float(p_csm),
            "rho_res_pairs": round(float(r_res), 4), "p_res_pairs": float(p_res),
            "rho_scout": round(float(r_sc), 4), "p_scout": float(p_sc),
        }

    corr_monomer = {}
    valid_mon = pairs.dropna(subset=["min_mon_ptm", "min_mon_plddt"])
    for m in metric_cols:
        r_ptm, p_ptm = spearmanr(valid_mon[m], valid_mon["min_mon_ptm"])
        r_pl, p_pl = spearmanr(valid_mon[m], valid_mon["min_mon_plddt"])
        corr_monomer[m] = {
            "rho_min_mon_ptm": round(float(r_ptm), 4), "p_min_mon_ptm": float(p_ptm),
            "rho_min_mon_plddt": round(float(r_pl), 4), "p_min_mon_plddt": float(p_pl),
        }

    # 4. Homo-oligomers / k-mers audit
    km_raw = pd.read_csv(DATA_DIR / "3_analysis" / "data" / "k_mer_scores.csv")
    km_dedup = km_raw.drop_duplicates(subset=["ORF", "k", "model_rank"], keep="first").copy()
    km_summary = (
        km_dedup.groupby(["ORF", "k"], as_index=False)
        .agg(
            n_models=("ipTM", "size"),
            ipTM_max=("ipTM", "max"),
            ipTM_mean=("ipTM", "mean"),
            pTM_mean=("pTM", "mean"),
            pLDDT_mean=("mean_pLDDT", "mean"),
            n_ge_05=("ipTM", lambda s: int((s >= 0.50).sum())),
            n_ge_07=("ipTM", lambda s: int((s >= 0.70).sum())),
        )
    )
    # Best stoichiometry per ORF by ipTM_mean
    km_best = (
        km_summary.sort_values(["ORF", "ipTM_mean", "k"], ascending=[True, False, True])
        .drop_duplicates("ORF", keep="first")
        .copy()
    )
    km_best["in_virion_ms"] = km_best["ORF"].map(lambda o: bool(ms_map.get(o, False)))
    km_best["annotation"] = km_best["ORF"].map(lambda o: ann_map.get(o, ""))
    km_best["foldseek_hit"] = km_best["ORF"].map(lambda o: fs_map.get(o, ""))
    km_best.sort_values("ipTM_mean", ascending=False).to_csv(OUT_DIR / "pkv_kmers_best_stoich.csv", index=False)

    # 5. Targeted-screen gap table (missing XL-MS pairs)
    het_dir = DATA_DIR / "1_2_heterodimers" / "outputs"
    inc_canon = set()
    for d in het_dir.iterdir():
        if not d.is_dir():
            continue
        parts = d.name.split("_")
        if len(parts) == 2 and parts[0].startswith("ORF"):
            has_r = any(f.name.startswith("ranked_") and f.name.endswith(".pdb") for f in d.iterdir())
            if not has_r:
                inc_canon.add(_canon_pair(parts[0], parts[1], canon_map))

    comp_canon = set(pairs["canon_pair"])
    xlms_missing = xlms[~xlms["canon_pair"].isin(comp_canon)].copy()
    xlms_missing["status"] = xlms_missing["canon_pair"].map(
        lambda cp: "incomplete_dir" if cp in inc_canon else "never_run"
    )
    xlms_missing["len_total"] = [
        len(seqs.get(str(a), "")) + len(seqs.get(str(b), ""))
        for a, b in zip(xlms_missing["orf_a"], xlms_missing["orf_b"])
    ]
    xlms_missing["min_mon_plddt"] = [
        min(mon_map.get(str(a), {}).get("mean_plddt", np.nan), mon_map.get(str(b), {}).get("mean_plddt", np.nan))
        for a, b in zip(xlms_missing["orf_a"], xlms_missing["orf_b"])
    ]
    xlms_missing["ann_a"] = xlms_missing["orf_a"].map(lambda o: ann_map.get(str(o), ""))
    xlms_missing["ann_b"] = xlms_missing["orf_b"].map(lambda o: ann_map.get(str(o), ""))
    xlms_missing = xlms_missing.sort_values(["csms", "residue_pairs"], ascending=False)
    xlms_missing.to_csv(OUT_DIR / "targeted_screen_gaps.csv", index=False)

    # Top 25 High-confidence heterodimers
    top25 = (
        pairs.sort_values(["ipTM_mean5", "max_ipSAE_mean5"], ascending=False)
        .head(25)[
            [
                "Folder", "in_xlms_canon", "csms", "residue_pairs", "cluster_pair",
                "ipTM_max", "ipTM_mean5", "max_ipSAE_max", "max_ipSAE_mean5",
                "pDockQ_max", "n_models_high", "min_mon_plddt", "ann_A", "ann_B",
            ]
        ]
        .to_dict(orient="records")
    )

    summary = {
        "heterodimers_total_complete": len(pairs),
        "heterodimers_dup_canon_folders": dup_canon_folders.to_dict(orient="records"),
        "xlms_total": len(xlms),
        "xlms_dup_canon": xlms_dup_canon,
        "xlms_covered_raw": int(pairs["in_xlms_raw"].sum()),
        "xlms_covered_canon": int(pairs["in_xlms_canon"].sum()),
        "non_xlms_after_canon": non_xl[["Folder", "ipTM_max", "ipTM_mean5", "max_ipSAE_max", "tier_max", "ann_A", "ann_B"]].to_dict(orient="records"),
        "recovery_overall_xlms": _recovery_block(xl),
        "recovery_by_csm": by_csm,
        "recovery_by_cluster": by_cluster,
        "recovery_by_mon_plddt80": by_plddt80,
        "spearman_vs_xlms_support": corr_xlms,
        "spearman_vs_monomer_fold": corr_monomer,
        "kmers_raw_rows": len(km_raw),
        "kmers_dedup_rows": len(km_dedup),
        "kmers_unique_orfs": int(km_best["ORF"].nunique()),
        "kmers_iptm_mean_ge_05": int((km_best["ipTM_mean"] >= 0.50).sum()),
        "kmers_iptm_mean_ge_07": int((km_best["ipTM_mean"] >= 0.70).sum()),
        "kmers_best_k_dist_ge_05": km_best[km_best["ipTM_mean"] >= 0.50]["k"].value_counts().sort_index().to_dict(),
        "kmers_top15": km_best.sort_values("ipTM_mean", ascending=False).head(15)[
            ["ORF", "k", "ipTM_mean", "ipTM_max", "pTM_mean", "n_ge_05", "in_virion_ms", "annotation", "foldseek_hit"]
        ].to_dict(orient="records"),
        "missing_xlms_total": len(xlms_missing),
        "missing_xlms_status_counts": xlms_missing["status"].value_counts().to_dict(),
        "missing_xlms_csm_ge5": int((xlms_missing["csms"] >= 5).sum()),
        "missing_xlms_csm_ge10": int((xlms_missing["csms"] >= 10).sum()),
        "top25_heterodimers": top25,
    }
    (OUT_DIR / "pkv_analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("top25_heterodimers", "kmers_top15")}, indent=2))


if __name__ == "__main__":
    main()
