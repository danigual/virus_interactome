"""Score all 35 ColabFold AF2.3-Multimer pairs (175 models) from PkV-RF02 targeted GPU Batch 1
(/media/DATA/ppi_data/pkv_rf02/1_4_heterodimers_targeted/outputs/) without modifying files in /media/DATA,
and produce both standalone Batch 1 and combined (source_run-tagged) XL-MS summaries.

Usage:
    ~/miniconda3/envs/virus_interactome/bin/python analysis/pkv_rf02/score_targeted_batch1.py
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from virus_interactome.metrics import calculate_all_metrics
from virus_interactome.model import Engine, Model

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CFG = json.loads((REPO_ROOT / "config" / "paths.json").read_text())
DATA_DIR = Path(PATHS_CFG["data_dir"]) / "pkv_rf02"
VAULT_DIR = Path(PATHS_CFG["vault_dir"])
OUT_DIR = Path(__file__).resolve().parent / "outputs"

TARGET_OUT = DATA_DIR / "1_4_heterodimers_targeted" / "outputs"
MANIFEST_PATH = DATA_DIR / "1_4_heterodimers_targeted" / "inputs" / "manifest_batch1.csv"


def _score_one_pdb(pdb_str: str) -> dict:
    pdb_path = Path(pdb_str)
    m = Model(pdb_path, engine=Engine.COLABFOLD)
    mol = m.molecule

    cb_mask = np.logical_or(
        mol.name == "CB",
        np.logical_and(mol.resname == "GLY", mol.name == "CA"),
    )
    token_chain_ids = np.asarray(mol.chain[cb_mask], dtype=str)
    pae = np.asarray(m._metrics.pae, dtype=float)
    cb_plddts = np.asarray(m._metrics.cb_plddts, dtype=float)

    assert len(token_chain_ids) == len(cb_plddts) == pae.shape[0], (
        f"Length mismatch in {pdb_path.name}: chains={len(token_chain_ids)}, "
        f"plddt={len(cb_plddts)}, pae={pae.shape}"
    )

    metrics = calculate_all_metrics(
        mol,
        {
            "pae": pae,
            "cb_plddts": cb_plddts,
            "token_chain_ids": token_chain_ids,
        },
    )

    pair_id = m._id
    pa, pb = pair_id.split("__")
    row = {
        "Folder": pair_id,
        "Protein_A": pa,
        "Protein_B": pb,
        "Model_num": int(m._model_num),  # 1-based rank (1 = rank_001)
        "Model_id": pdb_path.stem,
        "source_run": "colabfold_targeted",
        "ipTM": round(float(m._metrics.iptm), 4),
        "pTM": round(float(m._metrics.ptm), 4),
        "ranking_confidence": round(float(0.8 * m._metrics.iptm + 0.2 * m._metrics.ptm), 4),
    }
    for k, v in metrics.items():
        if isinstance(v, (int, float, np.floating, np.integer)):
            row[k] = round(float(v), 4)
        else:
            row[k] = v
    return row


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


def main() -> None:
    t0 = time.perf_counter()
    batch_out = OUT_DIR / "targeted_batch1"
    batch_out.mkdir(parents=True, exist_ok=True)

    pdbs = sorted(str(p) for p in TARGET_OUT.glob("*_unrelaxed_rank_*.pdb"))
    print(f"Found {len(pdbs)} ColabFold PDBs in {TARGET_OUT}")

    rows = []
    errors = []
    with ProcessPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(_score_one_pdb, p): p for p in pdbs}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                rows.append(fut.result())
            except Exception as exc:
                errors.append((Path(p).name, repr(exc)))

    df_m = pd.DataFrame(rows).sort_values(["Folder", "Model_num"]).reset_index(drop=True)
    out_csv = batch_out / "interactome_data.csv"
    df_m.to_csv(out_csv, index=False)

    core_cols = ["ipTM", "pTM", "max_ipSAE", "pDockQ", "pDockQ2_AB", "pDockQ2_BA", "Best_LIS", "Best_iLIS"]
    nans = {c: int(df_m[c].isna().sum()) for c in core_cols}
    elapsed = time.perf_counter() - t0
    print(f"Scored {len(df_m)} models ({df_m['Folder'].nunique()} pairs, {len(errors)} errors) in {elapsed:.1f}s")
    print(f"Core-column NaNs: {nans}")
    if errors:
        print("ERRORS:", errors[:5])

    # Pair-level aggregation
    df_m["max_ipSAE_d0chn"] = df_m[["ipSAE_d0chn_AB", "ipSAE_d0chn_BA"]].max(axis=1)
    df_m["max_pDockQ2"] = df_m[["pDockQ2_AB", "pDockQ2_BA"]].max(axis=1)
    df_m["pass_med"] = (df_m["ipTM"] >= 0.40) | (df_m["max_ipSAE"] >= 0.20)
    df_m["pass_high"] = (df_m["ipTM"] >= 0.55) | (df_m["max_ipSAE"] >= 0.40)

    man = pd.read_csv(MANIFEST_PATH).set_index("id")
    ann = pd.read_csv(DATA_DIR / "info_pkv_sara" / "PkV_RF02_annotation.csv").set_index("ORF")["Annotation"].fillna("").to_dict()
    fs_df = pd.read_csv(DATA_DIR / "3_analysis" / "data" / "foldseek_best_hit.csv")
    fs_map = fs_df.set_index(fs_df.columns[0])["description"].fillna("").to_dict()

    agg_rows = []
    for folder, g in df_m.groupby("Folder", sort=True):
        g = g.sort_values("Model_num")
        r1 = g.iloc[0]
        best = g.loc[g["ipTM"].idxmax()]
        pa, pb = r1["Protein_A"], r1["Protein_B"]
        m_info = man.loc[folder]
        agg_rows.append(
            {
                "Folder": folder,
                "Protein_A": pa,
                "Protein_B": pb,
                "canon_pair": folder,
                "source_run": "colabfold_targeted",
                "in_xlms_canon": True,
                "n_models": len(g),
                "len_A": int(m_info["len_a"]),
                "len_B": int(m_info["len_b"]),
                "len_total": int(m_info["len_total"]),
                "cluster_pair": str(m_info["cluster_pair"]),
                "residue_pairs": int(m_info["residue_pairs"]),
                "csms": int(m_info["csms"]),
                "ipTM_max": float(g["ipTM"].max()),
                "ipTM_mean5": round(float(g["ipTM"].mean()), 4),
                "ipTM_rank1": float(r1["ipTM"]),
                "pTM_max": float(g["pTM"].max()),
                "pTM_mean5": round(float(g["pTM"].mean()), 4),
                "max_ipSAE_max": float(g["max_ipSAE"].max()),
                "max_ipSAE_mean5": round(float(g["max_ipSAE"].mean()), 4),
                "max_ipSAE_rank1": float(r1["max_ipSAE"]),
                "max_ipSAE_d0chn_max": float(g["max_ipSAE_d0chn"].max()),
                "max_ipSAE_d0chn_mean5": round(float(g["max_ipSAE_d0chn"].mean()), 4),
                "pDockQ_max": float(g["pDockQ"].max()),
                "pDockQ_mean5": round(float(g["pDockQ"].mean()), 4),
                "pDockQ2_max": float(g["max_pDockQ2"].max()),
                "pDockQ2_mean5": round(float(g["max_pDockQ2"].mean()), 4),
                "Best_LIS_max": float(g["Best_LIS"].max()),
                "Best_iLIS_max": float(g["Best_iLIS"].max()),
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
                "ann_A": ann.get(pa, ""),
                "ann_B": ann.get(pb, ""),
                "fs_A": fs_map.get(pa, ""),
                "fs_B": fs_map.get(pb, ""),
            }
        )

    b1 = pd.DataFrame(agg_rows).sort_values(["ipTM_mean5", "max_ipSAE_mean5"], ascending=False).reset_index(drop=True)
    b1.to_csv(batch_out / "targeted_batch1_pairs_summary.csv", index=False)

    # Combine with native_af23 (explicit source_run tag, verifying 0 canon_pair overlap)
    native = pd.read_csv(OUT_DIR / "pkv_heterodimers_summary.csv")
    native["source_run"] = "native_af23"
    overlap = set(native["canon_pair"]) & set(b1["canon_pair"])
    assert len(overlap) == 0, f"Unexpected overlap with native_af23: {overlap}"

    combined = pd.concat([native, b1], ignore_index=True)
    combined.to_csv(OUT_DIR / "pkv_heterodimers_combined_summary.csv", index=False)

    comb_xl = combined[combined["in_xlms_canon"]].copy()
    xlms_all = pd.read_csv(VAULT_DIR / "wiki" / "findings" / "pkv-xlms-561-ppis.csv")
    n_ge5_total = int((xlms_all["csms"] >= 5).sum())
    n_ge10_total = int((xlms_all["csms"] >= 10).sum())
    n_ge5_cov = int((comb_xl["csms"] >= 5).sum())
    n_ge10_cov = int((comb_xl["csms"] >= 10).sum())

    summary = {
        "batch1_pairs": len(b1),
        "batch1_models": len(df_m),
        "batch1_errors": len(errors),
        "batch1_core_nans": nans,
        "batch1_elapsed_sec": round(elapsed, 2),
        "batch1_recovery": _recovery_block(b1),
        "batch1_hits_med_or_high": b1[b1["tier_max"].isin(["High", "Medium"])][
            [
                "Folder", "csms", "residue_pairs", "cluster_pair", "len_total",
                "ipTM_max", "ipTM_mean5", "max_ipSAE_max", "max_ipSAE_mean5",
                "pDockQ_max", "n_models_high", "tier_max", "tier_mean5", "ann_A", "ann_B",
            ]
        ].to_dict(orient="records"),
        "combined_xlms_covered": len(comb_xl),
        "combined_xlms_pct": round(100.0 * len(comb_xl) / len(xlms_all), 1),
        "combined_ge5_csm_covered": f"{n_ge5_cov}/{n_ge5_total} ({100.0 * n_ge5_cov / n_ge5_total:.1f}%)",
        "combined_ge10_csm_covered": f"{n_ge10_cov}/{n_ge10_total} ({100.0 * n_ge10_cov / n_ge10_total:.1f}%)",
        "combined_recovery": _recovery_block(comb_xl),
        "combined_by_source_run": {
            sr: _recovery_block(g) for sr, g in comb_xl.groupby("source_run")
        },
    }
    (OUT_DIR / "targeted_batch1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TARGETED BATCH 1 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
