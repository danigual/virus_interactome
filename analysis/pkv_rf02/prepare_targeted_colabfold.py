"""Prepare ITR-canonicalized ColabFold CSV input for PkV-RF02 targeted GPU Batch 1
(35 missing XL-MS pairs with >= 5 CSMs and total length <= 2,000 aa).

Writes to /media/DATA/ppi_data/pkv_rf02/1_4_heterodimers_targeted/inputs/
without touching 1_2_heterodimers/outputs/.

Usage:
    ~/miniconda3/envs/virus_interactome/bin/python analysis/pkv_rf02/prepare_targeted_colabfold.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CFG = json.loads((REPO_ROOT / "config" / "paths.json").read_text())
DATA_DIR = Path(PATHS_CFG["data_dir"]) / "pkv_rf02"
OUT_DIR = Path(__file__).resolve().parent / "outputs"

TARGET_ROOT = DATA_DIR / "1_4_heterodimers_targeted"
INPUT_DIR = TARGET_ROOT / "inputs"
OUTPUT_DIR = TARGET_ROOT / "outputs"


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


def main() -> None:
    seqs = _parse_fasta(DATA_DIR / "0_proteomes" / "PkV_RF02_protein_clean.fasta")
    canon_map = _build_itr_canon_map(seqs)

    gaps = pd.read_csv(OUT_DIR / "targeted_screen_gaps.csv")
    batch1 = gaps[(gaps["csms"] >= 5) & (gaps["len_total"] <= 2000)].copy()

    # Canonicalize ITR duplicates and deduplicate
    rows = []
    manifest_rows = []
    seen = set()
    for _, r in batch1.iterrows():
        ca = canon_map.get(str(r["orf_a"]), str(r["orf_a"]))
        cb = canon_map.get(str(r["orf_b"]), str(r["orf_b"]))
        pa, pb = sorted((ca, cb), key=lambda x: int(x.replace("ORF", "")))
        pair_id = f"{pa}__{pb}"
        if pair_id in seen:
            continue
        seen.add(pair_id)
        seq_a, seq_b = seqs[pa], seqs[pb]
        rows.append({"id": pair_id, "sequence": f"{seq_a}:{seq_b}"})
        manifest_rows.append(
            {
                "id": pair_id,
                "orf_a_canon": pa,
                "orf_b_canon": pb,
                "orf_a_orig": str(r["orf_a"]),
                "orf_b_orig": str(r["orf_b"]),
                "csms": int(r["csms"]),
                "residue_pairs": int(r["residue_pairs"]),
                "cluster_pair": str(r["cluster_pair"]),
                "len_a": len(seq_a),
                "len_b": len(seq_b),
                "len_total": len(seq_a) + len(seq_b),
                "status_in_1_2": str(r["status"]),
            }
        )

    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_in = pd.DataFrame(rows)
    df_man = pd.DataFrame(manifest_rows).sort_values("len_total", ascending=True).reset_index(drop=True)
    df_in = df_in.set_index("id").loc[df_man["id"]].reset_index()

    csv_path = INPUT_DIR / "targeted_batch1_35pairs.csv"
    man_path = INPUT_DIR / "manifest_batch1.csv"
    df_in.to_csv(csv_path, index=False)
    df_man.to_csv(man_path, index=False)

    print(f"Prepared {len(df_in)} ITR-canonicalized pairs -> {csv_path}")
    print(f"Length range: {df_man['len_total'].min()}–{df_man['len_total'].max()} aa (median {int(df_man['len_total'].median())} aa)")
    print(f"CSM range: {df_man['csms'].min()}–{df_man['csms'].max()} (total CSMs: {df_man['csms'].sum()})")


if __name__ == "__main__":
    main()
