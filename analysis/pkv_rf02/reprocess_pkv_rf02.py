"""Recompute clean interface metrics for all 445 complete PkV-RF02 AF2.3-Multimer heterodimers
and audit the proteome, duplicate ORFs, and incomplete heterodimer folders.

Usage:
    ~/miniconda3/envs/virus_interactome/bin/python analysis/pkv_rf02/reprocess_pkv_rf02.py
"""
from __future__ import annotations

import json
import pickle
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from moleculekit.molecule import Molecule

from virus_interactome.metrics import calculate_all_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CFG = json.loads((REPO_ROOT / "config" / "paths.json").read_text())
DATA_DIR = Path(PATHS_CFG["data_dir"]) / "pkv_rf02"
VAULT_DIR = Path(PATHS_CFG["vault_dir"])
OUT_DIR = Path(__file__).resolve().parent / "outputs"


class _JaxStubUnpickler(pickle.Unpickler):
    """Unpickle AF2.3 *_light.pkl files containing JAX DeviceArray objects without needing jax."""

    def find_class(self, module: str, name: str):
        if module.startswith("jax") and name == "reconstruct_device_array":
            return lambda arr, *args, **kwargs: np.asarray(arr)
        return super().find_class(module, name)


def _load_light_pkl(pkl_path: Path) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pkl_path.open("rb") as fh:
            return _JaxStubUnpickler(fh).load()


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


def _score_one_folder(folder_str: str) -> list[dict]:
    """Score all 5 ranked models in one native AF2.3-Multimer heterodimer folder."""
    folder = Path(folder_str)
    name = folder.name
    parts = name.split("_")
    prot_a, prot_b = parts[0], parts[1]

    rd = json.loads((folder / "ranking_debug.json").read_text())
    order: list[str] = rd["order"]

    rows: list[dict] = []
    for rank_idx, model_id in enumerate(order):
        pdb_path = folder / f"ranked_{rank_idx}.pdb"
        pkl_path = folder / f"result_{model_id}_light.pkl"
        if not pdb_path.exists() or not pkl_path.exists():
            continue

        res = _load_light_pkl(pkl_path)
        mol = Molecule(str(pdb_path))
        cb_mask = np.logical_or(
            mol.name == "CB",
            np.logical_and(mol.resname == "GLY", mol.name == "CA"),
        )
        token_chain_ids = np.asarray(mol.chain[cb_mask], dtype=str)
        plddt = np.asarray(res["plddt"], dtype=float)
        pae = np.asarray(res["predicted_aligned_error"], dtype=float)

        metrics = calculate_all_metrics(
            mol,
            {
                "pae": pae,
                "cb_plddts": plddt,
                "token_chain_ids": token_chain_ids,
            },
        )
        # Round numeric metrics to 4 decimals for parity with InteractomeProcessor
        row = {
            "Folder": name,
            "Protein_A": prot_a,
            "Protein_B": prot_b,
            "Model_num": rank_idx + 1,  # 1-based rank (1 = ranked_0.pdb)
            "Model_id": model_id,
            "ipTM": round(float(res["iptm"]), 4),
            "pTM": round(float(res["ptm"]), 4),
            "ranking_confidence": round(float(res["ranking_confidence"]), 4),
        }
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                row[k] = round(float(v), 4)
            else:
                row[k] = v
        rows.append(row)
    return rows


def audit_proteome_and_folders() -> dict:
    prot_all = _parse_fasta(DATA_DIR / "0_proteomes" / "PkV_RF02_protein_clean.fasta")
    prot_uniq = _parse_fasta(DATA_DIR / "0_proteomes" / "PkV_RF02_protein_clean_non_duplicates.fasta")

    seq_to_orfs: dict[str, list[str]] = defaultdict(list)
    for orf, seq in prot_all.items():
        seq_to_orfs[seq].append(orf)
    dup_groups = [sorted(v) for v in seq_to_orfs.values() if len(v) > 1]

    xlms = pd.read_csv(VAULT_DIR / "wiki" / "findings" / "pkv-xlms-561-ppis.csv")
    xlms_pairs = {
        tuple(sorted((str(r["orf_a"]), str(r["orf_b"]))))
        for _, r in xlms.iterrows()
    }

    het_dir = DATA_DIR / "1_2_heterodimers" / "outputs"
    complete_dirs, incomplete_dirs, non_orf_dirs = [], [], []
    for d in sorted(het_dir.iterdir()):
        if not d.is_dir():
            continue
        parts = d.name.split("_")
        if len(parts) != 2 or not (parts[0].startswith("ORF") and parts[1].startswith("ORF")):
            non_orf_dirs.append(d.name)
            continue
        has_ranked = any(f.name.startswith("ranked_") and f.name.endswith(".pdb") for f in d.iterdir())
        if has_ranked:
            complete_dirs.append(d.name)
        else:
            incomplete_dirs.append(d.name)

    def _canon(n: str) -> tuple[str, str]:
        a, b = n.split("_")
        return tuple(sorted((a, b)))

    comp_set = {_canon(n) for n in complete_dirs}
    inc_set = {_canon(n) for n in incomplete_dirs}
    inc_orf_counts = Counter()
    for n in incomplete_dirs:
        a, b = n.split("_")
        inc_orf_counts[a] += 1
        inc_orf_counts[b] += 1

    # Check if any ORF in incomplete_dirs is missing from non_duplicates FASTA
    inc_orfs = set(inc_orf_counts.keys())
    inc_not_in_uniq = sorted(inc_orfs - set(prot_uniq.keys()))
    comp_orfs = {x for n in complete_dirs for x in n.split("_")}
    comp_not_in_uniq = sorted(comp_orfs - set(prot_uniq.keys()))

    return {
        "proteome_total_orfs": len(prot_all),
        "proteome_unique_orfs": len(prot_uniq),
        "exact_duplicate_groups_count": len(dup_groups),
        "exact_duplicate_extra_orfs": sum(len(g) - 1 for g in dup_groups),
        "duplicate_groups_sample": dup_groups[:10],
        "heterodimer_complete_dirs": len(complete_dirs),
        "heterodimer_incomplete_dirs": len(incomplete_dirs),
        "heterodimer_non_orf_dirs": non_orf_dirs,
        "xlms_total_pairs": len(xlms_pairs),
        "xlms_in_complete": len(comp_set & xlms_pairs),
        "xlms_in_incomplete": len(inc_set & xlms_pairs),
        "xlms_never_run": len(xlms_pairs - comp_set - inc_set),
        "complete_non_xlms_count": len(comp_set - xlms_pairs),
        "complete_non_xlms_pairs": sorted(f"{a}_{b}" for a, b in (comp_set - xlms_pairs)),
        "incomplete_non_xlms_count": len(inc_set - xlms_pairs),
        "incomplete_top_orfs": inc_orf_counts.most_common(15),
        "incomplete_orfs_not_in_non_duplicates_fasta": inc_not_in_uniq,
        "complete_orfs_not_in_non_duplicates_fasta": comp_not_in_uniq,
    }


def main() -> None:
    t0 = time.perf_counter()
    het_out = OUT_DIR / "heterodimers"
    het_out.mkdir(parents=True, exist_ok=True)

    audit = audit_proteome_and_folders()
    (OUT_DIR / "proteome_and_folder_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Proteome: {audit['proteome_total_orfs']} total -> {audit['proteome_unique_orfs']} unique "
          f"({audit['exact_duplicate_groups_count']} dup groups, {audit['exact_duplicate_extra_orfs']} extra ORFs)")
    print(f"Heterodimers: {audit['heterodimer_complete_dirs']} complete, "
          f"{audit['heterodimer_incomplete_dirs']} incomplete, non-ORF={audit['heterodimer_non_orf_dirs']}")
    print(f"XL-MS coverage: {audit['xlms_in_complete']}/561 complete, "
          f"{audit['xlms_in_incomplete']}/561 incomplete, {audit['xlms_never_run']}/561 never run")

    het_dir = DATA_DIR / "1_2_heterodimers" / "outputs"
    complete_folders = [
        str(d)
        for d in sorted(het_dir.iterdir())
        if d.is_dir()
        and len(d.name.split("_")) == 2
        and d.name.split("_")[0].startswith("ORF")
        and any(f.name.startswith("ranked_") and f.name.endswith(".pdb") for f in d.iterdir())
    ]

    all_rows: list[dict] = []
    errors: list[tuple[str, str]] = []
    with ProcessPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(_score_one_folder, f): f for f in complete_folders}
        done = 0
        for fut in as_completed(futs):
            f = futs[fut]
            try:
                all_rows.extend(fut.result())
            except Exception as exc:
                errors.append((Path(f).name, repr(exc)))
            done += 1
            if done % 100 == 0 or done == len(complete_folders):
                print(f"  Scored {done}/{len(complete_folders)} folders ({len(all_rows)} models, {len(errors)} errors) [{time.perf_counter() - t0:.1f}s]")

    df = pd.DataFrame(all_rows).sort_values(["Folder", "Model_num"]).reset_index(drop=True)
    out_csv = het_out / "interactome_data.csv"
    df.to_csv(out_csv, index=False)

    core_cols = ["ipTM", "pTM", "max_ipSAE", "pDockQ", "pDockQ2_AB", "pDockQ2_BA", "Best_LIS", "Best_iLIS"]
    nans = {c: int(df[c].isna().sum()) for c in core_cols if c in df.columns}
    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s -> {out_csv} ({len(df)} rows, {df['Folder'].nunique()} pairs)")
    print(f"Core-column NaNs: {nans}")
    if errors:
        print(f"ERRORS ({len(errors)}):", errors[:10])


if __name__ == "__main__":
    main()
