"""Reproducible audit of the HAdV-5 36-ORF proteome FASTA & E4orf3/E4orfB fold similarity.

1. Compares all 36 ORFs in ``adeno/0_proteomes/HAdV-5/HAdV5_AC_000008_1.fa`` against
   the archived NCBI GenBank ``AC_000008.1`` CDS snapshot in the vault
   (``raw/refs/2026-12-28-hadv5-ac000008-cds.md``).
2. Runs all-vs-all sequence similarity (longest common substring + local alignment
   + ``ProteomeManager.align_sequences`` on the E4 family).
3. Runs headless UCSF ChimeraX ``matchmaker`` on AF3 ``e4_orf3__e4_orfb`` ``model_0``
   to quantify structural fold similarity and C-alpha contacts.

Writes a reproducible JSON report to ``analysis/hadv5/outputs/proteome_paralog_audit.json``.

Usage:
    python analysis/hadv5/audit_proteome_and_paralogs.py
"""

from __future__ import annotations

import json
import re
import subprocess
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner
from moleculekit.molecule import Molecule

from virus_interactome.proteome_manager import ProteomeManager

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
OUT_JSON = REPO_ROOT / "analysis" / "hadv5" / "outputs" / "proteome_paralog_audit.json"


def parse_fasta(text: str) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith(">"):
            cur = line[1:].strip().split()[0]
            seqs[cur] = []
        elif cur and line.strip() and not line.startswith("```"):
            seqs[cur].append(line.strip())
    return {k: "".join(v) for k, v in seqs.items()}


def main() -> None:
    cfg = json.loads(PATHS_CONFIG.read_text(encoding="utf-8"))
    adeno_dir = Path(cfg["data_dir"]) / "adeno"
    vault_dir = Path(cfg["vault_dir"])

    local_fasta = adeno_dir / "0_proteomes" / "HAdV-5" / "HAdV5_AC_000008_1.fa"
    local_seqs = parse_fasta(local_fasta.read_text(encoding="utf-8"))

    gb_md = (vault_dir / "raw" / "refs" / "2026-12-28-hadv5-ac000008-cds.md").read_text(encoding="utf-8")
    fasta_block = gb_md.split("```fasta\n", 1)[1].split("\n```", 1)[0]
    gb_seqs = parse_fasta(fasta_block)
    gb_seq_set = set(gb_seqs.values())
    exact_matches = sum(1 for s in local_seqs.values() if s in gb_seq_set)

    # All-vs-all sequence similarity
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5

    names = sorted(local_seqs)
    sim_hits = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            s1, s2 = local_seqs[a], local_seqs[b]
            lcs = SequenceMatcher(None, s1, s2, autojunk=False).find_longest_match(0, len(s1), 0, len(s2)).size
            min_len = min(len(s1), len(s2))
            aln = aligner.align(s1, s2)[0]
            matches = sum(
                1
                for (sa, ea), (sb, eb) in zip(*aln.aligned)
                for ca, cb in zip(s1[sa:ea], s2[sb:eb])
                if ca == cb
            )
            if lcs >= 10 or (matches / min_len) >= 0.25:
                sim_hits.append(
                    {
                        "pair": f"{a}__{b}",
                        "len_a": len(s1),
                        "len_b": len(s2),
                        "lcs_aa": lcs,
                        "matches_over_min": round(matches / min_len, 4),
                    }
                )

    # E4 global identity via ProteomeManager.align_sequences
    e4_ids = {}
    for a, b in [("e4_orfb", "e4_orf3"), ("e4_orfb", "e4_orf1"), ("e4_34k", "e4_orf6_7")]:
        res = ProteomeManager.align_sequences(local_seqs[a], local_seqs[b])
        e4_ids[f"{a}__{b}"] = {
            "identity_pct": round(float(res["identity"]), 2),
            "coverage_pct": round(float(res["coverage"]), 2),
        }

    # Headless ChimeraX matchmaker + CA contacts on AF3 e4_orf3__e4_orfb model_0
    cif = adeno_dir / "2_AF" / "output" / "adv5_e4_orf3__e4_orfb" / "fold_adv5_e4_orf3_e4_orfb_model_0.cif"
    mol = Molecule(str(cif))
    ca_a = mol.copy(); ca_a.filter("chain A and name CA")
    ca_b = mol.copy(); ca_b.filter("chain B and name CA")
    dist = np.linalg.norm(ca_a.coords[:, :, 0][:, None, :] - ca_b.coords[:, :, 0][None, :, :], axis=-1)

    cmd = [
        "/usr/bin/chimerax", "--nogui", "--exit", "--cmd",
        f"open {cif}; open {cif}; matchmaker #2/B to #1/A",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m_rmsd = re.search(
        r"RMSD between (\d+) pruned atom pairs is ([0-9.]+) angstroms; \(across all (\d+) pairs: ([0-9.]+)\)",
        proc.stdout + proc.stderr,
    )
    if not m_rmsd:
        raise RuntimeError("Could not parse ChimeraX matchmaker RMSD output")

    report = {
        "local_orf_count": len(local_seqs),
        "genbank_cds_count": len(gb_seqs),
        "exact_sequence_matches": exact_matches,
        "all_vs_all_similarity_hits_ge10aa_or_25pct": sim_hits,
        "e4_global_identities": e4_ids,
        "e4_orf3__e4_orfb_af3_model_0": {
            "cif_path": str(cif),
            "chain_A_len": int(ca_a.numAtoms),
            "chain_A_mean_plddt": round(float(ca_a.beta.mean()), 2),
            "chain_B_len": int(ca_b.numAtoms),
            "chain_B_mean_plddt": round(float(ca_b.beta.mean()), 2),
            "ca_contacts_le_8A": int((dist <= 8.0).sum()),
            "chimerax_cmd": " ".join(cmd),
            "pruned_pairs": int(m_rmsd.group(1)),
            "pruned_rmsd_A": float(m_rmsd.group(2)),
            "all_pairs": int(m_rmsd.group(3)),
            "all_rmsd_A": float(m_rmsd.group(4)),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
