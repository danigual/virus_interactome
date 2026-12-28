"""Recompute and evaluate HAdV-5 homomer predictions (AF3 & Boltz-2).

Scores AF3 (``2_AF/output/*__*mer``) and Boltz-2 top-5 of 10
(``scripts/boltz_results_homomers_10_sample/predictions/``; the earlier
``4_Boltz2/output_homomers_10_sample/`` run contained 175/175 single-chain
monomers) using ``InteractomeProcessor(..., mode='homomers')`` and evaluates
discrimination & stoichiometry recovery against
``wiki/findings/hadv5-homomers-curated.csv``.

Outputs are written under git-ignored ``analysis/hadv5/outputs/homomers/``.

Usage:
    python analysis/hadv5/reprocess_and_eval_homomers.py
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from virus_interactome.interactome_processor import InteractomeMode, InteractomeProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
HOM_OUT = REPO_ROOT / "analysis" / "hadv5" / "outputs" / "homomers"


def load_paths() -> dict:
    with open(PATHS_CONFIG, "r", encoding="utf-8") as fh:
        return json.load(fh)


def collect_af3_homomers(adeno_dir: Path) -> List[Path]:
    out_dir = adeno_dir / "2_AF" / "output"
    models: List[Path] = []
    for d in sorted(out_dir.iterdir()):
        if d.is_dir() and not d.name.startswith("adv5_") and re.search(r"__\d+mer$", d.name):
            models.extend(sorted(d.glob("*_model_*.cif")))
    return models


def collect_boltz2_homomers_top5(adeno_dir: Path) -> List[Path]:
    pred_dir = adeno_dir / "scripts" / "boltz_results_homomers_10_sample" / "predictions"
    top_models: List[Path] = []
    for d in sorted(pred_dir.iterdir()):
        if not d.is_dir():
            continue
        confs = sorted(d.glob("confidence_*.json"))
        if not confs:
            continue
        scored = []
        for cf in confs:
            with open(cf, "r", encoding="utf-8") as fh:
                s = json.load(fh).get("confidence_score", float("-inf"))
            scored.append((s, cf))
        scored.sort(key=lambda x: (-x[0], x[1].name))
        for _, cf in scored[:5]:
            cif = cf.parent / cf.name.removeprefix("confidence_").replace(".json", ".cif")
            if cif.exists():
                top_models.append(cif)
    return top_models


def normalize_copies(val: str) -> int:
    m = re.search(r"(\d+)", str(val))
    return int(m.group(1)) if m else -1


def summarize_engine(df: pd.DataFrame, engine_key: str) -> pd.DataFrame:
    df = df.copy()
    df["protein"] = df["ORF"].str.strip().str.lower().str.replace("-", "_")
    df["copies"] = df["Num_copies"].map(normalize_copies)
    df["afm_score"] = 0.8 * df["ipTM"] + 0.2 * df["pTM"]

    # Best of 5 models per (protein, copies)
    by_stoich = df.groupby(["protein", "copies"], as_index=False)[["ipTM", "pTM", "afm_score", "mean_plddt"]].max()
    # Best stoichiometry per protein by ipTM
    idx = by_stoich.groupby("protein")["ipTM"].idxmax()
    best = by_stoich.loc[idx].set_index("protein")
    best = best.rename(
        columns={
            "copies": f"{engine_key}_best_k",
            "ipTM": f"{engine_key}_best_ipTM",
            "pTM": f"{engine_key}_best_pTM",
            "afm_score": f"{engine_key}_best_afm",
            "mean_plddt": f"{engine_key}_best_plddt",
        }
    )
    # Also record dimer (k=2) ipTM specifically
    dimer = by_stoich[by_stoich["copies"] == 2].set_index("protein")["ipTM"].rename(f"{engine_key}_2mer_ipTM")
    return best.join(dimer, how="left")


def main() -> None:
    cfg = load_paths()
    adeno_dir = Path(cfg["data_dir"]) / "adeno"
    vault_dir = Path(cfg["vault_dir"])
    HOM_OUT.mkdir(parents=True, exist_ok=True)

    # 1. Process AF3 homomers
    t0 = time.monotonic()
    af3_models = collect_af3_homomers(adeno_dir)
    logger.info("AF3 homomers: %d models", len(af3_models))
    af3_out = HOM_OUT / "af3"
    af3_out.mkdir(parents=True, exist_ok=True)
    InteractomeProcessor(af3_models, engine="af3", mode=InteractomeMode.HOMOMERS).process_models(
        output_path=af3_out, prefix="", save_plots=False, max_workers=16
    )
    logger.info("AF3 homomers done in %.1fs", time.monotonic() - t0)

    # 2. Process Boltz-2 homomers (top-5 of 10)
    t1 = time.monotonic()
    b2_models = collect_boltz2_homomers_top5(adeno_dir)
    logger.info("Boltz-2 homomers: %d models", len(b2_models))
    b2_out = HOM_OUT / "boltz2"
    b2_out.mkdir(parents=True, exist_ok=True)
    InteractomeProcessor(b2_models, engine="boltz", mode=InteractomeMode.HOMOMERS).process_models(
        output_path=b2_out, prefix="boltz2_", save_plots=False, max_workers=16
    )
    logger.info("Boltz-2 homomers done in %.1fs", time.monotonic() - t1)

    # 3. Evaluate against curated homomer reference set
    af3_df = pd.read_csv(af3_out / "interactome_data.csv")
    b2_df = pd.read_csv(b2_out / "interactome_data.csv")
    ref = pd.read_csv(vault_dir / "wiki" / "findings" / "hadv5-homomers-curated.csv")
    ref["protein"] = ref["protein"].str.strip().str.lower().str.replace("-", "_")

    af3_sum = summarize_engine(af3_df, "af3")
    b2_sum = summarize_engine(b2_df, "b2")
    comp = af3_sum.join(b2_sum, how="outer")
    comp = comp.join(ref.set_index("protein")[["oligomer_state", "evidence_tier", "has_caveat"]], how="left")
    comp["in_curated"] = comp["oligomer_state"].notna()
    comp["clean_homomer"] = comp["in_curated"] & (comp["has_caveat"] == "no")
    comp.index.name = "protein"
    comp.sort_values("af3_best_ipTM", ascending=False).to_csv(HOM_OUT / "homomers_summary_36.csv")

    print("\n=== HOMOMER DISCRIMINATION (36 proteins: 14 clean / 19 all curated) ===")
    for label, col in [("clean_14", "clean_homomer"), ("all_19", "in_curated")]:
        y = comp[col].astype(int)
        for m in ["af3_best_ipTM", "af3_2mer_ipTM", "af3_best_afm", "b2_best_ipTM", "b2_2mer_ipTM"]:
            valid = comp[[m, col]].dropna()
            roc = roc_auc_score(valid[col].astype(int), valid[m])
            pr = average_precision_score(valid[col].astype(int), valid[m])
            print(f"  {label:8s} | {m:15s} (n={len(valid):2d}, pos={int(valid[col].sum()):2d}): ROC={roc:.4f} | PR={pr:.4f}")

    print("\n=== ALL 36 PROTEINS RANKED BY AF3 best_ipTM ===")
    show = ["af3_best_k", "af3_best_ipTM", "af3_2mer_ipTM", "b2_best_k", "b2_best_ipTM", "oligomer_state", "has_caveat"]
    print(comp.sort_values("af3_best_ipTM", ascending=False)[show].to_string())


if __name__ == "__main__":
    main()
