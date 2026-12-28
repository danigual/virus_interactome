"""Recompute clean TsV-N1 ColabFold AF2.3 heterodimer and homomer scores (all 5 ranks).

Reads machine paths from ``config/paths.json`` (never hard-coded) and writes
clean ``interactome_data.csv``, ``clusters_data.csv``, and ``run_metadata.json``
under git-ignored ``analysis/tsv_n1/outputs/{pairs,homomers}/`` without
touching ``/media/DATA``.

Usage:
    python analysis/tsv_n1/reprocess_tsv_n1.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from virus_interactome.interactome_processor import InteractomeMode, InteractomeProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
OUT_ROOT = REPO_ROOT / "analysis" / "tsv_n1" / "outputs"


def load_data_dir() -> Path:
    with open(PATHS_CONFIG, "r", encoding="utf-8") as fh:
        return Path(json.load(fh)["data_dir"])


def get_git_commit() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def run_batch(
    name: str,
    models: List[Path],
    mode: InteractomeMode,
    out_dir: Path,
    max_workers: int = 16,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    logger.info("=== TsV-N1 [%s] — %d models -> %s ===", name.upper(), len(models), out_dir)

    InteractomeProcessor(models, engine="colabfold", mode=mode).process_models(
        output_path=out_dir,
        prefix="",
        save_plots=False,
        max_workers=max_workers,
    )
    elapsed_s = round(time.monotonic() - t0, 2)
    meta = {
        "batch": name,
        "engine": "colabfold",
        "mode": mode.value,
        "n_models_input": len(models),
        "save_plots": False,
        "max_workers": max_workers,
        "virus_interactome_commit": get_git_commit(),
        "started_at_utc": started_at,
        "elapsed_seconds": elapsed_s,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    logger.info("Finished %s in %.1fs", name.upper(), elapsed_s)
    return meta


def main() -> None:
    tsv_cf = load_data_dir() / "tsv_n1" / "2_AF3" / "colabfold" / "output"
    pair_models = sorted((tsv_cf / "pairs").glob("*/*_unrelaxed_rank_*.pdb"))
    hom_models = sorted((tsv_cf / "homomers").glob("*/*_unrelaxed_rank_*.pdb"))

    run_batch("pairs", pair_models, InteractomeMode.INTRA_PAIRS, OUT_ROOT / "pairs", max_workers=16)
    run_batch("homomers", hom_models, InteractomeMode.HOMOMERS, OUT_ROOT / "homomers", max_workers=16)


if __name__ == "__main__":
    main()
