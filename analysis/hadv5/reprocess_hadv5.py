"""Recompute clean HAdV-5 heterodimer scores across AF2.3, AF3, and Boltz-2.

Reads machine paths from ``config/paths.json`` (never hard-coded) and writes
clean ``interactome_data.csv``, ``clusters_data.csv``, and ``run_metadata.json``
under git-ignored ``analysis/hadv5/outputs/<engine>/`` without touching
``/media/DATA``.

Usage:
    python analysis/hadv5/reprocess_hadv5.py
    python analysis/hadv5/reprocess_hadv5.py --engines af23 af3 boltz2 --max-workers 16
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from virus_interactome.interactome_processor import InteractomeProcessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_CONFIG = REPO_ROOT / "config" / "paths.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "analysis" / "hadv5" / "outputs"


def load_data_dir(config_path: Path = PATHS_CONFIG) -> Path:
    """Load ``data_dir`` from ``config/paths.json``."""
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if "data_dir" not in cfg:
        raise KeyError(f"'data_dir' missing from {config_path}")
    return Path(cfg["data_dir"])


def get_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return short HEAD commit SHA (with '-dirty' suffix if uncommitted changes)."""
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def collect_af23_models(adeno_dir: Path) -> List[Path]:
    """Collect all 5 ColabFold AF2.3-multimer PDB models per HAdV-5 pair."""
    out_dir = adeno_dir / "5_AF2_multimer" / "output"
    return sorted(out_dir.glob("*/*_unrelaxed_rank_*.pdb"))


def collect_af3_models(adeno_dir: Path) -> List[Path]:
    """Collect all 5 AlphaFold3 CIF models per HAdV-5 heterodimer (`adv5_*`)."""
    out_dir = adeno_dir / "2_AF" / "output"
    return sorted(out_dir.glob("adv5_*/*_model_*.cif"))


def collect_boltz2_top5_models(adeno_dir: Path) -> List[Path]:
    """Select the top-5 Boltz-2 models by ``confidence_score`` per pair."""
    out_dir = adeno_dir / "4_Boltz2" / "output_heteromers_25_sample"
    top_models: List[Path] = []
    for ppi_dir in sorted(out_dir.iterdir()):
        if not ppi_dir.is_dir():
            continue
        conf_files = sorted(ppi_dir.glob("confidence_*.json"))
        if not conf_files:
            continue
        scored = []
        for cf in conf_files:
            with open(cf, "r", encoding="utf-8") as fh:
                score = json.load(fh).get("confidence_score", float("-inf"))
            scored.append((score, cf))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        for _, cf in scored[:5]:
            cif = cf.parent / cf.name.removeprefix("confidence_").replace(".json", ".cif")
            if not cif.exists():
                raise FileNotFoundError(f"Expected Boltz-2 CIF missing for {cf}: {cif}")
            top_models.append(cif)
    return top_models


ENGINE_SPECS: Dict[str, Dict[str, object]] = {
    "af23": {
        "engine": "colabfold",
        "prefix": "",
        "collector": collect_af23_models,
        "selection_rule": "all 5 unrelaxed ranks per pair (630 pairs x 5 = 3150)",
    },
    "af3": {
        "engine": "af3",
        "prefix": "adv5_",
        "collector": collect_af3_models,
        "selection_rule": "all 5 models per adv5_* heterodimer (630 pairs x 5 = 3150)",
    },
    "boltz2": {
        "engine": "boltz",
        "prefix": "",
        "collector": collect_boltz2_top5_models,
        "selection_rule": "top-5 by confidence_score from output_heteromers_25_sample (571 pairs x 5 = 2855)",
    },
}


def run_engine(
    key: str,
    adeno_dir: Path,
    output_root: Path,
    max_workers: int,
    save_plots: bool,
) -> Dict[str, object]:
    """Run ``InteractomeProcessor`` for one engine and write run metadata."""
    spec = ENGINE_SPECS[key]
    out_dir = output_root / key
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    models = spec["collector"](adeno_dir)  # type: ignore[operator]
    logger.info("=== HAdV-5 [%s] — %d models -> %s ===", key.upper(), len(models), out_dir)

    processor = InteractomeProcessor(models, engine=str(spec["engine"]))
    processor.process_models(
        output_path=out_dir,
        prefix=str(spec["prefix"]),
        save_plots=save_plots,
        max_workers=max_workers,
    )
    elapsed_s = round(time.monotonic() - t0, 2)

    meta = {
        "engine_key": key,
        "engine": str(spec["engine"]),
        "prefix": str(spec["prefix"]),
        "selection_rule": str(spec["selection_rule"]),
        "n_models_input": len(models),
        "save_plots": save_plots,
        "max_workers": max_workers,
        "virus_interactome_commit": get_git_commit(),
        "started_at_utc": started_at,
        "elapsed_seconds": elapsed_s,
    }
    meta_path = out_dir / "run_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    logger.info("Finished %s in %.1fs (%s)", key.upper(), elapsed_s, out_dir)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute clean HAdV-5 heterodimer scores.")
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=list(ENGINE_SPECS),
        default=list(ENGINE_SPECS),
        help="Engines to process (default: af23 af3 boltz2).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Worker processes for InteractomeProcessor (default: 16).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Output root directory (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Also save per-model pLDDT/PAE/cluster PNG plots (off by default).",
    )
    args = parser.parse_args()

    adeno_dir = load_data_dir() / "adeno"
    for key in args.engines:
        run_engine(
            key=key,
            adeno_dir=adeno_dir,
            output_root=args.output_root,
            max_workers=args.max_workers,
            save_plots=args.save_plots,
        )


if __name__ == "__main__":
    main()
