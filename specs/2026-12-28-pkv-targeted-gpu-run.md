# Intent — PkV-RF02 Targeted GPU Run (`1_4_heterodimers_targeted`)

- **Date:** 2026-12-28
- **Target:** Close the highest-support missing XL-MS heterodimers in PkV-RF02 (`>= 5 CSMs`), aligned with `wiki/decisions/2026-12-21-pkv-targeted-screen-not-all-vs-all.md`.
- **Hardware:** Shared lab RTX 4090 (24 GB VRAM; currently 0 % utilized, 22 MiB used) + `/media/DATA` (2.6 TB free).

## Problem
In `/media/DATA/ppi_data/pkv_rf02/1_2_heterodimers/outputs/`, 81 XL-MS pair folders are empty/incomplete (heavily concentrated in `ORF290` [34], `ORF202` [18], `ORF382` [12]) and 39 XL-MS pairs were never run (`120` missing total). Among those 120 missing pairs, **38 have strong XL-MS support (`>= 5 CSMs`, 21 with `>= 10 CSMs`)**, including:
- **31 pairs `<= 1,200 aa`** (e.g., `ORF145__ORF290` 128 CSMs / 242 aa; `ORF382__ORF522` 70 CSMs / 805 aa; `ORF290__ORF522` 44 CSMs / 224 aa; `ORF204__ORF290` [`ETF1`] 38 CSMs / 1,144 aa).
- **4 pairs `1,201–2,000 aa`:** `ORF277__ORF290` (5 CSMs, 1,334 aa), `ORF175__ORF382` (35 CSMs, 1,469 aa), `ORF290__ORF435` (25 CSMs, 1,590 aa), `ORF225__ORF238` (RNAP RPB6 + RPB2, 18 CSMs, 1,718 aa).
- **3 pairs `> 2,000 aa`:** `ORF238__ORF382` (5 CSMs, 2,160 aa), `ORF225__ORF371` (6 CSMs, 2,177 aa), `ORF245__ORF371` (RNAP RPB1 + ORF371, 45 CSMs, 3,431 aa).

## Empirical Hardware Evidence
- Local ColabFold 1.5.5 (`/media/DATA/localcolabfold/.pixi/envs/default/bin/colabfold_batch`) on this exact RTX 4090 previously succeeded on PkV-RF02 homo-oligomers up to **6,074 aa** (`ORF467` 2-mer), **4,244 aa** (`ORF211` 2-mer), and **4,152 aa** (`ORF501` 6-mer) using JAX unified memory (enabled by default; `--disable-unified-memory` is OFF).
- `--sort-queries-by length` executes shortest pairs first, so any OOM/slowdown on larger pairs cannot block completion of the 31 short pairs (`<= 1,200 aa`).

## Proposed Execution Plan
1. Generate ColabFold CSV (`id,sequence` with `seqA:seqB`) from `0_proteomes/PkV_RF02_protein_clean.fasta` for either:
   - **Option A (35 pairs, `<= 2,000 aa`):** 31 short + 4 medium pairs (`1,334–1,718 aa`), skipping the 3 pairs `> 2,000 aa` to keep total runtime short (~2–4 h) and avoid slow unified-memory host-RAM paging on 3,431 aa.
   - **Option B (38 pairs, all `>= 5 CSMs`):** include the 3 pairs `2,160–3,431 aa` at the very end via `--sort-queries-by length` (with `ORF245__ORF371` last).
   - **Option C (31 pairs, `<= 1,200 aa` only):** strictly fast pairs in VRAM without unified-memory paging.
2. Run `colabfold_batch --model-type alphafold2_multimer_v3 --num-models 5 --sort-queries-by length` (NO `--amber`, per `wiki/infrastructure/colabfold.md`) writing to a brand-new directory `/media/DATA/ppi_data/pkv_rf02/1_4_heterodimers_targeted/` (never touching `1_2_heterodimers/outputs/`).
3. Score outputs with `InteractomeProcessor.process_models(..., engine="colabfold", save_plots=False)` and tag `source_run = "colabfold_targeted"` vs `"native_af23"` in downstream analysis so the MSA/engine difference (MMseqs2 ColabFold vs native AF2.3) is explicitly tracked and never silently pooled.

## Specific Audit Questions for Reviewer (`claude-opus-5-5`)
1. Between **Option A (35 pairs `<= 2,000 aa`)**, **Option B (38 pairs)**, and **Option C (31 pairs `<= 1,200 aa`)**, which is the safest and best engineering choice on a shared 24 GB RTX 4090? Can the 4 pairs in `1,201–2,000 aa` realistically cause trouble (OOM, unified-memory thrashing, or batch crash)?
2. Are there any methodological or data-hygiene pitfalls in combining `1_2_heterodimers` (native AF2.3) with `1_4_heterodimers_targeted` (ColabFold AF2.3), or in sending PkV-RF02 sequences to ColabFold's MMseqs2 server (given `1_colabfold_monomers` and `1_1_colabfold_k_mers` already ran via ColabFold)?
3. Any CLI/operational guardrails we should add (e.g., running 31 short pairs in batch 1 and 4 medium pairs in batch 2 so a crash in batch 2 never affects batch 1; checking host RAM; `--overwrite-existing-results` off so resume works)?
