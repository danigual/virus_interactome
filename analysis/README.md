# Re-analysis Notebooks (`analysis/`)

Analysis notebooks for the three TFM viruses live here under git, separated by virus:

- `hadv5/` — Human adenovirus 5 (HAdV-5)
- `pkv_rf02/` — *Prymnesium kappa* virus RF02 (PkV-RF02)
- `tsv_n1/` — *Tetraselmis striata* virus N1 (TsV-N1)

## Rules
1. **Logic lives in the package:** Notebooks call tested functions from `virus_interactome/` and render figures/tables;
   keep notebook-only logic minimal.
2. **No hard-coded paths:** Read machine paths (`data_dir`, `vault_dir`, etc.) from `config/paths.json`
   (see `config/paths.example.json`).
3. **Commit without outputs:** Strip all cell outputs before committing ("Clear All Outputs"; an automated tool such
   as `nbstripout` may be added later with Daniel's OK).
4. **No data in git:** Raw structures, archives (`.zip`), and prediction outputs stay under `/media/DATA/ppi_data/`
   (read-only) and are ignored by `.gitignore`.
5. **Migration:** Existing notebooks in `/media/DATA/ppi_data/*/3_analysis/` are **copied** into the corresponding
   subfolder here when their re-analysis task starts (never moved or edited in `/media/DATA`).
