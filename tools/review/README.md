# Cross-Model Review Runner (`tools/review/review.py`)

Runs the configured read-only cross-model reviewer (set in `config/paths.json`, currently `claude -p`) on original
files and writes the review report to `<vault_dir>/tfm/reviews/YYYY-MM-DD-<slug>-<checkpoint>.md`.

## Prerequisites
- `config/paths.json` configured (see `config/paths.example.json`):
  - `vault_dir`: path to `tfm-vault`
  - `reviewer`: active reviewer key (e.g. `"claude"`)
  - `reviewers`: map of reviewer name → binary path
- Verified read-only flags documented in `tools/review/READONLY.md`.

## Usage (one command per checkpoint)

### 1. `intent` (review a spec / task file before coding)
```bash
conda run -n virus_interactome python tools/review/review.py \
  --checkpoint intent \
  --slug <task-slug> \
  --task specs/<YYYY-MM-DD>-<slug>.md
```

### 2. `code` (review code + tests + git diff before committing / closing)
```bash
conda run -n virus_interactome python tools/review/review.py \
  --checkpoint code \
  --slug <task-slug> \
  --task specs/<YYYY-MM-DD>-<slug>.md \
  --range <base-commit>..HEAD \
  --paths <changed-file-1> <changed-file-2>
```

### 3. `result` (review a `measured` vault finding/method)
```bash
conda run -n virus_interactome python tools/review/review.py \
  --checkpoint result \
  --slug <finding-slug> \
  --paths wiki/findings/<page>.md
```

### 4. `text` (review thesis-related text against `raw/`)
```bash
conda run -n virus_interactome python tools/review/review.py \
  --checkpoint text \
  --slug <section-slug> \
  --paths <path/to/text.md>
```

## Optional flags
- `--reviewer <name>`: override the active reviewer in `config/paths.json`.
- `--note "<text>"`: add a clearly labelled `AUTHOR'S NOTE (verify, do not trust):`.
- `--timeout <seconds>`: CLI timeout (default `900`).
