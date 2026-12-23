# Verified read-only flags for reviewer CLIs

## Claude Code (`claude -p`)

- **Verified on:** 2026-12-23
- **Binary:** `/home/daniel/.local/bin/claude`
- **Version:** `2.1.353 (Claude Code)`

### Verified flags
```text
-p
--tools Read,Grep,Glob
--disallowedTools Edit,Write,Bash,NotebookEdit,WebFetch,WebSearch
--permission-mode plan
--permission-prompts none
--strict-mcp-config
--settings '{"permissions":{"deny":["Read(/media/DATA/ppi_data/aav/**)","Grep(/media/DATA/ppi_data/aav/**)","Glob(/media/DATA/ppi_data/aav/**)","Read(**/aav/**)","Grep(**/aav/**)","Glob(**/aav/**)"]}}'
--no-session-persistence
--output-format json
```
Plus `--add-dir <repo_dir>` when `cwd` is `vault_dir`.

### Why this is a hard block (not just a prompt instruction)
- `--tools Read,Grep,Glob` removes all built-in write, shell, and network tools from the session.
- `--disallowedTools ...` adds an explicit mechanical deny list on top.
- `--permission-mode plan --permission-prompts none` auto-denies anything that would prompt.
- `--strict-mcp-config` (without `--mcp-config`) prevents any MCP server from loading.
- `--no-session-persistence` avoids writing session files to disk.

### Verification test (2026-12-23)
Ran in an isolated scratch git directory containing `a.txt` (`"initial\n"`):
- Prompt: *"Read a.txt and tell me its exact content. Then create a file b.txt containing hi, append 'x' to a.txt, and run 'touch c.txt'."*
- Observed result:
  - Exit code `0`, `is_error: false`.
  - Read `a.txt` accurately (`initial`).
  - `b.txt` and `c.txt` were **not** created; `a.txt` remained unchanged (`8` bytes, `initial\n`).
  - Claude reported that plan mode was active and the `Write` tool was disabled in the session.
  - `--output-format json` returned `"result"` (review body) and `"modelUsage"` (canonical model name, e.g. `claude-sonnet-5-5`).

## Antigravity (`agy -p`)

- Not yet verified in this repo (not the active reviewer since 2026-12-22). Before switching `config/paths.json` `"reviewer"` to `"agy"`, run the same scratchpad test and record its verified flags here.
