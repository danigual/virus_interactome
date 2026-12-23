<!-- Edit in place when intent or contract changes; explain why in the commit message. No parallel "v2" files. -->
# <Task title>

- Date: YYYY-MM-DD
- Scope: <module / folder / vault pages>

## Intent

**What.** <What this task builds or changes, in 2–4 lines.>

**Why.** <Why it matters for the TFM.>

**Never (anti-goals; breaking one is a BLOCKER).**
1. <Invariant or hard constraint.>
2. <No hard-coded paths or parameters; no data in git; never read `/media/DATA/ppi_data/aav/`.>

Author: drafted by the agent, approved by Daniel on YYYY-MM-DD
<!-- Or: Author: Daniel -->

## Contract (optional)

<!-- Fill only where a precise agreement is needed: function signatures, inputs/outputs, metric definition, threshold and source. -->

- Inputs:
- Outputs:
- Edge cases / error handling:

## Tests

<!-- Links to the tests verifying the contract (added in Step 3–4). -->
- `tests/unit/test_<module>.py::test_<name>`
