# Shared diagnostic errors across 29 language models

Analysis code for "Shared diagnostic errors across 29 language models: more accurate models converge on the frontier's
wrong answers" (Deobhakta; manuscript in preparation for JAMIA). Exploratory analyses of 300 MedCaseReasoning case
reports (2,070 case-steps) from a pre-registered companion study (OSF u7a2s); no script makes model calls.

This repository is release r9 of the review bundle without its records. It holds the analysis code (`code/`), the
one-command runner (`run_all.sh`), tested versions (`requirements.txt`), the release README (`README.txt`, which maps
every script to the tables and figures it produces), `PROVENANCE.md` and `MANIFEST.json`, the SHA-256 of every file
in the full bundle (review_bundle_r9.zip, SHA-256 96c5ee31f4eb961f1cc78aed50b2a9d27b345fdbb263a07b6469ff873be0ca5e).

Release r9 adds the script for Figure 1 (a worked example case) and matches the wording inside Figures 2 to 4 to the
manuscript. No analysis, estimate or data file differs from r7 (tag `jamia-r7`).

The per-item model records (`data/`) and the shipped outputs (`outputs/`) are not in this repository; they will be
deposited separately with a DOI. With the records placed in `data/`, `bash run_all.sh` regenerates every reported
table and figure.
