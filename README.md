# Shared diagnostic errors across 29 language models

Analysis code for "Shared diagnostic errors across 29 language models: more accurate models converge on the frontier's
wrong answers" (Deobhakta; manuscript in preparation for JAMIA). Exploratory analyses of the 300 MedCaseReasoning case
reports and 2,070 case-steps of the pre-registered Study 2; no script makes model calls.

This repository is release r7 of the review bundle without its records. It holds the analysis code (`code/`), the
one-command runner (`run_all.sh`), tested versions (`requirements.txt`), the release README (`README.txt`, which maps
every script to the tables and figures it produces), `PROVENANCE.md` and `MANIFEST.json`, the SHA-256 of every file
in the full bundle (review_bundle_r7.zip, SHA-256 92eef0aa62565b92c065cf2d16405c000edb8efad33534efd83cb8973c5d3da3).

The per-item model records (`data/`) and the shipped outputs (`outputs/`) are not in this repository. They include
the embargoed native records of Study 2 and will be deposited with a DOI when that embargo allows. With the records
placed in `data/`, `bash run_all.sh` regenerates every reported table and figure.
