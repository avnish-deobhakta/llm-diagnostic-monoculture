#!/usr/bin/env bash
# Reproduce every exploratory analysis of the monoculture manuscript from the frozen records in this bundle.
# No model calls. Run from anywhere; paths resolve relative to this file.
#
#   bash run_all.sh                 # full replay, 2,000 case-bootstrap resamples (about 4 to 5 hours on one CPU)
#   bash run_all.sh 20 rerun_quick  # smoke test with 20 resamples (minutes)
#   STEPS="x9m x9n figures" bash run_all.sh 2000 rerun   # selected steps; x9m needs x9l, x9n needs x9m in the same output root
# Table and figure numbers in the comments below follow the manuscript (draft 12).
#
# Arguments: [B, default 2000] [output root, default ./rerun]. Outputs go to <output root>/<step>/ and never overwrite outputs/.
# Requirements: Python 3.10 or later with the packages in requirements.txt (pip install -r requirements.txt).
set -euo pipefail
B="${1:-2000}"
OUT="${2:-rerun}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C="$ROOT/code"
D="$ROOT/data"
PY="${PYTHON:-python3}"
STEPS="${STEPS:-x9l x9b x9e x9f x9g x9h x9i x9k x9m x9n figures fig_example x10b prompts}"
# The registered scorer lives in code/s3; the scripts also import shared helpers from sibling folders.
export PYTHONPATH="$C/s3:$C/x9:$C/x9b:$C/x9f:$C/x9h:$C/x9m${PYTHONPATH:+:$PYTHONPATH}"
CASES="$D/cases_s2.jsonl"
NATIVE="$D/frontier_native_q2.jsonl"
# Second run of the frontier models through OpenRouter: Fable, Astra and Gemini 4 Argon (records g2j, corrected 12 December 2026).
# The November file (frontier_openrouter_g2g.jsonl) has Gemini 3.1 Pro preview under the label "argon"; to replay that
# sensitivity analysis: FRONTIER_SECOND_RUN=data/frontier_openrouter_g2g.jsonl bash run_all.sh 2000 rerun_gemini31pro
OR="${FRONTIER_SECOND_RUN:-$D/frontier_openrouter_g2j.jsonl}"
case "$OR" in /*) ;; *) OR="$(pwd)/$OR";; esac
GEN="$D/comparison_after_refill_g2i.jsonl"
GEN0="$D/comparison_initial_g2.jsonl"
SLATE="$C/g2f/slate.json"
FIVE="--cases $CASES --native $NATIVE --openrouter $OR --gen $GEN --slate $SLATE"
FOUR="--cases $CASES --frontier $OR --gen $GEN --slate $SLATE"
BB=$(( B < 1000 ? B : 1000 ))   # the snapshot ran x9b with 1,000 resamples
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
run() { local s="$1"; shift; case " $STEPS " in *" $s "*) ;; *) return 0;; esac
        echo "== $s  ($(date -u +%H:%M:%S) UTC)"; mkdir -p "$OUT/$s"; "$PY" "$@" --out-dir "$OUT/$s"; }
run x9l "$C/x9l/benchmarks.py" $FIVE --gen-initial "$GEN0" --B "$B"       # panel list and benchmarks B0 to B3, snapshot tables
run x9b "$C/x9b/generations2.py" $FOUR --B "$BB"                         # Supplementary Table S3
run x9e "$C/x9e/gradient.py" $FOUR --B "$B" --splits 200                 # Figure 2 data, Supplementary Table S4, split-half
run x9f "$C/x9f/revision.py" $FIVE --B "$B"                              # Tables 1, 2, Supplementary Tables S2 and S5
run x9g "$C/x9g/triples.py" $FIVE --B "$B"                               # archived: binary-majority triples (superseded by x9l/x9m)
run x9h "$C/x9h/complement.py" $FIVE --B "$B"                            # error floor, complement regression
run x9i "$C/x9i/chance.py" $FIVE --B "$B"                                # chance-corrected rescue
run x9k "$C/x9k/depth.py" $FIVE --B "$B"                                 # Supplementary Table S9, below the top answer
run x9m "$C/x9m/review3.py" $FIVE --x9l-dir "$OUT/x9l" --B "$B"          # Tables 3, 4, S6, S7; calibrated benchmarks; plurality policy
run x9n "$C/x9n/review4.py" --cases "$CASES" --openrouter "$OR" --gen "$GEN" --slate "$SLATE" --x9m-dir "$OUT/x9m" --B "$B"   # B3t re-solved, Supplementary Table S8
run figures "$C/x12/figures/figures.py" --x9m-dir "$OUT/x9m" --x9e-dir "$OUT/x9e"   # Figures 2, 3 and 4
FIGX=""; case "$OR" in *frontier_openrouter_g2j.jsonl) ;; *) FIGX="--allow-other-frontier";; esac   # the expected answers in Figure 1 are those of the corrected second run
run fig_example "$C/x12/figures/fig_example.py" --cases "$CASES" --frontier "$OR" --gen "$GEN" $FIGX   # Figure 1, the worked example case
run x10b "$C/x10b/agreement.py" --cases "$CASES" --frontier "$OR" --B "$B"   # Supplementary Table S10, agreement between frontier pairs
run prompts "$C/x10d/make_prompts.py" --cases "$CASES" --native "$NATIVE" --openrouter "$OR" --gen "$GEN" --slate "$SLATE"   # Supplementary Methods S8: prompt text, model identifiers and settings
echo "done: $OUT"
