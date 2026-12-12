Review bundle for "Shared diagnostic errors across 29 language models" (release r11, built December 2026)

Exploratory analyses of the 300 MedCaseReasoning cases (2,070 case-steps) of the pre-registered companion study
(OSF u7a2s, internally "Study 2"). No script makes model calls.

NEW SINCE r10 (release r11, December 2026): the prompt every model received and each model's identifier, settings,
and call dates (Supplementary Methods S8) are in prompts/, written by code/x10d/make_prompts.py from the cases and
records; run_all.sh has a matching prompts step. The LICENSE names all nine authors. No analysis, estimate, figure,
or data file differs from r10: every r10 file is byte-identical in r11 except README.txt, run_all.sh, LICENSE, and
MANIFEST.json.

Release r10 (December 2026): code/x10b/agreement.py computes Supplementary Table S10 (how often two
frontier models agree, how often the agreed answer is correct, and which model errs when they disagree; all
case-steps and the final step alone), with its outputs in outputs/x10b, and run_all.sh has a matching x10b step.
A LICENSE (MIT, code) is added. No other analysis, estimate, figure, or data file differs from r9: every r9 file is
byte-identical in r10 except README.txt, run_all.sh, and MANIFEST.json.

Earlier releases: r9 (November 25, 2026) added Figure 1 of the manuscript (a worked example case, drawn by
code/x9z/figures/fig_example.py) and matched the wording inside Figures 2 to 4 to the manuscript text
(code/x9z/figures/figures.py); r8 was superseded the same day because its figure step wrote a compiled Python cache
file into the bundle. In the manuscript the "native" records are called the first run and the "OpenRouter rerun"
the second run, a "triple" is a panel, and a "lineage" is a model family; file and column names are unchanged.

QUICK START (from the folder this README is in)
  pip install -r requirements.txt
  bash run_all.sh 20 rerun_quick        # smoke test, 20 bootstrap resamples, minutes
  bash run_all.sh                       # full replay, 2,000 resamples, about 4 to 5 hours on one CPU
  python3 code/x9z/figures/figures.py --x9m-dir outputs/x9m --x9e-dir outputs/x9l_snapshot/x9e --out-dir check_figures
                                        # redraws the submitted Figures 2, 3 and 4 from the shipped outputs
  PYTHONPATH=code/s3 python3 code/x9z/figures/fig_example.py --cases data/cases_s2.jsonl \
      --frontier data/frontier_openrouter_g2g.jsonl --gen data/comparison_after_refill_g2i.jsonl --out-dir check_figures
                                        # redraws the submitted Figure 1 from the records
run_all.sh sets PYTHONPATH (the registered scorer is code/s3/analyze2.py; shared helpers are in code/x9, x9b, x9f,
x9h, x9m), passes every input and output argument, and writes to <output root>/<step>/ without touching outputs/.
Select steps with STEPS="x9m x9n figures"; x9m reads <output root>/x9l and x9n reads <output root>/x9m.
The x10b step (Supplementary Table S10) reads only the cases and the second-run frontier records; about 2 minutes.
requirements.txt lists the versions the release was tested with.

WHAT PRODUCES WHAT (table and figure numbers refer to the manuscript, draft 11)
  x9l  code/x9l/benchmarks.py     triple list, B0 to B3, snapshot tables            outputs/x9l_snapshot/x9l
  x9b  code/x9b/generations2.py   residual correlation (Supplementary Table S3)     outputs/x9l_snapshot/x9b
  x9e  code/x9e/gradient.py       gradient (Figure 2 data, Supplementary Table S4)  outputs/x9l_snapshot/x9e
  x9f  code/x9f/revision.py       Tables 1, 2, S2                                   outputs/x9l_snapshot/x9f
  x9g  code/x9g/triples.py        ARCHIVED binary-majority triples, superseded by x9l and x9m; kept so the
                                  snapshot outputs in outputs/x9l_snapshot/x9g can be regenerated
  x9h  code/x9h/complement.py     error floor, complement regression                outputs/x9l_snapshot/x9h
  x9i  code/x9i/chance.py         chance-corrected rescue                           outputs/x9l_snapshot/x9i
  x9k  code/x9k/depth.py          Table S9, below the top answer                    outputs/x9l_snapshot/x9k
  x9m  code/x9m/review3.py        Tables 3, 4, S6, S7; calibrated benchmarks; randomized plurality policy;
                                  its B3t columns are the FIXED-OFFSET sensitivity  outputs/x9m
  x9n  code/x9n/review4.py        B3t with offsets re-solved in every resample (primary), Table S8   outputs/x9n
  figures     code/x9z/figures/figures.py      Figures 2, 3 and 4 (submitted images)     outputs/x9z
  fig_example code/x9z/figures/fig_example.py  Figure 1, worked example (submitted image) outputs/x9z
  x10b        code/x10b/agreement.py           Supplementary Table S10, agreement between frontier pairs   outputs/x10b
  prompts     code/x10d/make_prompts.py        Supplementary Methods S8: prompt, model identifiers, settings prompts
          code/x9r, x9q and x9p figures.py: earlier versions, kept for the r7, r6 and r5 records
Source columns for the figures are listed at the top of figures.py.

DATA AND PROVENANCE
  data/ holds the cases and the frozen per-item records (one JSON object per API call attempt). See PROVENANCE.md
  for each file's relation to the original analysis snapshot. All files match the snapshot byte for byte EXCEPT
  data/frontier_native_q2.jsonl, a filtered derivative with the records of a model outside this paper removed.
  data/frontier_openrouter_g2g.jsonl holds 7,377 attempt records: 7,110 successful responses and 267 failed attempts
  that were retried; no failure is unresolved.

LICENSE: MIT, for the code. The case reports come from MedCaseReasoning and keep their original terms.

MANIFEST.json lists the SHA-256 of every file in this bundle.
