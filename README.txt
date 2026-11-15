Review bundle for "Shared diagnostic errors across 29 language models" (release r7, built 10 November 2026)

Exploratory analyses of the Study 2 cases (MedCaseReasoning, 300 cases, 2,070 case-steps). No script makes model calls.

QUICK START (from the folder this README is in)
  pip install -r requirements.txt
  bash run_all.sh 20 rerun_quick        # smoke test, 20 bootstrap resamples, minutes
  bash run_all.sh                       # full replay, 2,000 resamples, about 4 to 5 hours on one CPU
  python3 code/x9r/figures/figures.py --x9m-dir outputs/x9m --x9e-dir outputs/x9l_snapshot/x9e --out-dir check_figures
                                        # redraws the submitted Figures 1, 2 and 3 from the shipped outputs
run_all.sh sets PYTHONPATH (the registered scorer is code/s3/analyze2.py; shared helpers are in code/x9, x9b, x9f,
x9h, x9m), passes every input and output argument, and writes to <output root>/<step>/ without touching outputs/.
Select steps with STEPS="x9m x9n figures"; x9m reads <output root>/x9l and x9n reads <output root>/x9m.
requirements.txt lists the versions the release was tested with.

WHAT PRODUCES WHAT (table and figure numbers refer to the JAMIA manuscript, draft 10)
  x9l  code/x9l/benchmarks.py     triple list, B0 to B3, snapshot tables            outputs/x9l_snapshot/x9l
  x9b  code/x9b/generations2.py   residual correlation (Supplementary Table S3)     outputs/x9l_snapshot/x9b
  x9e  code/x9e/gradient.py       gradient (Figure 1 data, Supplementary Table S4)  outputs/x9l_snapshot/x9e
  x9f  code/x9f/revision.py       Tables 1, 2, S2                                   outputs/x9l_snapshot/x9f
  x9g  code/x9g/triples.py        ARCHIVED binary-majority triples, superseded by x9l and x9m; kept so the
                                  snapshot outputs in outputs/x9l_snapshot/x9g can be regenerated
  x9h  code/x9h/complement.py     error floor, complement regression                outputs/x9l_snapshot/x9h
  x9i  code/x9i/chance.py         chance-corrected rescue                           outputs/x9l_snapshot/x9i
  x9k  code/x9k/depth.py          Table S9, below the top answer                    outputs/x9l_snapshot/x9k
  x9m  code/x9m/review3.py        Tables 3, 4, S6, S7; calibrated benchmarks; randomised plurality policy;
                                  its B3t columns are the FIXED-OFFSET sensitivity  outputs/x9m
  x9n  code/x9n/review4.py        B3t with offsets re-solved in every resample (primary), Table S8   outputs/x9n
  figures code/x9r/figures/figures.py  Figures 1, 2 and 3 (submitted images)        outputs/x9r
          code/x9q and code/x9p figures.py: earlier versions, kept for the r6 and r5 records
Source columns for the figures are listed at the top of figures.py.

DATA AND PROVENANCE
  data/ holds the cases and the frozen per-item records (one JSON object per API call attempt). See PROVENANCE.md
  for each file's relation to the original analysis snapshot. All files match the snapshot byte for byte EXCEPT
  data/frontier_native_q2.jsonl, a filtered derivative with the records of a model outside this paper removed.
  data/frontier_openrouter_g2g.jsonl holds 7,377 attempt records: 7,110 successful responses and 267 failed attempts
  that were retried; no failure is unresolved.

MANIFEST.json lists the SHA-256 of every file in this bundle.
