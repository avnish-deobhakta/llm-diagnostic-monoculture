Review bundle for "Shared diagnostic errors across 29 language models" (release r12, built December 2026)

Exploratory analyses of the 300 MedCaseReasoning cases (2,070 case-steps) of the pre-registered companion study
(OSF u7a2s, internally "Study 2"). No script makes model calls.

NEW SINCE r11 (release r12, December 2026): A CORRECTION. In releases up to r11 the frontier models' second run
(data/frontier_openrouter_g2g.jsonl, 5 November 2026) held Gemini 3.1 Pro preview (google/gemini-3.1-pro-preview)
under the label "argon", not Gemini 4 Argon (google/gemini-4-argon), the model registered with the companion study
and used in the first run. The identifier had been set by naming convention and checked only for availability. The
error was found on 12 December 2026 from prompts/models_and_settings.csv. Argon was rerun that day with the correct
identifier and the unchanged runner, prompt and settings (code/x11a/slate.json; the provider reported
google/gemini-4-argon on all 2,370 answers), and every analysis was repeated with 2,000 resamples.
  - data/frontier_openrouter_g2j.jsonl is now the second run: the Fable and Astra records of 5 November, unchanged,
    and the Gemini 4 Argon records of 12 December. run_all.sh reads it by default.
  - outputs/ holds the corrected results, one folder per step, as run_all.sh writes them. prompts/ is regenerated.
  - sensitivity_gemini31pro/ holds the r11 outputs and prompts files unchanged (byte-identical), computed with the
    November file. They are a labeled sensitivity analysis and are not used in the manuscript. To replay them:
    FRONTIER_SECOND_RUN=data/frontier_openrouter_g2g.jsonl bash run_all.sh 2000 rerun_gemini31pro
  - code/x12/figures holds the figure scripts for the corrected results (three label positions moved; the outline in
    Figure 1 is computed from the data). All other code is byte-identical to r11.
  - Headline change: frontier excess agreement 0.149 (0.104 to 0.194), was 0.155; slope on accuracy 0.78 (0.61 to
    0.98), was 0.86; frontier panel 2.1 points below the difficulty-adjusted benchmark B3c, was 1.3.

Earlier releases: r11 added the prompt text and model settings (Supplementary Methods S8; code/x10d) and nine
authors; r10 added Supplementary Table S10 (code/x10b) and the LICENSE; r9 added Figure 1. In the manuscript the
"native" records are called the first run and the "OpenRouter rerun" the second run, a "triple" is a panel, and a
"lineage" is a model family; file and column names are unchanged.

QUICK START (from the folder this README is in)
  pip install -r requirements.txt
  bash run_all.sh 20 rerun_quick        # smoke test, 20 bootstrap resamples, minutes
  bash run_all.sh                       # full replay, 2,000 resamples, about 4 to 5 hours on one CPU
  python3 code/x12/figures/figures.py --x9m-dir outputs/x9m --x9e-dir outputs/x9e --out-dir check_figures
                                        # redraws the submitted Figures 2, 3 and 4 from the shipped outputs
  PYTHONPATH=code/s3 python3 code/x12/figures/fig_example.py --cases data/cases_s2.jsonl \
      --frontier data/frontier_openrouter_g2j.jsonl --gen data/comparison_after_refill_g2i.jsonl --out-dir check_figures
                                        # redraws the submitted Figure 1 from the records
run_all.sh sets PYTHONPATH (the registered scorer is code/s3/analyze2.py; shared helpers are in code/x9, x9b, x9f,
x9h, x9m), passes every input and output argument, and writes to <output root>/<step>/ without touching outputs/.
Select steps with STEPS="x9m x9n figures"; x9m reads <output root>/x9l and x9n reads <output root>/x9m.
requirements.txt lists the versions the release was tested with.

WHAT PRODUCES WHAT (table and figure numbers refer to the manuscript, draft 12)
  x9l  code/x9l/benchmarks.py     panel list, B0 to B3, Supplementary Table S1      outputs/x9l
  x9b  code/x9b/generations2.py   residual correlation (Supplementary Table S3)     outputs/x9b
  x9e  code/x9e/gradient.py       gradient (Figure 2 data, Supplementary Table S4)  outputs/x9e
  x9f  code/x9f/revision.py       Tables 1, 2, S2, S5                               outputs/x9f
  x9g  code/x9g/triples.py        ARCHIVED binary-majority triples, superseded by x9l and x9m      outputs/x9g
  x9h  code/x9h/complement.py     error floor, complement regression                outputs/x9h
  x9i  code/x9i/chance.py         chance-corrected rescue                           outputs/x9i
  x9k  code/x9k/depth.py          Table S9, below the top answer                    outputs/x9k
  x9m  code/x9m/review3.py        Tables 3, 4, S6, S7; calibrated benchmarks; randomized plurality policy;
                                  its B3t columns are the FIXED-OFFSET sensitivity  outputs/x9m
  x9n  code/x9n/review4.py        B3t with offsets re-solved in every resample (primary), Table S8   outputs/x9n
  figures     code/x12/figures/figures.py      Figures 2, 3 and 4 (submitted images)     outputs/figures
  fig_example code/x12/figures/fig_example.py  Figure 1, worked example (submitted image) outputs/figures
  x10b        code/x10b/agreement.py           Supplementary Table S10, agreement between frontier pairs   outputs/x10b
  prompts     code/x10d/make_prompts.py        Supplementary Methods S8: prompt, model identifiers, settings prompts
          code/x9z, x9r, x9q and x9p figures: earlier versions, kept for the r11 and earlier records
Each outputs/<step>/stdout.txt is the log of the run that produced that folder (12 December 2026, 2,000 resamples).
Supplementary Table S3 is taken from outputs/x9b, computed with the second-run frontier records like every other
table; in manuscript drafts up to 11 it had been computed with first-run records.
Source columns for the figures are listed at the top of figures.py.

DATA AND PROVENANCE
  data/ holds the cases and the frozen per-item records (one JSON object per API call attempt). See PROVENANCE.md.
  data/frontier_native_q2.jsonl is a filtered derivative with the records of a model outside this paper removed.
  data/frontier_openrouter_g2j.jsonl holds 7,282 attempt records: 7,110 successful responses and 172 failed attempts
  that were retried; no failure is unresolved.

LICENSE: MIT, for the code. The case reports come from MedCaseReasoning and keep their original terms.

MANIFEST.json lists the SHA-256 of every file in this bundle.
