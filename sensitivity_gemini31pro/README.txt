Sensitivity analysis: the frontier models' second run with Gemini 3.1 Pro preview in place of Gemini 4 Argon.

These are the outputs/ and prompts/ folders of release r11, unchanged (every file is byte-identical to r11). They were
computed with data/frontier_openrouter_g2g.jsonl, in which the model labeled "argon" is google/gemini-3.1-pro-preview.
They are NOT the results of the manuscript (see README.txt, release r12). File and folder names inside are as in r11,
so "argon" here means Gemini 3.1 Pro preview in the second run and Gemini 4 Argon in the first run.
To regenerate: FRONTIER_SECOND_RUN=data/frontier_openrouter_g2g.jsonl bash run_all.sh 2000 rerun_gemini31pro
Headline values with these records: frontier excess agreement 0.155 (0.112 to 0.197); slope on accuracy 0.86 (0.68 to
1.07); frontier panel against B3c -0.013 (-0.021 to -0.006).
