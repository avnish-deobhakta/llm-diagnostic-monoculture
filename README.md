<h1 align="center">Shared diagnostic errors across 29 language models</h1>

<p align="center">
  <b>More accurate models converge on the frontier's wrong answers</b>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25142771"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25142771.svg" alt="DOI"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
  <a href="https://osf.io/u7a2s"><img src="https://img.shields.io/badge/OSF-companion%20study%20u7a2s-1682D4.svg" alt="OSF registration of the companion study"></a>
  <a href="https://arxiv.org/abs/2505.11733"><img src="https://img.shields.io/badge/data-MedCaseReasoning-yellow.svg" alt="Dataset"></a>
  <img src="https://img.shields.io/badge/model%20calls-none-brightgreen.svg" alt="No model calls">
  <img src="https://img.shields.io/badge/status-manuscript%20in%20preparation-orange.svg" alt="Status">
</p>

<p align="center">
  Deobhakta AA, Drucker D, Rosen RB, Herskowitz W, Tai TYT, Riina N, Harris A, Tsai JC<br>
  New York Eye and Ear Infirmary of Mount Sinai, Icahn School of Medicine at Mount Sinai &nbsp;·&nbsp;
  <a href="mailto:adeobhakta@nyee.edu">adeobhakta@nyee.edu</a>
</p>

---

## Overview

A second opinion is only worth having if it is reached independently of the first. We asked whether that holds when the second opinion is another language model. **Twenty-nine models** (3 frontier, 26 comparison) chose a diagnosis from a fixed option list for **300 published case reports** from [MedCaseReasoning](https://arxiv.org/abs/2505.11733), each revealed in stages, giving **2,070 case-steps**. Whenever two models were both wrong, we asked whether they chose the *same* wrong answer more often than the other models' wrong answers on that case-step would predict.

They did, and more so the better the models were. When two frontier models were both wrong, they picked the same wrong diagnosis **74.7%** of the time against **59.8%** expected (**excess agreement 0.149**; 95% CI, 0.104 to 0.194). Across the 26 comparison models, agreement with the frontier's wrong answers **rose with accuracy** (slope 0.78; R² 0.82). A three-model vote of the frontier models fell short of what independent errors would give, and the other models corrected a frontier error no more often than guessing among the remaining options would.

<p align="center">
  <img src="figures/fig2_agreement_by_accuracy.png" alt="Excess agreement with the frontier models' wrong answers, by model accuracy" width="760">
</p>

<p align="center">
  <sub><b>Figure 2 of the manuscript.</b> Each point is one comparison model: its accuracy against its excess agreement with the three frontier models' wrong answers (bars are 95% CIs). The star is the frontier models' excess agreement with each other.</sub>
</p>

## Key results

| Finding | Estimate (95% CI) |
| :--- | :---: |
| **Frontier pairs, both wrong: same wrong option** (observed against expected) | **74.7%** against 59.8% |
| &nbsp;&nbsp;&nbsp;&nbsp;Excess agreement, frontier pairs | **0.149** (0.104 to 0.194) |
| &nbsp;&nbsp;&nbsp;&nbsp;Excess agreement, other 2026 pairs from different model families | 0.022 (-0.010 to 0.053) |
| **Excess agreement against accuracy**, 26 comparison models (slope; R² 0.82) | **0.78** (0.61 to 0.98) |
| **Frontier panel vote** against independent errors, difficulty-adjusted (B3c) | -0.021 (-0.030 to -0.013) |
| &nbsp;&nbsp;&nbsp;&nbsp;Same, stratified benchmark (B3s) | -0.042 (-0.054 to -0.031) |
| **Rescue:** a comparison model is right when the frontier panel is wrong | 20.8% (21.7% by even guessing) |
| **Attraction:** a comparison model that is also wrong picks the frontier's wrong answer | 50.4% (28.3% by even guessing) |
| **Two frontier models agree** on the full case | 85.0% to 87.0% of cases |
| &nbsp;&nbsp;&nbsp;&nbsp;Their agreed answer is correct | 90.6% to 92.0% |

All intervals come from a case bootstrap (300 cases resampled with replacement, 2,000 resamples), so the steps of a case stay together. The analyses are exploratory and were not pre-registered; the cases, option lists, prompt, and scoring code come from a pre-registered companion study ([OSF u7a2s](https://osf.io/u7a2s)).

## The task

Each case report is revealed in stages: its first 1, 2, 3, 4, 6, and 8 sentences, then the full text. At every stage a model assigns a probability to each candidate diagnosis, including "a diagnosis not listed here," and its top option is scored against the reference diagnosis. Every model received the same prompt and parser; the exact text is in [`prompts/`](prompts), including the prompt as sent for the case below ([`example_PMC8123563_step4.txt`](prompts/example_PMC8123563_step4.txt)).

<p align="center">
  <img src="figures/fig1_example_case.png" alt="A worked example case, step by step" width="760">
</p>

<p align="center">
  <sub><b>Figure 1 of the manuscript.</b> One case, step by step: the sentences added at each step, the three frontier models' answers, and how the 26 comparison models split across the options.</sub>
</p>

## Panels, rescue, and attraction

<p align="center">
  <img src="figures/fig3_panels.png" alt="Three-model panels against independence benchmarks" width="820">
</p>

<p align="center">
  <sub><b>Figure 3 of the manuscript.</b> 2,462 three-model panels from three different model families: each panel's vote accuracy minus the accuracy expected if its members erred independently. Against the simple benchmark (left), more accurate panels fall further short. Most of that is case difficulty: against the difficulty-adjusted benchmark (right) the other panels sit near zero, and the frontier panel (star) still falls short.</sub>
</p>

<p align="center">
  <img src="figures/fig4_rescue_attraction.png" alt="Rescue of, and attraction to, frontier errors" width="820">
</p>

<p align="center">
  <sub><b>Figure 4 of the manuscript.</b> When the frontier panel is wrong: how often each comparison model is right, minus even guessing (A), and how often a comparison model that is also wrong picks the frontier's wrong answer, minus the other comparison models (B). Bars are 95% CIs.</sub>
</p>

## Models

| Group | Models |
| :--- | :--- |
| **Frontier (3)**, fixed before any data were collected | Fable (`claude-fable-5-1`, Anthropic) · Astra (`gpt-6-astra`, OpenAI) · Argon (`gemini-4-argon`, Google) |
| **Comparison (26)**, released 2024 to 2026, eight model families | GPT-4o, GPT-4o mini, GPT-4.1, GPT-5 · Claude Sonnet 4.5 · Gemini 2.5 Pro · Llama 3.1 8B, Llama 3.1 70B, Llama 4 Maverick · Qwen 2.5 72B, Qwen 3 235B, Qwen 3.8 Max · Mistral Large 2402, Mistral Large 2407, Mistral Medium 3.1, Mistral Small 24B, Mistral Large 4 · Mixtral 8x22B · DeepSeek V3, DeepSeek V3.1, DeepSeek V4 Pro · Gemma 2 27B, Gemma 3 27B, Gemma 4 31B · Aion (Llama 3.1 8B fine-tune) · Dolphin (Mistral Small 24B fine-tune) |

Each frontier model was run twice with the same settings: once through its developer's own API (the first run) and once through OpenRouter with the comparison models' code (the second run). Results use the second run; the first run serves as replication.

> **Author list, December 17, 2026.** The author list was updated to eight authors. No code, record, result, or figure changed. `LICENSE` differs from the copy listed in `MANIFEST.json` only in its copyright line.

> **Correction, December 12, 2026 (release r12).** Releases up to r11 used Gemini 3.1 Pro preview in place of Gemini 4 Argon in the second run: the identifier had been set by naming convention and checked only for availability. Argon was rerun with the correct model and every analysis repeated. The conclusions are unchanged; the numbers on this page are the corrected ones (excess agreement was 0.155, now 0.149; slope was 0.86, now 0.78). The earlier results are kept in the release as a labeled sensitivity analysis (`sensitivity_gemini31pro/`). Details are in [`README.txt`](README.txt) and [`PROVENANCE.md`](PROVENANCE.md).

## Repository layout

| Path | Contents |
| :--- | :--- |
| [`run_all.sh`](run_all.sh) | One command that regenerates every table and figure from the per-item records |
| [`code/s3/`](code/s3) | `analyze2.py`, the scorer registered with the companion study (unchanged) |
| [`code/x9l/`](code/x9l), [`code/x9m/`](code/x9m), [`code/x9n/`](code/x9n) | Three-model panels and independence benchmarks B1 to B3 (Tables 3 and 4; Supplementary Tables S6 to S8) |
| [`code/x9f/`](code/x9f) | Same-wrong-answer agreement, second readers, and agreement across runs (Tables 1 and 2; Supplementary Tables S2 and S5) |
| [`code/x9e/`](code/x9e) | Excess agreement against accuracy (Figure 2 data; Supplementary Table S4) |
| [`code/x9b/`](code/x9b), [`code/x9h/`](code/x9h), [`code/x9i/`](code/x9i), [`code/x9k/`](code/x9k) | Residual correlation, error floor, chance-corrected rescue, and analyses below the top answer (Supplementary Tables S3 and S9) |
| [`code/x10b/`](code/x10b) | Agreement and disagreement between frontier pairs (Supplementary Table S10) |
| [`code/x10d/`](code/x10d), [`prompts/`](prompts) | The system message and user prompt every model received, one fully rendered example, and a table of each model's identifier, provider, settings, and call dates |
| [`code/x12/figures/`](code/x12/figures) | `fig_example.py` (Figure 1) and `figures.py` (Figures 2 to 4) |
| `code/x9/`, `code/g2f/`, `code/x11a/`, `code/x9g/`, `code/x9p/` to `code/x9z/` | Shared helpers, the model lists (`slate.json`), and archived earlier versions kept so that earlier releases can be regenerated |
| [`figures/`](figures) | The four manuscript figures as drawn by the scripts above |
| [`data/`](data) | The 300 cases and the per-item model records: the 26 comparison models and both runs of the three frontier models (one JSON object per call attempt) |
| [`outputs/`](outputs) | The shipped results, one folder per step of `run_all.sh` (2,000 resamples) |
| [`sensitivity_gemini31pro/`](sensitivity_gemini31pro) | The release r11 results, computed with Gemini 3.1 Pro preview in place of Gemini 4 Argon in the second run; a labeled sensitivity analysis, not used in the manuscript |
| [`README.txt`](README.txt) | Release notes: which script produces which table and figure |
| [`PROVENANCE.md`](PROVENANCE.md), [`MANIFEST.json`](MANIFEST.json) | Where each data file comes from, and the SHA-256 of every file in the full release bundle |

Folder names (`x9l`, `x9m`, ...) are the internal step names used in `run_all.sh`. Some file and column names keep earlier working terms: a "triple" is a panel, a "lineage" is a model family, "native" is the first run, and "OpenRouter rerun" is the second run.

## Reproducing the results

No script calls a model; everything is computed from frozen per-item records.

```bash
pip install -r requirements.txt
bash run_all.sh 20 rerun_quick     # smoke test: 20 bootstrap resamples, minutes
bash run_all.sh                    # full replay: 2,000 resamples, about 4 to 5 hours on one CPU
STEPS="x10b" bash run_all.sh       # a single step (here Supplementary Table S10, about 2 minutes)
STEPS="prompts" bash run_all.sh    # writes the prompt files and the model settings table (seconds)
```

`run_all.sh` reads the records in `data/` and writes to `rerun/<step>/`. The per-item model records (`data/`), the shipped results (`outputs/`), and the labeled sensitivity analysis (`sensitivity_gemini31pro/`) are in this repository, and release v1.0.1 is archived on Zenodo (https://doi.org/10.5281/zenodo.25142771; later releases are listed under Versions on that record). The files are those of release bundle r12 (`review_bundle_r12.zip`, SHA-256 `6f4c0077f669eefdb6b6652fbe670b822e8227049e62b76e8bee0230cf60322e`); `MANIFEST.json` lists the SHA-256 of every file.

## Data and licenses

- **Case reports**: [MedCaseReasoning](https://arxiv.org/abs/2505.11733) (Wu et al., 2025), built from open-access published case reports. The example in Figure 1 quotes one case's text.
- **Cases, option lists, prompt, and scorer**: the pre-registered companion study, [OSF u7a2s](https://osf.io/u7a2s), registered November 3, 2026, before any model answered a study case.
- **This repository**: [MIT License](LICENSE) for the code; the model records and outputs are released under CC BY 4.0. The case text and candidate diagnoses in `data/cases_s2.jsonl` derive from MedCaseReasoning and remain under the terms of that dataset and of the original reports.

## Citation

If you use this code, please cite the manuscript (in preparation):

```bibtex
@unpublished{deobhakta_shared_errors_2026,
  author = {Deobhakta, Avnish A. and Drucker, David and Rosen, Richard B. and Herskowitz, William and Tai, Tak Yee Tania and Riina, Nicholas and Harris, Alon and Tsai, James C.},
  title  = {Shared diagnostic errors across 29 language models: more accurate models converge on the frontier's wrong answers},
  year   = {2026},
  note   = {Manuscript in preparation},
  url    = {https://github.com/avnish-deobhakta/llm-diagnostic-monoculture}
}
```
