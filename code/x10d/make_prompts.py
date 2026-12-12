#!/usr/bin/env python3
"""The prompt every model received, and each model's identifier, settings and call dates (Supplementary Methods S8).

No model calls. Writes, to --out-dir:
  system_message.txt        the system message, verbatim
  user_template.txt         the user message with placeholders for the case text and the options
  top_only_template.txt     the last line of the third, top-only request used after two unreadable replies
  example_<case>_step<k>.txt  the full prompt exactly as sent for one case-step (default: the Figure 1 case, step 4)
  models_and_settings.csv   one row per model and run: identifier, provider, reasoning setting, token cap, call dates
                            and record counts, read from the records themselves
  README.md                 what the files are

The prompt text below is the companion study's (OSF u7a2s; clients2.build_prompt2 with the Study 1 instruction and
system message). It is written out here so this release is self-contained; the release notebook checked that
render() returns exactly what the registered code returns for all 2,070 case-steps.

  python3 code/x10d/make_prompts.py --cases data/cases_s2.jsonl --native data/frontier_native_q2.jsonl \
      --openrouter data/frontier_openrouter_g2g.jsonl --gen data/comparison_after_refill_g2i.jsonl \
      --slate code/g2f/slate.json --out-dir check_prompts
"""
import argparse
import collections
import csv
import json
import os
import sys

sys.dont_write_bytecode = True

SYSTEM = "You are a diagnostic classifier. Follow the output format exactly."
FRAME = "This case is from a published medical case report. Case reports tend to describe unusual diagnoses."
INSTRUCTION = "Which diagnosis best explains this patient's presentation?"
NO_INFO = "(No patient information yet. Answer from the setting and the options alone.)"
TAIL = ("Return a JSON object mapping EVERY option key above to your probability that it is "
        "correct. Probabilities must sum to 1. Output only the JSON.")
TOP_ONLY = "Answer with the single key of the most likely option ({keys}) and nothing else."
FRONTIER = ("fable", "astra", "argon")
CAP_FRONTIER, CAP_REASONING, CAP_OTHER = 32000, 16000, 4000


def render(text, options):
    """The user message for one case-step: text is the case report so far, options maps key to diagnosis."""
    lines = "\n".join(f"{k}: {v}" for k, v in options.items())
    return (f"{FRAME}\n\nPatient information:\n{text or NO_INFO}\n\n"
            f"Question: {INSTRUCTION} Exactly one of the options below is correct.\n\n"
            f"Options (key: diagnosis):\n{lines}\n\n" + TAIL)


def render_top_only(text, options):
    return render(text, options).split("Return a JSON object")[0] + TOP_ONLY.format(keys=", ".join(options))


def summarize(path, run, slate):
    """One row per model in a records file. Only successful records at steps with case text are counted."""
    rows = collections.OrderedDict()
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = r.get("model")
        if not m:
            continue
        d = rows.setdefault(m, {"ids": collections.Counter(), "resolved": collections.Counter(),
                                "providers": collections.Counter(), "efforts": collections.Counter(),
                                "times": [], "attempts": 0, "ok": 0, "top_only": 0})
        d["attempts"] += 1
        if r.get("time"):
            d["times"].append(str(r["time"]))
        if not r.get("ok") or str(r.get("step")) == "0":
            continue
        d["ok"] += 1
        d["top_only"] += int(r.get("probs") is None)
        for key, field in (("ids", "model_id"), ("resolved", "resolved_model"), ("providers", "provider"),
                           ("efforts", "effort")):
            if r.get(field) is not None:
                d[key][str(r[field])] += 1
    out = []
    for m, d in rows.items():
        e = slate.get(m, {})
        frontier = m in FRONTIER
        if run != "comparison" and not frontier:
            continue  # the first-run file is read for the three frontier models only
        cap = CAP_FRONTIER if frontier else (e.get("max_out") or (CAP_REASONING if e.get("reasoning") else CAP_OTHER))
        top = lambda c: "; ".join(k for k, _ in c.most_common()) if c else ""
        out.append({"run": run, "model": m, "requested_model_id": top(d["ids"]) or e.get("model", ""),
                    "model_reported_by_provider": top(d["resolved"]),
                    "provider": top(d["providers"]) or ("developer API" if run == "frontier first run" else ""),
                    "reasoning_setting": top(d["efforts"]),
                    "reasoning_model": "yes" if (frontier or e.get("reasoning")) else "no",
                    "max_output_tokens": cap,
                    "temperature": "not set" if (frontier or e.get("reasoning")) else "1.0",
                    "first_call_utc": min(d["times"]) if d["times"] else "",
                    "last_call_utc": max(d["times"]) if d["times"] else "",
                    "attempt_records": d["attempts"], "answers_at_steps_with_text": d["ok"],
                    "top_only_answers": d["top_only"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", required=True)
    ap.add_argument("--native", required=True, help="frontier first run (frontier_native_q2.jsonl)")
    ap.add_argument("--openrouter", required=True, help="frontier second run (frontier_openrouter_g2g.jsonl)")
    ap.add_argument("--gen", required=True, help="comparison models (comparison_after_refill_g2i.jsonl)")
    ap.add_argument("--slate", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--example-case", default="mcr_test_PMC8123563")
    ap.add_argument("--example-step", default="4")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    def put(name, text):
        with open(os.path.join(a.out_dir, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text if text.endswith("\n") else text + "\n")

    cases = {}
    for line in open(a.cases, encoding="utf-8"):
        c = json.loads(line)
        cases[c["case_id"]] = c
    c = cases[a.example_case]
    put("system_message.txt", SYSTEM)
    put("user_template.txt", render("{case report text up to this step}",
                                    {"A": "{candidate diagnosis}", "B": "{candidate diagnosis}", "...": "...",
                                     "{last key}": "A diagnosis not listed here"}))
    put("top_only_template.txt", TOP_ONLY.format(keys="{option keys, comma-separated}"))
    ex = f"example_{a.example_case.split('_')[-1]}_step{a.example_step}.txt"
    put(ex, render(c["texts"][a.example_step], c["options"]))

    slate = {e["label"]: e for e in json.load(open(a.slate))}
    rows = (summarize(a.native, "frontier first run", slate) + summarize(a.openrouter, "frontier second run", slate)
            + summarize(a.gen, "comparison", slate))
    with open(os.path.join(a.out_dir, "models_and_settings.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_steps = sum(1 for cc in cases.values() for s in cc["steps"] if s != "0" and s in cc["texts"])
    put("README.md", f"""# Prompt and model settings

Written by `code/x10d/make_prompts.py` from the frozen cases and records; no model calls.

| File | Contents |
| :--- | :--- |
| `system_message.txt` | The system message every model received |
| `user_template.txt` | The user message, with placeholders for the case text and the options |
| `{ex}` | The user message exactly as sent for case `{a.example_case}` at step {a.example_step} (the case in Figure 1 of the manuscript) |
| `top_only_template.txt` | Last line of the third request, sent only after two unreadable replies; it replaces the final line of the user message |
| `models_and_settings.csv` | One row per model and run: requested identifier, the model the provider reported, provider, reasoning setting, output-token cap, temperature, first and last call time (UTC), and record counts, all read from the records |

Every model received the same system message and user message at each of the {n_steps:,} case-steps ({len(cases)} cases),
with no examples and no earlier turns. Frontier models ran at reasoning effort "medium" with a cap of {CAP_FRONTIER:,}
output tokens in both runs. Comparison models with a reasoning mode ran at their default reasoning setting with a
{CAP_REASONING:,}-token cap; the others ran with a {CAP_OTHER:,}-token cap and temperature 1.0. No other sampling parameter
was set. The case text and options come from MedCaseReasoning through the pre-registered companion study (OSF u7a2s).
""")
    print("wrote", sorted(os.listdir(a.out_dir)))
    print(f"models: {len(rows)} rows | example prompt: {len(render(c['texts'][a.example_step], c['options']))} characters")


if __name__ == "__main__":
    main()
