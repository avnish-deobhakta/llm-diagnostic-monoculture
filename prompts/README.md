# Prompt and model settings

Written by `code/x10d/make_prompts.py` from the frozen cases and records; no model calls.

| File | Contents |
| :--- | :--- |
| `system_message.txt` | The system message every model received |
| `user_template.txt` | The user message, with placeholders for the case text and the options |
| `example_PMC8123563_step4.txt` | The user message exactly as sent for case `mcr_test_PMC8123563` at step 4 (the case in Figure 1 of the manuscript) |
| `top_only_template.txt` | Last line of the third request, sent only after two unreadable replies; it replaces the final line of the user message |
| `models_and_settings.csv` | One row per model and run: requested identifier, the model the provider reported, provider, reasoning setting, output-token cap, temperature, first and last call time (UTC), and record counts, all read from the records |

Every model received the same system message and user message at each of the 2,070 case-steps (300 cases),
with no examples and no earlier turns. Frontier models ran at reasoning effort "medium" with a cap of 32,000
output tokens in both runs. Comparison models with a reasoning mode ran at their default reasoning setting with a
16,000-token cap; the others ran with a 4,000-token cap and temperature 1.0. No other sampling parameter
was set. The case text and options come from MedCaseReasoning through the pre-registered companion study (OSF u7a2s).
