# Data provenance

Every analysis input in data/ against the original analysis snapshot (outputs/x9l_snapshot/SNAPSHOT.json).

| Bundle file | Original snapshot file | Original SHA-256 | Bundle SHA-256 | Relation |
|---|---|---|---|---|
| data/frontier_openrouter_g2g.jsonl | runs/study2_generations_g2g/main.jsonl | 5723f01b8fbed19d01f44bc0dea56c568fea3657eb3ea896e1caeb7dfe680494 | 5723f01b8fbed19d01f44bc0dea56c568fea3657eb3ea896e1caeb7dfe680494 | byte-identical |
| data/frontier_native_q2.jsonl | runs/study2_main_q2/main.jsonl | 706423ad5618d4c38382fe006ff0b98189d2acfbcffc8d40eaff1db13061f92d | 6c50b3c9dea55e061314c932b06b1ec11fb5b8b620b3675a9e0d48a284a5cfed | filtered derivative (see below) |
| data/comparison_after_refill_g2i.jsonl | runs/study2_generations_g2i/main.jsonl | 264265bc83fb23a74517008c2e26dd3e2100ed0f33fc005c4a38fae2b3204427 | 264265bc83fb23a74517008c2e26dd3e2100ed0f33fc005c4a38fae2b3204427 | byte-identical |
| data/comparison_initial_g2.jsonl | runs/study2_generations_g2/main.jsonl | 1b67829c1fa098cc099cc13c1292da2c8f62f9f8a22d7c456e1ca7759651ebab | 1b67829c1fa098cc099cc13c1292da2c8f62f9f8a22d7c456e1ca7759651ebab | byte-identical |

data/cases_s2.jsonl is byte-identical to runs/study2_cases_final/test/cases_s2.jsonl (SHA-256 822acd226c63e7a8e0ac1eb0387140d1c438621a9b61b239e1d6fcc905984416).

## Filtering rule for data/frontier_native_q2.jsonl

Read the original file line by line; drop any line that is not valid JSON; drop any record whose "model" field, lower-cased, equals "jev" (a model outside this paper); write every other line unchanged and in order.
Original: 9480 lines; undecodable lines: 0; records removed: 2370; records kept: 7110.
Applying the rule to the original reproduces the shipped file exactly (SHA-256 6c50b3c9dea55e061314c932b06b1ec11fb5b8b620b3675a9e0d48a284a5cfed; match).
The analysis scripts read only the three frontier models from this file (they select records by model name), so the removed records never entered any result.

## Attempt records

data/frontier_openrouter_g2g.jsonl holds 7377 attempt records: 7,110 successful responses and 267 failed attempts that were retried. All 6,210 frontier answers at the nonzero disclosure steps analysed are present; no failure is unresolved.
