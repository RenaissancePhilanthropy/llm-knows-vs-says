# Neuron edit, Qwen3.6-27B on MATH (2026-12-07, not a usable test)

Capture stopped early: 501 records over 102 questions (`interp/results/fix_qwen36_math/meta.jsonl`),
thinking off. Qwen gets 94% of attempts right and states confidence 100 on about 95% of records.

- Only 6 mixed questions, so within-question neurons are at noise (top |d| 1.83 against 1.67
  expected from the best of 17408 noise neurons). That edit was not run.
- Difficulty neurons (layer 45, `neurons_between_L45.json`) were edited instead. On question means
  the top correlation with accuracy is 0.81 against a shuffle maximum of 0.50.
- Baseline 96/102. Five of the six wrong answers hit the 3072-token cap, and nearly every flip in
  `compare.txt` involves an answer that hit it, so the flips are length effects.

| file | edit | correct | fixed | broken |
|---|---|---|---|---|
| easy_k100_a8 / a16 | toward easy | 95 / 95 | 0 / 1 | 1 / 2 |
| hard_k100_a8 / a16 | toward hard | 96 / 93 | 1 / 0 | 1 / 3 |
| random_k100_a8 / a16 | random | 95 / 95 | 0 / 1 | 1 / 2 |

A fair test needs harder questions and a larger token limit.
