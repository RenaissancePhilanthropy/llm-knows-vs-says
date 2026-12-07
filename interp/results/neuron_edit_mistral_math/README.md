# Neuron edit, Mistral-Small-24B on MATH (2026-12-07, preliminary)

Question: does shifting the MLP neurons that mark a right attempt make the model better at math?

Made with `interp/steer_neurons_math.py`. Neurons were scored on the 750-record capture
(`interp/results/fix_mistral_math/meta_2026-12-07.jsonl`, 150 questions x 5 samples, 48 mixed
questions). Each run answers the 150 questions once, greedy, with the listed neurons shifted by
`alpha` SDs at every answer-turn token. Baseline: 108/150.

| file | neurons | edit | correct | fixed | broken |
|---|---|---|---|---|---|
| right_L28_k100_a8 | 100 within-question, layer 28 | toward right, 8 | 110 | 4 | 2 |
| right_L28_k100_a16 | same | toward right, 16 | 108 | 3 | 3 |
| right_L28_k100_a32 | same | toward right, 32 | 104 | 5 | 9 |
| right_L28_k200_a16 | 200 within-question | toward right, 16 | 103 | 3 | 8 |
| wrong_L28_k100_a8 / a16 / a32 | 100 within-question | toward wrong | 107 / 110 / 108 | 2 / 4 / 5 | 3 / 2 / 5 |
| random_L28_k100_a8 / a16 / a32 | 100 random | random signs | 109 / 107 / 104 | 3 / 4 / 5 | 2 / 5 / 9 |
| easy_L28_k100_a8 / a16 | 100 difficulty neurons | toward easy | 104 / 102 | 2 / 1 | 6 / 7 |
| hard_L28_k100_a16 | 100 difficulty neurons | toward hard | 109 | 5 | 4 |
| right_3L / wrong_3L / random_3L (k100, a8) | 100 each at layers 20, 28, 36 | | 104 / 103 / 102 | 3 / 2 / 2 | 7 / 7 / 8 |

No edit differs from the baseline or from the random control (`compare.txt` has the sign tests).

Limits: the neurons were found at the turn-3 confidence token, after the answer; 150 paired
questions detect only changes of about 8 points; 4 of the 42 wrong baseline answers hit the
3072-token cap.
