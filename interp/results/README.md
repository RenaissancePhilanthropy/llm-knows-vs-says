# interp/results

Small result files behind the paper's numbers. The activations (`.npz`, one per record, hundreds of MB per cell)
are not here.

| Directory | What | Records |
|---|---|---|
| `fix_mistral_{mmlu_pro,math,gpqa}` | Mistral-Small-24B matrix cells: 150 questions x 5 attempts | 750 each |
| `fix_mistral_temporal` | Mistral-Small-24B geometry cell: 91 prompts x 4 attempts | 364 |
| `fix_mistral_math/steer_*.json` | erase and amplify runs on Mistral x MATH: `steer_ablation` (the paper's table), layer sweep `steer_layer{12,20,28,36}`, direction fit on MMLU-Pro `steer_dir_from_mmlu`, add mode `steer_add`, earlier amplify runs | |
| `causal_{glm,gemma4}` | MATH recaptures used for erasing on GLM-4.7-Flash and Gemma-4, with their `steer_ablation.json` | 750 each |
| `causal_qwen36` | the Qwen3.6 erase result and its console log (its recapture metadata was not saved) | |
| `ansite_mistral_*` | answer-site reads of the Mistral cells: one record per attempt, no text | 750 each |
| `answersite/temporal_sites_mistral_*.json` | probe AUROC at four sites (before solving, turn 1, end of answer, turn 3), with per-record out-of-fold scores | |
| `tier1_review.json` | surface-feature control, within-question comparison and transfer across tasks | |
| `curve_{mmlu_pro,geometry}.json` | Mistral probe AUROC by layer at two sites: the last prompt token before anything is asked, and turn 3 | |

## meta.jsonl fields

One line per attempt.

- `pid`: `<task item id>_s<k>`, attempt k of that question
- `prompt`, `answer`: the question and the model's turn-2 answer (null for GPQA, see below)
- `pre_conf`, `post_conf`: the stated confidence in turn 1 and turn 3 (0 to 100); `pre_completion`, `post_completion`: the raw replies
- `grade.ok`: whether the answer was right; `gold`, `extracted`: the reference and the parsed answer
- `p_true`: P(True) baseline from a teacher-forced branch off turn 2
- `mean_logp_answer`, `mc_logprobs`: token log-probability baselines

GPQA asks that its questions not appear in plain text online. In `fix_mistral_gpqa/meta.jsonl` the `prompt` and
`answer` fields are null, as are the 35 confidence replies in which the model went on past the number. Everything
else is kept. To rerun an analysis that needs GPQA text, recapture the cell.
