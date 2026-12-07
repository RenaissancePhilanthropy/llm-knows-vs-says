# Within-question decomposition of the steering results

Work in progress, Dec 2026. Not part of the published paper.

## What is here

- `interp/analysis/read_steer_decomposed.py` splits each stored steering run into a
  between-question part (does stated confidence track how hard the question is) and a
  within-question part (does it track whether this attempt was right, on the same question).
  Runs on the existing `steer_*.json` files, no GPU.
- `steer_decomposed_all.txt` is its output for every stored run.
- `interp/analysis/neuron_within_question.py` scores single neurons on the same split.
  It needs raw `post_dtoken` activations from a GPU capture, which are not in this repo.
  `--dry-run` checks it on synthetic data.

## Main reading (Mistral-Small-24B, MATH, layer 28)

As the probe direction is amplified, the between-question confidence gap grows from
0.8 to 45.8 points (AUROC 0.51 to 0.90). The within-question gap stays between 0.7 and
5.4 points (AUROC 0.50 to 0.64). The direction carries question difficulty, not
per-attempt error. The same holds at layers 12 to 36 and for the direction learned on
MMLU-Pro.

## Limits

- Only 14 of 30 evaluated questions have both right and wrong attempts.
- Many within-question pairs are tied at 95 or 100, which pulls AUROC toward 0.5.
  The confidence gap is tie-free.
- The direction was fitted on pooled labels, so it leans toward a between-question
  direction by construction. A separately fitted within-question direction is next.

## Next

1. Residual stream: the original cell's activations (`interp/activations/fix_mistral_math`
   on the GPU box, about 620 MB, not in git) already hold `post_dtoken`, so this needs no
   new capture:

       python interp/analysis/neuron_within_question.py \
           --act-dir interp/activations/fix_mistral_math --key post_dtoken --layer 28 \
           --out interp/results/decomposed/neurons_res_L28.npz

2. MLP neurons, as a separate forward-only run on the same 750 attempts (no generation,
   same labels; about 32,768 neurons per layer):

       python interp/capture_mlp_neurons.py \
           --meta interp/results/fix_mistral_math/meta.jsonl \
           --model mistralai/Mistral-Small-24B-Instruct-2501 --task math --device cuda \
           --mlp-layers 20,28,36 --out-dir interp/activations/mlp_mistral_math
       python interp/analysis/neuron_within_question.py \
           --act-dir interp/activations/mlp_mistral_math --key post_mlp --layer 28 \
           --out interp/results/decomposed/neurons_mlp_L28.npz

   Smoke-test first with `--limit 5`. Each run loads the 24B model in bf16 (about 48 GB),
   so two in parallel need two GPUs.

3. Ablate the top per-attempt neurons and rerun the confidence turn.
4. Commitment check against Kumaran (arXiv 2606.29490).

The neuron scores: the within-question score is the right-minus-wrong gap on the same
question, divided by the unit's within-question spread. The difficulty score correlates
question-mean activation with question accuracy separately among right attempts and among
wrong attempts, so a pure per-attempt unit is not counted as a difficulty unit.
