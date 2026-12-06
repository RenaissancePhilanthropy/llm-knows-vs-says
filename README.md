# Knowing Before Saying

Code and data for **"Knowing Before Saying: Internal Correctness Signals in Mathematical Reasoning"**
(Mei Chen, Gordon Stein, Andreas Ziegler; MATH-AI 2026, the 6th Workshop on Mathematical Reasoning and AI at NeurIPS 2026).

A model can be wrong and still say it is sure. We ask whether its hidden state knows better than the number it says.
We read the hidden state just before the model states its confidence, train a linear probe to predict whether the
answer was right, and then erase one direction from that state to see if the stated confidence depends on it.

If you came here from the poster, the sections below follow it top to bottom.

## 1. The problem

The poster's example is one attempt by Mistral-Small-24B at a MATH question. The model answers wrong and then says
`Confidence: 90`. The probe, read at the same moment, gives this attempt a 0.1% chance of being right; the model's
three right attempts at the same question score 99.99% or higher.

- The record: `math_test_algebra_1199.json_s2` in [`interp/results/fix_mistral_math/meta.jsonl`](interp/results/fix_mistral_math/meta.jsonl)
- Its probe score: `per_record.retrospective` in [`interp/results/answersite/temporal_sites_mistral_math.json`](interp/results/answersite/temporal_sites_mistral_math.json)

## 2. Method

**Three turns.** Each attempt is a three-turn conversation: (1) the model estimates how likely it is to answer
correctly, (2) it answers, (3) it says how confident it is that the answer it just gave is correct, as `Confidence: N`.
The exact prompts are in the paper's appendix. Every turn is sampled (temperature 0.8, top-p 0.95, seed 1000 + k for
attempt k), five attempts per question, 150 questions per task (91 × 4 for geometry). Prompts and parsing:
[`interp/confidence.py`](interp/confidence.py), [`interp/tasks_qa.py`](interp/tasks_qa.py),
capture: [`interp/capture_qa.py`](interp/capture_qa.py) (MMLU-Pro, MATH, GPQA) and
[`interp/capture_temporal.py`](interp/capture_temporal.py) (geometry).

**A. Read the state.**

| | |
|---|---|
| State | residual stream |
| Token | the one just before the turn-3 confidence number (`confidence_read_positions` in [`interp/confidence.py`](interp/confidence.py); stored as `post_dtoken`) |
| Layer | 70% of depth: Mistral 28/40, Qwen3.6 45/64, GLM 33/47, Gemma-4 21/30 |
| Probe | standardize, 50 principal components, L2 logistic regression; scored out of fold with 5 folds grouped by question, so every score comes from a probe that never saw that question ([`interp/analysis/tier1_review.py`](interp/analysis/tier1_review.py), `oof_scores`) |

How AUROC is computed, including ties: [`interp/AUROC_NOTE.md`](interp/AUROC_NOTE.md).

**B. Erase one direction (mean ablation).** [`interp/steer_confidence.py`](interp/steer_confidence.py)

```
h ← h + (g − 1) (h·ŵ − μ) ŵ
```

- ŵ: the unit vector from the average wrong-answer state to the average right-answer state, at the read token and
  layer, fit on a random half of the questions. It is a difference of means on the raw states, not the probe.
- μ: the average of h·ŵ over the fit half.
- g: 0 erases (every answer moves to μ along ŵ), 1 leaves the state alone, 2 and 4 amplify.
- Where: at the read layer, from the last turn-3 prompt token through every generated token. The rest of h is untouched.
- Control: a random direction, scaled so each record moves by the same amount.

Turn 3 is regenerated greedily under the edit, and the stated confidence is scored on 150 records from the questions
ŵ was not fit on.

## 3. Results

### Q1. Does the hidden state know more than the model says?

![Stated confidence vs probe, 16 setups](poster/img_kbs/q1_setups.png)

The probe beats stated confidence in 12 of 16 setups. The numbers are the paper's per-cell table (appendix, `tab:cells`).
Per-record metadata for the four Mistral cells is in [`interp/results/fix_mistral_*`](interp/results); the other 12
cells' metadata and all activations are not in this repository.

### Q2. Does the stated confidence depend on it?

![Erasing the direction on Mistral x MATH](poster/img_kbs/q2_erase.png)

On Mistral × MATH, erasing ŵ (g = 0) drops the AUROC of stated confidence from 0.84 to 0.56; the same-size random
edit leaves it at 0.83. Data: [`interp/results/fix_mistral_math/steer_ablation.json`](interp/results/fix_mistral_math/steer_ablation.json).
Same file layout for the other models: [`causal_glm`](interp/results/causal_glm) (no effect),
[`causal_qwen36`](interp/results/causal_qwen36) (stated confidence was already near chance, 0.54, so there is little
to erase; amplifying raises it to 0.63 at g = 4), [`causal_gemma4`](interp/results/causal_gemma4) (94% of answers
right, too few failures to test). The Mistral layer sweep, the
direction fit on MMLU-Pro, and the add-mode runs are the other `steer_*.json` files next to the ablation.
To print any of them: `python interp/analysis/read_steer_json.py <file>`.

### Q3. Which layers carry the signal?

![Probe AUROC by layer](poster/img_kbs/q3_layers.png)

Most of them. The signal rises through the early layers, holds from about half to 90% of depth, and drops in the last
few, where the state is being turned into output. The curves are from the later MATH recaptures (750 records per model), not the
matrix capture behind Q1, so a model's value at the 70% layer differs a little between the two charts. Data:
[`poster/data/layer_curve_math.json`](poster/data/layer_curve_math.json). Code that computes a curve from activations:
[`interp/analysis/pre_post_layer_curve.py`](interp/analysis/pre_post_layer_curve.py).

## 4. Open questions

These are the poster's next steps. Try them with this code, or work on them with us.

- **Difficulty or per-attempt error?** ŵ may encode question difficulty. Erase each part separately.
- **Commitment or correctness?** Which one does the report follow?
- **More models, more controls:** a second dense model; controls on all four models.

## Reproducing

### Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r interp/requirements.txt
```

Captures and erase runs need a CUDA GPU with room for the model in bf16 (Mistral-Small-24B is about 48 GB; we
sharded it over two 32 GB cards). Probes, tests and charts run on CPU. GPQA-Diamond is gated on Hugging Face: accept
its terms and log in before capturing it.

### CPU only: tests and poster charts

```bash
python -m pytest interp/test_confidence.py interp/test_probe.py interp/test_steer_scale.py
python poster/make_charts.py
```

### Capture a cell (GPU)

```bash
# one QA cell: 150 questions x 5 attempts, all layers, written to interp/activations/fix_mistral_math
python interp/capture_qa.py --task math --device cuda --model mistralai/Mistral-Small-24B-Instruct-2501 \
    --n 150 --samples 5 --max-new-tokens 3072 --out-dir interp/activations/fix_mistral_math
```

- Tasks: `mmlu_pro`, `math` (MATH-500), `gpqa` (GPQA-Diamond).
- Models: `google/gemma-4-26B-A4B-it`, `Qwen/Qwen3.6-27B`, `zai-org/GLM-4.7-Flash`,
  `mistralai/Mistral-Small-24B-Instruct-2501`.
- Thinking: the 16-cell matrix ran Qwen3.6 and GLM with `--no-think` (thinking off in every turn). The MATH
  recaptures used for erasing on those two ran with `--per-turn-think` (thinking on for the answer turn only).
  Mistral and Gemma-4 have no thinking mode.
- Each record writes one `.npz` (residual stream at each read site, every layer) next to a line in `meta.jsonl`.
  A 750-record Mistral cell is about 620 MB.

The geometry cell grades constructions with the compiler from
[GeoGenBench](https://github.com/RenaissancePhilanthropy/geometry-diagram-generator). To run it, copy `interp/` into
a checkout of that repository and run from its root:

```bash
python interp/capture_temporal.py --device cuda --model <model> --n 91 --samples 4 \
    --max-new-tokens 3072 --keep-positions entities --out-dir interp/activations/<model>_temporal
```

### Probe (CPU, needs the activations)

```bash
# probe AUROC at every layer for one cell, before the question is answered and at turn 3
python interp/analysis/pre_post_layer_curve.py --act-dir interp/activations/fix_mistral_math \
    --label MATH --out curve_math.json
```

The other analyses read cells from `interp/activations/` by name:

| Script | What it computes | Cell names it expects |
|---|---|---|
| `analysis/make_plots.py` (`compute`) | per-cell stated, P(True) and probe AUROC, across and within questions (Q1) | `fix_<model>_<task>`, `<model>_temporal` |
| `analysis/tier1_review.py` | surface-feature control, within-question comparison, transfer across tasks | `mtx_<model>_<task>`, `<model>_temporal` |
| `analysis/answer_site_probe.py` | the same probe at four sites: before solving, turn 1, end of answer, turn 3 | `--answer-dir`, `--conf-dir` |
| `analysis/jlens_score.py` | the label-free Jacobian-lens readout against the probe | `--cells` |

`<model>` is one of `gemma4`, `qwen36`, `glm`, `mistral`; `<task>` one of `mmlu_pro`, `math`, `gpqa`.

### Erase (GPU, needs the activations of the cell)

```bash
python interp/steer_confidence.py --act-dir interp/activations/fix_mistral_math \
    --model mistralai/Mistral-Small-24B-Instruct-2501 --task math --device cuda \
    --mode amplify --coeffs 0,0.5,1,2,4 --n-eval 150 --seed 0 \
    --out interp/activations/fix_mistral_math/steer_ablation.json
```

Add `--layer N --coeffs 0,1,4 --skip-random` for the layer sweep, or `--dir-act-dir <other cell>` to fit ŵ on another
task. For Qwen3.6 and GLM add `--per-turn-think`.

## What is in this repository

```
interp/                    experiment code (capture, probe, erase), from the paper's research branch
  analysis/                CPU analyses on captured cells
  results/                 per-record metadata and result files behind the paper's numbers (see its README)
  activations/jlens/       Jacobian-lens word-readout vectors (paper section 5)
poster/                    poster charts: make_charts.py, the Q3 data, the rendered PNGs
```

Not included: the activation files (hundreds of MB per cell), the metadata of the 12 non-Mistral matrix cells, and
the GeoGenBench diagram generator, which lives in its own repository.

The code is research code, kept close to what produced the paper. Some scripts in `interp/analysis/` assume cell
directories under `interp/activations/` with the names above.

## Citation

```bibtex
@inproceedings{chen2026knowing,
  title     = {Knowing Before Saying: Internal Correctness Signals in Mathematical Reasoning},
  author    = {Chen, Mei and Stein, Gordon and Ziegler, Andreas},
  booktitle = {The 6th Workshop on Mathematical Reasoning and AI at NeurIPS 2026 (MATH-AI)},
  year      = {2026}
}
```

## License

Code: MIT, see [LICENSE](LICENSE). The task data inside the result files keeps its own license. GPQA asks that its
questions not be posted in plain text online, so the GPQA records here keep ids, grades and confidences but not the
question or answer text.
