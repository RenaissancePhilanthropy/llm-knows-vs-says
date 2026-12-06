# qwen-confidence (work in progress)

Follow-up to *Knowing Before Saying* (code and data on this repository's `main` branch): does pushing Qwen toward
"more confident", or "less confident", change how many problems it solves, or only what it says about itself?

Prompts, the three turns and grading follow `interp/` on `main`. On a Linux GPU:

    git clone --depth 1 -b qwen-confidence-phase1b https://github.com/RenaissancePhilanthropy/llm-knows-vs-says.git qwen-confidence
    cd qwen-confidence
    nohup bash run_gpu.sh > /dev/null 2>&1 &
    tail -f runs/run_gpu.log

It runs Qwen3.5-4B, then Qwen3.5-9B (`MODELS=...` to change). Results go to `runs/<model>/`; a light copy without the
activation shards is refreshed every five minutes as `runs_light.tar.gz`. On a Mac: `bash run_all.sh`.

| Stage | Module | What it does |
|---|---|---|
| 0 | `qconf.smoke` | load, show the rendered prompt, time a batch, estimate the total time |
| 1 | `qconf.capture` | three turns on 300 MATH-500 problems × 2 sampled attempts; residual stream and all MLP channels at both confidence reads |
| 2 | `qconf.find_levers` | the levers (stated-confidence, will-be-right and correctness directions; the best confidence channel; L18:751 on Qwen3.5-4B) and the activation-structure analysis |
| 3 | `qconf.steer_eval` | each lever pushed toward "more confident" (and the main one toward "less confident") on 200 held-out problems, greedy; then the first six conditions on 150 MMLU-Pro questions |
| 4 | `qconf.summarize` | accuracy and every other measure by condition, paired against baseline |

Hypotheses were written down before the run. Results and the write-up will follow.
