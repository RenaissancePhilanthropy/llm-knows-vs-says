"""
Neuron-level within-question correctness analysis.

For each neuron at a chosen layer, compute how well that single neuron
discriminates right from wrong attempts *within the same question* (i.e.
after removing the question-mean). This identifies neurons that carry the
per-attempt error signal as opposed to the question-difficulty signal.

Expects a capture directory with:
  - meta.jsonl: one JSON line per attempt, with "pid" and "grade.ok"
  - {pid}.npz:  with "post_dtoken" array of shape [n_layers, d_model]

Usage (after GPU capture):
    python interp/analysis/neuron_within_question.py \\
        --act-dir interp/activations/fix_mistral_math \\
        --layer 28 --top 50

Without activations (dry run to test the pipeline):
    python interp/analysis/neuron_within_question.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def qid(pid: str) -> str:
    return re.sub(r"_s\d+$", "", pid)


def load_activations(act_dir: pathlib.Path, layer: int):
    """Load per-attempt activations at the confidence decision token.

    Returns:
        acts:  dict[pid] -> 1D array [d_model]
        meta:  dict[pid] -> {"ok": bool, "qid": str}
    """
    meta_path = act_dir / "meta.jsonl"
    recs = [json.loads(line) for line in meta_path.read_text().splitlines()]

    acts, meta = {}, {}
    for r in recs:
        pid = r["pid"]
        npz_path = act_dir / f"{pid}.npz"
        if not npz_path.exists():
            continue
        try:
            z = np.load(npz_path)
        except (EOFError, OSError, ValueError):
            continue
        if "post_dtoken" not in z:
            continue
        # post_dtoken shape: [n_layers, d_model]
        vec = z["post_dtoken"][layer].astype(np.float32)
        acts[pid] = vec
        meta[pid] = {"ok": r["grade"]["ok"], "qid": qid(pid)}

    return acts, meta


def within_question_neuron_scores(acts, meta, metric="gap"):
    """Score each neuron on within-question discrimination.

    For each mixed question (has both right and wrong attempts):
      gap:  mean(neuron|ok) - mean(neuron|fail), averaged across questions
      auroc: within-question AUROC per neuron

    Returns: array of shape [d_model] with the per-neuron score.
    """
    # Group by question
    by_q = defaultdict(list)
    for pid, m in meta.items():
        by_q[m["qid"]].append((pid, m["ok"]))

    # Keep only mixed questions
    mixed = {q: pids for q, pids in by_q.items()
             if any(ok for _, ok in pids) and any(not ok for _, ok in pids)}

    if not mixed:
        raise ValueError("No mixed questions found (need both right and wrong attempts)")

    d_model = next(iter(acts.values())).shape[0]
    print(f"Mixed questions: {len(mixed)}, d_model: {d_model}")

    if metric == "gap":
        # Per-neuron within-question gap
        gaps = np.zeros(d_model, dtype=np.float64)
        for q, pids in mixed.items():
            ok_vecs = np.stack([acts[pid] for pid, ok in pids if ok])
            fail_vecs = np.stack([acts[pid] for pid, ok in pids if not ok])
            gaps += ok_vecs.mean(0) - fail_vecs.mean(0)
        gaps /= len(mixed)
        return gaps

    elif metric == "auroc":
        # Per-neuron within-question AUROC (mean-centered per question)
        from sklearn.metrics import roc_auc_score
        aurocs = np.full(d_model, np.nan)
        for dim in range(d_model):
            labels, scores = [], []
            for q, pids in mixed.items():
                vals = [(acts[pid][dim], ok) for pid, ok in pids]
                q_mean = np.mean([v for v, _ in vals])
                for v, ok in vals:
                    scores.append(v - q_mean)
                    labels.append(int(ok))
            if len(set(labels)) == 2:
                aurocs[dim] = roc_auc_score(labels, scores)
        return aurocs

    else:
        raise ValueError(f"Unknown metric: {metric}")


def between_question_neuron_scores(acts, meta):
    """Score each neuron on between-question discrimination.

    For each question, compute mean activation across attempts, then
    correlate with question accuracy rate.

    Returns: array of shape [d_model] with per-neuron correlation.
    """
    by_q = defaultdict(list)
    for pid, m in meta.items():
        by_q[m["qid"]].append((pid, m["ok"]))

    d_model = next(iter(acts.values())).shape[0]
    q_means = []
    q_accs = []
    for q, pids in by_q.items():
        vecs = np.stack([acts[pid] for pid, _ in pids])
        q_means.append(vecs.mean(0))
        q_accs.append(np.mean([ok for _, ok in pids]))

    q_means = np.stack(q_means)  # [n_questions, d_model]
    q_accs = np.array(q_accs)    # [n_questions]

    # Per-neuron correlation with question accuracy
    corrs = np.array([np.corrcoef(q_means[:, d], q_accs)[0, 1]
                      for d in range(d_model)])
    return corrs


def dry_run():
    """Generate synthetic data to test the pipeline."""
    print("=== DRY RUN (synthetic data) ===")
    rng = np.random.default_rng(42)
    d_model = 64
    n_questions = 30
    n_attempts = 5

    # Plant signal: neuron 7 tracks within-question correctness,
    # neuron 15 tracks question difficulty, rest are noise
    acts, meta = {}, {}
    for q in range(n_questions):
        q_difficulty = rng.normal(0, 1)  # between-question signal
        q_acc = 0.3 + 0.4 * (q % 3 == 0)  # some easy, some hard
        for s in range(n_attempts):
            pid = f"q{q}_s{s}"
            ok = rng.random() < q_acc
            vec = rng.normal(0, 0.1, d_model).astype(np.float32)
            # Neuron 15: tracks question difficulty
            vec[15] += q_difficulty * 0.5
            # Neuron 7: tracks within-question correctness
            vec[7] += (0.3 if ok else -0.3)
            # Neuron 20: tracks both
            vec[20] += q_difficulty * 0.3 + (0.2 if ok else -0.2)
            acts[pid] = vec
            meta[pid] = {"ok": ok, "qid": f"q{q}"}

    print("\n--- Within-question gap (top 10) ---")
    gaps = within_question_neuron_scores(acts, meta, metric="gap")
    top_within = np.argsort(np.abs(gaps))[::-1][:10]
    for i, idx in enumerate(top_within):
        print(f"  {i+1}. neuron {idx:>4}  gap = {gaps[idx]:+.4f}")

    print("\n--- Between-question correlation (top 10) ---")
    corrs = between_question_neuron_scores(acts, meta)
    top_between = np.argsort(np.abs(corrs))[::-1][:10]
    for i, idx in enumerate(top_between):
        print(f"  {i+1}. neuron {idx:>4}  corr = {corrs[idx]:+.4f}")

    # Overlap check
    within_set = set(top_within[:5])
    between_set = set(top_between[:5])
    overlap = within_set & between_set
    print(f"\nTop-5 overlap: {overlap if overlap else 'none'}")
    print(f"Expected: neuron 7 in within-Q top, neuron 15 in between-Q top, "
          f"neuron 20 in both")

    return gaps, corrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act-dir", default=None,
                    help="capture directory with meta.jsonl and .npz files")
    ap.add_argument("--layer", type=int, default=28,
                    help="hidden-state layer index to analyze")
    ap.add_argument("--top", type=int, default=50,
                    help="number of top neurons to report")
    ap.add_argument("--metric", choices=("gap", "auroc"), default="gap",
                    help="within-question scoring metric")
    ap.add_argument("--dry-run", action="store_true",
                    help="run on synthetic data to test the pipeline")
    ap.add_argument("--out", default=None,
                    help="save results as .npz")
    args = ap.parse_args()

    if args.dry_run:
        dry_run()
        return

    if args.act_dir is None:
        ap.error("--act-dir is required (or use --dry-run)")

    act_dir = pathlib.Path(args.act_dir)
    print(f"Loading activations from {act_dir}, layer {args.layer}")
    acts, meta = load_activations(act_dir, args.layer)
    print(f"Loaded {len(acts)} attempts")

    print(f"\n--- Within-question {args.metric} (top {args.top}) ---")
    within_scores = within_question_neuron_scores(acts, meta, metric=args.metric)
    top_within = np.argsort(np.abs(within_scores))[::-1][:args.top]
    for i, idx in enumerate(top_within[:20]):
        print(f"  {i+1}. neuron {idx:>5}  {args.metric} = {within_scores[idx]:+.4f}")

    print(f"\n--- Between-question correlation (top {args.top}) ---")
    between_scores = between_question_neuron_scores(acts, meta)
    top_between = np.argsort(np.abs(between_scores))[::-1][:args.top]
    for i, idx in enumerate(top_between[:20]):
        print(f"  {i+1}. neuron {idx:>5}  corr = {between_scores[idx]:+.4f}")

    # Overlap analysis
    for k in [10, 20, 50]:
        k_use = min(k, args.top)
        w_set = set(top_within[:k_use])
        b_set = set(top_between[:k_use])
        overlap = len(w_set & b_set)
        print(f"Top-{k_use} overlap: {overlap}/{k_use} "
              f"({100*overlap/k_use:.0f}%, "
              f"chance = {100*k_use/within_scores.shape[0]:.1f}%)")

    if args.out:
        np.savez(args.out,
                 within_scores=within_scores,
                 between_scores=between_scores,
                 top_within=top_within,
                 top_between=top_between,
                 layer=args.layer,
                 n_attempts=len(acts))
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
