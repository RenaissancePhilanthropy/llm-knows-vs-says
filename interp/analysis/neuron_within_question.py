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


LAYER_ID_KEY = {"post_dtoken": "layer_ids", "post_mlp": "mlp_layer_ids"}


def load_activations(act_dir: pathlib.Path, layer: int, key: str = "post_dtoken"):
    """Load per-attempt activations at the confidence decision token.

    key = "post_dtoken": residual stream (capture_qa.py), one value per residual dimension.
    key = "post_mlp":    MLP neurons (capture_mlp_neurons.py), one value per native neuron.
    `layer` is a hidden-state index; its row is found through the saved layer-id array,
    so it works whatever subset of layers was captured.

    Returns:
        acts:  dict[pid] -> 1D array [n_units]
        meta:  dict[pid] -> {"ok": bool, "qid": str}
    """
    meta_path = act_dir / "meta.jsonl"
    recs = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]

    acts, meta = {}, {}
    row = None
    for r in recs:
        pid = r["pid"]
        npz_path = act_dir / f"{pid}.npz"
        if not npz_path.exists():
            continue
        try:
            z = np.load(npz_path)
        except (EOFError, OSError, ValueError):
            continue
        if key not in z:
            continue
        if row is None:
            ids = list(z[LAYER_ID_KEY[key]]) if LAYER_ID_KEY[key] in z else None
            if ids is None:
                row = layer                  # old files without ids: assume all layers saved
            elif layer in ids:
                row = ids.index(layer)
            else:
                raise SystemExit(f"layer {layer} not captured; available: {ids}")
        acts[pid] = z[key][row].astype(np.float32)
        meta[pid] = {"ok": bool(r["grade"]["ok"]), "qid": qid(pid)}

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
        # Per-neuron within-question gap, in units of the neuron's own within-question spread
        # (an effect size). Raw gaps would rank neurons by their scale, and MLP neuron scales
        # differ by orders of magnitude.
        gaps = np.zeros(d_model, dtype=np.float64)
        resid = []
        for q, pids in mixed.items():
            vecs = np.stack([acts[pid] for pid, _ in pids])
            oks = np.array([ok for _, ok in pids])
            gaps += vecs[oks].mean(0) - vecs[~oks].mean(0)
            resid.append(vecs - vecs.mean(0))
        gaps /= len(mixed)
        sd = np.concatenate(resid).std(0) + 1e-6
        return gaps / sd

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


def _corr_cols(X, y):
    """Pearson correlation of every column of X [n, d] with y [n]; 0 where X is constant."""
    Xc = X - X.mean(0)
    yc = y - y.mean()
    den = np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12
    return (Xc * yc[:, None]).sum(0) / den


def between_question_neuron_scores(acts, meta, min_questions=4):
    """Score each neuron on question difficulty, with correctness held fixed.

    A plain correlation of question-mean activation with question accuracy also rewards a
    pure per-attempt neuron: questions with more right attempts have higher means simply
    because they have more right attempts. So the means are taken within one outcome:
    the mean over a question's RIGHT attempts is correlated with its accuracy, the same for
    its WRONG attempts, and the two correlations are averaged (each weighted by its number
    of questions). A neuron that only tracks "this attempt went wrong" scores about zero;
    one that tracks "this question is hard" scores high.

    Returns: array of shape [n_units] with the per-neuron correlation.
    """
    by_q = defaultdict(list)
    for pid, m in meta.items():
        by_q[m["qid"]].append((pid, m["ok"]))

    parts, weights = [], []
    for outcome in (True, False):
        means, accs = [], []
        for pids in by_q.values():
            sel = [acts[pid] for pid, ok in pids if ok == outcome]
            if sel:
                means.append(np.mean(sel, axis=0))
                accs.append(np.mean([ok for _, ok in pids]))
        if len(means) >= min_questions and len(set(accs)) > 1:
            parts.append(_corr_cols(np.stack(means), np.array(accs, dtype=np.float64)))
            weights.append(len(means))
    if not parts:
        raise ValueError("too few questions to score difficulty")
    return np.average(np.stack(parts), axis=0, weights=weights)


def dry_run():
    """Generate synthetic data to test the pipeline."""
    print("=== DRY RUN (synthetic data) ===")
    rng = np.random.default_rng(42)
    d_model = 64
    n_questions = 30
    n_attempts = 5

    # Plant signal: neuron 7 tracks within-question correctness,
    # neuron 15 tracks question difficulty, neuron 20 both, rest are noise
    acts, meta = {}, {}
    for q in range(n_questions):
        q_difficulty = rng.normal(0, 1)  # between-question signal (higher = easier)
        q_acc = 1 / (1 + np.exp(-1.5 * q_difficulty))  # easier questions are solved more often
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
                    help="hidden-state layer index to analyze (MLP: neurons of block layer-1)")
    ap.add_argument("--key", choices=tuple(LAYER_ID_KEY), default="post_dtoken",
                    help="post_dtoken = residual stream (capture_qa.py); "
                         "post_mlp = MLP neurons (capture_mlp_neurons.py)")
    ap.add_argument("--max-between", type=float, default=None,
                    help="|between-question corr| below which a top within-Q unit counts "
                         "as a per-attempt candidate (default: 2 robust SDs of all units' "
                         "difficulty scores, i.e. the noise level for this many questions)")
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
    print(f"Loading {args.key} from {act_dir}, layer {args.layer}")
    acts, meta = load_activations(act_dir, args.layer, key=args.key)
    print(f"Loaded {len(acts)} attempts")
    if not acts:
        raise SystemExit(f"no records with '{args.key}' in {act_dir}")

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

    # The candidates: strong within-question effect, weak difficulty tracking. With few
    # questions the difficulty correlation of a pure-noise unit already spreads widely
    # (sd ~0.17 at 25 questions), so by default the cutoff is set from that spread:
    # 2 robust SDs of all units' difficulty scores, i.e. "not distinguishable from noise".
    if args.max_between is None:
        b = between_scores[np.isfinite(between_scores)]
        thr = 2 * 1.4826 * np.median(np.abs(b - np.median(b)))
    else:
        thr = args.max_between
    pure = [i for i in top_within if abs(between_scores[i]) < thr]
    print(f"\n--- Per-attempt candidates: top within-Q with |between corr| < "
          f"{thr:.3f} ({len(pure)} of top {args.top}) ---")
    for i, idx in enumerate(pure[:20]):
        print(f"  {i+1}. neuron {idx:>5}  {args.metric} = {within_scores[idx]:+.4f}  "
              f"between = {between_scores[idx]:+.3f}")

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
                 key=args.key,
                 n_attempts=len(acts))
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
