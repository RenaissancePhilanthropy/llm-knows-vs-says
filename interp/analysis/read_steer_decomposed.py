"""Read steering JSON and decompose confidence into between-question and within-question components.

Usage:
    python read_steer_decomposed.py steer_ablation.json

For each condition, reports:
  - Pooled AUROC: overall stated-confidence vs correctness (same as read_steer_json.py)
  - Between-Q gap: avg confidence on easy questions minus avg on hard questions
  - Within-Q gap: for questions with mixed outcomes, avg confidence on right attempts
                   minus avg confidence on wrong attempts *within the same question*,
                   averaged across questions. Tie-free because it only uses mixed questions.
  - Within-Q AUROC: AUROC computed only on mixed questions, using within-question ranks
  - N_mixed: how many questions have both right and wrong attempts (denominator for within-Q)
"""

import json
import re
import sys
from collections import defaultdict


def qid(pid: str) -> str:
    """Strip attempt suffix (_s0, _s1, ...) to get the question id."""
    return re.sub(r"_s\d+$", "", pid)


def auroc(labels, scores):
    """Compute AUROC from parallel lists. Returns NaN if degenerate."""
    pairs = sorted(zip(scores, labels), reverse=True)
    tp = fp = 0
    tp_prev = fp_prev = 0
    auc = 0.0
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    prev_score = None
    for score, label in pairs:
        if score != prev_score and prev_score is not None:
            auc += (fp - fp_prev) * (tp + tp_prev) / 2
            tp_prev = tp
            fp_prev = fp
        if label:
            tp += 1
        else:
            fp += 1
        prev_score = score
    auc += (fp - fp_prev) * (tp + tp_prev) / 2
    return auc / (n_pos * n_neg)


def analyze_condition(records):
    """Compute pooled and decomposed metrics for one steering condition."""
    # Group by question, dropping records with no confidence
    by_q = defaultdict(list)
    for r in records:
        if r.get("conf") is not None:
            by_q[qid(r["pid"])].append(r)
    records = [r for r in records if r.get("conf") is not None]

    # --- Pooled AUROC ---
    pooled_auroc = auroc([r["ok"] for r in records], [r["conf"] for r in records])

    # --- Between-question metrics ---
    # For each question: average confidence and average correctness rate
    q_avg_conf = {}
    q_acc = {}
    for q, rs in by_q.items():
        q_avg_conf[q] = sum(r["conf"] for r in rs) / len(rs)
        q_acc[q] = sum(r["ok"] for r in rs) / len(rs)

    # Between-Q gap: mean conf for questions with acc >= 0.5 minus acc < 0.5
    easy_confs = [c for q, c in q_avg_conf.items() if q_acc[q] >= 0.5]
    hard_confs = [c for q, c in q_avg_conf.items() if q_acc[q] < 0.5]
    if easy_confs and hard_confs:
        between_gap = (sum(easy_confs) / len(easy_confs)) - (
            sum(hard_confs) / len(hard_confs)
        )
    else:
        between_gap = float("nan")

    # Between-Q AUROC: question-level, does avg confidence predict above/below median acc
    if not q_acc:
        return {
            "n": len(records), "n_mixed": 0,
            "pooled_auroc": float("nan"), "pooled_gap": float("nan"),
            "between_gap": float("nan"), "between_auroc": float("nan"),
            "within_gap": float("nan"), "within_auroc": float("nan"),
        }
    median_acc = sorted(q_acc.values())[len(q_acc) // 2]
    between_auroc = auroc(
        [q_acc[q] > median_acc for q in by_q],
        [q_avg_conf[q] for q in by_q],
    )

    # --- Within-question metrics ---
    # Only questions with both right and wrong attempts
    mixed_qs = {
        q: rs
        for q, rs in by_q.items()
        if any(r["ok"] for r in rs) and any(not r["ok"] for r in rs)
    }
    n_mixed = len(mixed_qs)

    if n_mixed > 0:
        # Within-Q gap: for each mixed question, mean(conf|ok) - mean(conf|fail)
        gaps = []
        for q, rs in mixed_qs.items():
            ok_confs = [r["conf"] for r in rs if r["ok"]]
            fail_confs = [r["conf"] for r in rs if not r["ok"]]
            gaps.append(
                sum(ok_confs) / len(ok_confs) - sum(fail_confs) / len(fail_confs)
            )
        within_gap = sum(gaps) / len(gaps)

        # Within-Q AUROC: pool all attempts from mixed questions only
        mixed_recs = [r for rs in mixed_qs.values() for r in rs]
        # Subtract question mean to remove between-question variance
        q_means = {
            q: sum(r["conf"] for r in rs) / len(rs) for q, rs in mixed_qs.items()
        }
        within_auroc = auroc(
            [r["ok"] for r in mixed_recs],
            [r["conf"] - q_means[qid(r["pid"])] for r in mixed_recs],
        )
    else:
        within_gap = float("nan")
        within_auroc = float("nan")

    # --- Pooled confidence gap (existing metric for comparison) ---
    ok_confs = [r["conf"] for r in records if r["ok"]]
    fail_confs = [r["conf"] for r in records if not r["ok"]]
    if ok_confs and fail_confs:
        pooled_gap = sum(ok_confs) / len(ok_confs) - sum(fail_confs) / len(fail_confs)
    else:
        pooled_gap = float("nan")

    return {
        "n": len(records),
        "n_mixed": n_mixed,
        "pooled_auroc": pooled_auroc,
        "pooled_gap": pooled_gap,
        "between_gap": between_gap,
        "between_auroc": between_auroc,
        "within_gap": within_gap,
        "within_auroc": within_auroc,
    }


def fmt(x, spec="{:.3f}"):
    if isinstance(x, float) and x != x:
        return "-"
    return spec.format(x)


def main():
    path = sys.argv[1]
    d = json.load(open(path))
    print(f"model: {d['model']} | layer: {d['layer_acts']} | n_eval: {d['n_eval']}")
    print(f"direction_from: {d.get('direction_from')}")
    print()

    # Collect per-condition records
    cond_records = defaultdict(list)
    for r in d["per_record"]:
        key = f"{r['dir']}@{r['coeff']}"
        cond_records[key].append(r)

    # Header
    cols = (
        "condition",
        "n",
        "mix",
        "pool_AUC",
        "pool_gap",
        "betw_gap",
        "betw_AUC",
        "with_gap",
        "with_AUC",
    )
    print(
        f"{cols[0]:18} {cols[1]:>4} {cols[2]:>4} "
        f"{cols[3]:>9} {cols[4]:>9} "
        f"{cols[5]:>9} {cols[6]:>9} "
        f"{cols[7]:>9} {cols[8]:>9}"
    )
    print("-" * 100)

    for cond in d["results"]:
        recs = cond_records[cond]
        if not recs:
            continue
        m = analyze_condition(recs)
        print(
            f"{cond:18} {m['n']:>4} {m['n_mixed']:>4} "
            f"{fmt(m['pooled_auroc']):>9} {fmt(m['pooled_gap'], '{:.1f}'):>9} "
            f"{fmt(m['between_gap'], '{:.1f}'):>9} {fmt(m['between_auroc']):>9} "
            f"{fmt(m['within_gap'], '{:.1f}'):>9} {fmt(m['within_auroc']):>9}"
        )


if __name__ == "__main__":
    main()
