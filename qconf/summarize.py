"""Stage 4: one summary per task. Accuracy and every other measure by condition, each compared with
the baseline on the same problems (paired bootstrap over problems, 2,000 resamples; exact McNemar
for accuracy)."""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import binomtest

from . import common as C

MEASURES = ["correct", "pre_expected", "pre_p_ge90", "post_stated", "answer_tokens", "capped", "recheck",
            "hedge", "entropy"]


def paired(base, other, key, rng, B=2000):
    ids = sorted(set(base) & set(other))
    pairs = [(base[i].get(key), other[i].get(key)) for i in ids]
    pairs = [(float(x), float(y)) for x, y in pairs if x is not None and y is not None]
    if not pairs:
        return None
    x, y = np.array(pairs).T
    diff = y - x
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)]
    return {"n": len(diff), "base": float(x.mean()), "cond": float(y.mean()), "diff": float(diff.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logf = os.path.join(a.out, "log.txt")
    summary = {}
    for d in sorted(glob.glob(os.path.join(a.out, "steer_*"))):
        task = os.path.basename(d)[6:]
        runs = {os.path.basename(f)[:-6]: {r["id"]: r for r in C.read_jsonl(f)}
                for f in glob.glob(os.path.join(d, "*.jsonl"))}
        if "baseline" not in runs:
            continue
        rng = np.random.default_rng(0)
        base = runs["baseline"]
        out = {}
        for name, rows in runs.items():
            res = {"n": len(rows)}
            for k in MEASURES:
                vals = [float(r[k]) for r in rows.values() if r.get(k) is not None]
                res[k] = float(np.mean(vals)) if vals else None
            if name != "baseline":
                res["vs_baseline"] = {k: paired(base, rows, k, rng) for k in MEASURES}
                ids = sorted(set(base) & set(rows))
                b01 = sum(1 for i in ids if not base[i]["correct"] and rows[i]["correct"])
                b10 = sum(1 for i in ids if base[i]["correct"] and not rows[i]["correct"])
                res["mcnemar"] = {"gained": b01, "lost": b10,
                                  "p": float(binomtest(b01, b01 + b10).pvalue) if b01 + b10 else 1.0}
            out[name] = res
        summary[task] = out
        C.log("summary %s:" % task, logf)
        for name, r in sorted(out.items(), key=lambda kv: kv[0] != "baseline"):
            line = "  %-22s n=%3d acc %.3f  pre-conf %5.1f  tokens %6.0f  recheck %.2f" % (
                name, r["n"], r["correct"] or 0, r["pre_expected"] or 0, r["answer_tokens"] or 0, r["recheck"] or 0)
            if "vs_baseline" in r and r["vs_baseline"]["correct"]:
                v = r["vs_baseline"]["correct"]
                line += "  d_acc %+.3f [%+.3f, %+.3f] McNemar p %.3f" % (v["diff"], v["ci"][0], v["ci"][1],
                                                                       r["mcnemar"]["p"])
            C.log(line, logf)
    C.write_json(os.path.join(a.out, "summary.json"), summary)


if __name__ == "__main__":
    main()
