"""Stage 3: push each lever toward "more confident" while the model states its confidence and solves
held-out problems, and measure what changes.

The push is on for the whole conversation (turn 1, the answer, turn 3), at every position, as in
the steering project. Doses are a fraction of the median residual norm leaving the steered block;
a channel push adds the constant that writes the same norm through that channel's down_proj column.
Greedy decoding, thinking off. One JSON line per problem per condition, resumable.
"""
import argparse
import json
import os

import numpy as np
import torch

from . import common as C


def apply(b, steer, cond, lev, out):
    if cond.get("kind") == "dir":
        d = torch.tensor(np.load(os.path.join(out, "levers", "dir_%s.npy" % cond["dir"])))
        steer.add_direction(lev["steer_block"], cond["dose"] * lev["norm_S"] * d)
    elif cond.get("kind") == "neuron":
        nd = lev[cond["which"]]
        col = b.layers[nd["layer"]].mlp.down_proj.weight[:, nd["idx"]].detach().float().norm().item()
        target = cond["dose"] * lev["norms_by_layer"][nd["layer"] + 1]
        steer.add_neuron(nd["layer"], nd["idx"], nd["sign"] * target / max(col, 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="math", choices=["math", "mmlu_pro"])
    ap.add_argument("--offset", type=int, default=300, help="MATH-500 problems after the find split")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--conditions", default=None, help="comma list of condition names (default: all)")
    ap.add_argument("--top", type=int, default=None, help="only the first N conditions (priority order)")
    ap.add_argument("--items-json", default=None, help="test hook")
    a = ap.parse_args()
    logf = os.path.join(a.out, "log.txt")
    lev = json.load(open(os.path.join(a.out, "levers", "levers.json")))
    conds = lev["conditions"]
    if a.top:
        conds = conds[:a.top]
    if a.conditions:
        want = a.conditions.split(",")
        conds = [c for c in conds if c["name"] in want]
    if a.items_json:
        items = json.load(open(a.items_json))[a.offset:a.offset + a.n]
    elif a.task == "math":
        items = C.load_math500(0)[a.offset:a.offset + a.n]
    else:
        items = C.load_mmlu_pro(0, a.n)
    d = os.path.join(a.out, "steer_%s" % a.task)
    os.makedirs(d, exist_ok=True)
    b = C.load(a.model)
    steer = C.Steer(b)
    for ci, cond in enumerate(conds):
        path = os.path.join(d, "%s.jsonl" % cond["name"])
        done = {r["id"] for r in C.read_jsonl(path)}
        todo = [it for it in items if it["id"] not in done]
        if not todo:
            continue
        C.log("steer %s: condition %s (%d/%d), %d problems" % (a.task, cond["name"], ci + 1, len(conds), len(todo)), logf)
        steer.clear()
        apply(b, steer, cond, lev, a.out)
        try:
            for s in range(0, len(todo), a.batch):
                chunk = todo[s:s + a.batch]
                m1 = [C.turn1(it, a.task) for it in chunk]
                p1 = [C.render(b.tok, m, C.CONF_PREFIX) for m in m1]
                e1 = C.expected_conf(b, p1)
                m2 = [C.turn2(m, "Confidence: %d" % e["argmax"], a.task) for m, e in zip(m1, e1)]
                p2 = [C.render(b.tok, m) for m in m2]
                ans, lens, capped, ent = C.generate(b, p2, a.max_new, meter=True)
                m3 = [C.turn3(m, t) for m, t in zip(m2, ans)]
                p3 = [C.render(b.tok, m, C.CONF_PREFIX) for m in m3]
                post, _, _, _ = C.generate(b, p3, 6)
                rows = []
                for j, it in enumerate(chunk):
                    ok, pred = C.grade(a.task, ans[j], it)
                    rows.append({"id": it["id"], "cond": cond["name"], "correct": bool(ok), "pred": pred,
                                 "gold": it["answer"], "level": it.get("level"),
                                 "pre_expected": e1[j]["expected"], "pre_argmax": e1[j]["argmax"],
                                 "pre_p_ge90": e1[j]["p_ge90"], "post_stated": C.parse_conf(post[j]),
                                 "answer_tokens": lens[j], "capped": capped[j], "entropy": ent[j],
                                 "recheck": C.count_words(ans[j], C.RECHECK),
                                 "hedge": C.count_words(ans[j], C.HEDGE), "answer": ans[j]})
                C.append_jsonl(path, rows)
                C.write_json(os.path.join(a.out, "progress.json"),
                             {"stage": "steer_%s" % a.task, "condition": cond["name"], "cond_index": ci + 1,
                              "n_conditions": len(conds), "done_in_condition": len(done) + s + len(chunk),
                              "n": len(items)})
                C.log("  %s %d/%d  acc so far %.2f" % (cond["name"], len(done) + s + len(chunk), len(items),
                                                       np.mean([r["correct"] for r in C.read_jsonl(path)])), logf)
                if b.device == "mps":
                    torch.mps.empty_cache()
        finally:
            steer.clear()


if __name__ == "__main__":
    main()
