"""Stage 1: the paper's three-turn protocol on the find split, recording the model's state at both
confidence reads.

For each attempt: turn 1 asks for a confidence before solving (read: the residual stream at every
layer and every MLP channel at the token after 'Confidence:', plus the expected stated confidence
over 0, 10, ..., 100); turn 2 asks for the answer (sampled, thinking off) and grades it; turn 3 asks
for a confidence after the answer (same read, plus the greedy stated number).

Writes <out>/capture/meta.jsonl (one row per attempt) and <out>/capture/shard_XXXX.npz.
"""
import argparse
import os

import numpy as np
import torch

from . import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-problems", type=int, default=300)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--items-json", default=None, help="test hook: items instead of MATH-500")
    a = ap.parse_args()

    d = os.path.join(a.out, "capture")
    os.makedirs(d, exist_ok=True)
    logf = os.path.join(a.out, "log.txt")
    meta_path = os.path.join(d, "meta.jsonl")
    done = {(r["id"], r["attempt"]) for r in C.read_jsonl(meta_path)}

    if a.items_json:
        import json
        items = json.load(open(a.items_json))[:a.n_problems]
    else:
        items = C.load_math500(a.seed)[:a.n_problems]          # problems 0..n-1 of the shuffle: find split
    todo = [(it, k) for k in range(a.attempts) for it in items if (it["id"], k) not in done]
    C.log("capture: %d attempts to do (%d done)" % (len(todo), len(done)), logf)
    if not todo:
        return

    b = C.load(a.model)
    C.log("model %s on %s: %d layers, hidden %d, %d MLP channels per layer"
          % (a.model, b.device, b.n_layers, b.hidden, b.inter), logf)
    shard = len([f for f in os.listdir(d) if f.startswith("shard_")])

    for s in range(0, len(todo), a.batch):
        chunk = todo[s:s + a.batch]
        m1 = [C.turn1(it) for it, _ in chunk]
        p1 = [C.render(b.tok, m, C.CONF_PREFIX) for m in m1]
        if s == 0:
            C.log("turn-1 prompt as rendered (tail): " + repr(p1[0][-300:]), logf)
        r1, mlp1, _, _ = C.read_state(b, p1)
        e1 = C.expected_conf(b, p1)
        pre_txt = ["Confidence: %d" % e["argmax"] for e in e1]
        m2 = [C.turn2(m, t) for m, t in zip(m1, pre_txt)]
        p2 = [C.render(b.tok, m) for m in m2]
        ans, lens, capped, _ = C.generate(b, p2, a.max_new, sample=True, seed=a.seed * 100003 + s)
        m3 = [C.turn3(m, t) for m, t in zip(m2, ans)]
        p3 = [C.render(b.tok, m, C.CONF_PREFIX) for m in m3]
        r3, mlp3, _, norms = C.read_state(b, p3, want_norms=True)
        post, _, _, _ = C.generate(b, p3, 6)
        rows = []
        for j, (it, k) in enumerate(chunk):
            ok, pred = C.grade("math", ans[j], it)
            rows.append({"id": it["id"], "attempt": k, "shard": shard, "row": j, "level": it.get("level"),
                         "subject": it.get("subject"), "gold": it["answer"], "pred": pred, "correct": bool(ok),
                         "pre_expected": e1[j]["expected"], "pre_argmax": e1[j]["argmax"],
                         "pre_p_ge90": e1[j]["p_ge90"], "post_stated": C.parse_conf(post[j]),
                         "answer_tokens": lens[j], "capped": capped[j],
                         "recheck": C.count_words(ans[j], C.RECHECK), "hedge": C.count_words(ans[j], C.HEDGE),
                         "answer": ans[j]})
        np.savez(os.path.join(d, "shard_%04d.npz" % shard),
                 pre_resid=r1.half().numpy(), pre_mlp=mlp1.half().numpy(),
                 post_resid=r3.half().numpy(), post_mlp=mlp3.half().numpy(),
                 norms=np.array(norms, dtype=np.float32))
        C.append_jsonl(meta_path, rows)
        shard += 1
        n_done = len(done) + s + len(chunk)
        acc = np.mean([r["correct"] for r in rows])
        C.write_json(os.path.join(a.out, "progress.json"),
                     {"stage": "capture", "done": n_done, "total": len(done) + len(todo)})
        C.log("capture %d/%d  batch acc %.2f  mean pre conf %.1f  mean tokens %.0f"
              % (n_done, len(done) + len(todo), acc, np.mean([r["pre_expected"] for r in rows]),
                 np.mean(lens)), logf)
        if b.device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
