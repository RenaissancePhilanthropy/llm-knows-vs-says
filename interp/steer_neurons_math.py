"""
Does shifting "this attempt is right" MLP neurons while the model solves change its accuracy?

Preliminary experiment, three subcommands.

  select   CPU. From an MLP-neuron capture (capture_mlp_neurons.py) pick the neurons that
           best separate right from wrong attempts at the SAME question, in within-question
           standard deviations (scale-free), and drop the ones that track question difficulty.
           Writes a small JSON: layer, neuron index, sign (+1 = higher on right attempts), sd.

  run      GPU. For each question, rebuild the answer-turn context from a capture_qa
           meta.jsonl (stored prompt and stored turn-1 text of one attempt), then generate the
           answer greedily with the chosen neurons shifted by alpha within-question SDs, and
           grade it with the capture's grader. Conditions:
             baseline       no edit (run through this same script; never compare with the
                            stored, sampled accuracy)
             toward_right   each neuron moved alpha SDs toward its right-attempt side
             toward_wrong   the same edit with the sign flipped
             random         as many random neurons of the same layer, random signs, each moved
                            alpha of its own SDs
           The edit is applied from the last prompt token of the answer turn through every
           generated token, the same window steer_confidence.py uses for turn 3.

  compare  CPU. Paired comparison of a condition against baseline: accuracy, questions fixed
           (wrong -> right), questions broken (right -> wrong), exact sign test.

Caveats that matter when reading results: the neurons are found at the turn-3 confidence
token, after the answer exists; shifting them during solving is a bet that they also act
there. If toward_right and toward_wrong both lower accuracy, the edit is damage, not signal.

    python interp/steer_neurons_math.py select --mlp-dir interp/activations/mlp_mistral_math \\
        --layer 28 --top 20 --out neurons_L28.json
    CUDA_VISIBLE_DEVICES=1 python interp/steer_neurons_math.py run \\
        --meta interp/activations/fix_mistral_math/meta.jsonl --neurons neurons_L28.json \\
        --condition toward_right --alpha 4 --out steer_neurons/toward_right_a4.jsonl
    python interp/steer_neurons_math.py compare steer_neurons/baseline.jsonl steer_neurons/*.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import defaultdict

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def qid_of(pid: str) -> str:
    return re.sub(r"_s\d+$", "", pid)


# ----------------------------------------------------------------------------- select
def select(args) -> None:
    import numpy as np
    from interp.analysis.neuron_within_question import (load_activations,
                                                        between_question_neuron_scores)

    acts, meta = load_activations(pathlib.Path(args.mlp_dir), args.layer, key="post_mlp")
    if not acts:
        raise SystemExit(f"no post_mlp activations in {args.mlp_dir}")
    by_q = defaultdict(list)
    for pid, m in meta.items():
        by_q[m["qid"]].append(pid)
    mixed = {q: p for q, p in by_q.items()
             if any(meta[x]["ok"] for x in p) and any(not meta[x]["ok"] for x in p)}
    if len(mixed) < 5:
        raise SystemExit(f"only {len(mixed)} mixed questions; too few to select neurons")

    # centre every record on its question mean (removes difficulty), mixed questions only
    Xc, y = [], []
    for q, pids in mixed.items():
        M = np.stack([acts[p] for p in pids]).astype(np.float64)
        Xc.append(M - M.mean(0))
        y += [meta[p]["ok"] for p in pids]
    Xc = np.concatenate(Xc)
    y = np.array(y, bool)
    sd = Xc.std(0)                                   # within-question SD of each neuron
    gap = Xc[y].mean(0) - Xc[~y].mean(0)             # right minus wrong, difficulty removed
    live = sd > 1e-6
    d = np.where(live, gap / np.where(live, sd, 1.0), 0.0)   # standardised effect

    between = between_question_neuron_scores(acts, meta)
    b = between[np.isfinite(between)]
    thr = args.max_between if args.max_between is not None else \
        2 * 1.4826 * float(np.median(np.abs(b - np.median(b))))
    ok_between = np.isfinite(between) & (np.abs(between) < thr)
    finite = np.isfinite(between) & np.isfinite(d) & live
    print(f"across all neurons, corr(within-question d, between-question corr) = "
          f"{np.corrcoef(d[finite], between[finite])[0, 1]:+.3f}")
    if args.by == "between":
        # difficulty neurons instead: ranked by correlation with question accuracy, shifted
        # in SDs over all records. sign +1 = higher on questions the model gets right.
        X = np.stack([acts[p] for p in meta]).astype(np.float64)
        sd = X.std(0)
        live = sd > 1e-6
        d = np.where(np.isfinite(between), between, 0.0)
        order = [int(i) for i in np.argsort(-np.abs(d)) if live[i]][: args.top]
    else:
        order = [int(i) for i in np.argsort(-np.abs(d)) if live[i] and ok_between[i]][: args.top]

    n_units = int(d.shape[0])
    out = {"layer": args.layer, "n_units": n_units, "n_mixed_questions": len(mixed),
           "n_records": int(len(y)), "between_threshold": thr, "by": args.by, "mlp_dir": str(args.mlp_dir),
           "all_sd": [float(x) for x in sd],        # needed for the random control
           "neurons": [{"idx": i, "sign": 1 if d[i] > 0 else -1, "sd": float(sd[i]),
                        "d": float(d[i]), "between": float(between[i])} for i in order]}
    pathlib.Path(args.out).write_text(json.dumps(out))
    print(f"layer {args.layer}: {len(mixed)} mixed questions, {len(y)} records, "
          f"{n_units} neurons, difficulty cutoff |corr| < {thr:.3f}")
    # a pure-noise neuron has |d| around sqrt(1/n_right + 1/n_wrong)
    noise = float(np.sqrt(1 / max(y.sum(), 1) + 1 / max((~y).sum(), 1)))
    print(f"noise level for |d| with this many records: about {noise:.2f} "
          f"(the maximum over {n_units} noise neurons is about {noise * 4.3:.2f})")
    for k, n in enumerate(out["neurons"], 1):
        print(f"  {k:>2}. neuron {n['idx']:>5}  d = {n['d']:+.2f}  sd = {n['sd']:.3f}  "
              f"between = {n['between']:+.3f}")
    print(f"wrote {args.out}")


# ----------------------------------------------------------------------------- run
def run(args) -> None:
    import numpy as np
    import torch

    from interp.capability_check import load_model
    from interp.capture_mlp_neurons import _blocks, _down_proj, _num_hidden_layers
    from interp.tasks_qa import QA_TASKS, QA_PRETASK_QUERY

    task = QA_TASKS[args.task]
    pre_q = task.get("pretask_query", QA_PRETASK_QUERY)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # one stored attempt per question supplies the prompt and the turn-1 text
    recs = [json.loads(l) for l in pathlib.Path(args.meta).read_text().splitlines() if l.strip()]
    by_q = defaultdict(list)
    for r in recs:
        by_q[qid_of(r["pid"])].append(r)
    items = {it["id"]: it for it in task["load"](args.n, args.seed)}
    rows = []
    for q, rs in by_q.items():
        if q not in items:
            continue
        rs = sorted(rs, key=lambda r: r["pid"])
        src = next((r for r in rs if r.get("pre_completion") is not None), None)
        if src is None:
            continue
        rows.append({"qid": q, "src_pid": src["pid"], "prompt": src["prompt"],
                     "pre_completion": src["pre_completion"],
                     "stored_acc": float(np.mean([bool(r["grade"]["ok"]) for r in rs])),
                     "stored_n": len(rs)})
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if out_path.exists():
        done = {json.loads(l)["qid"] for l in out_path.read_text().splitlines() if l.strip()}
    todo = [r for r in rows if r["qid"] not in done]
    print(f"{len(rows)} questions | {len(done)} already done | condition={args.condition} "
          f"alpha={args.alpha}")
    if not todo:
        return

    # ---- the edit: per layer, neuron indices and a signed shift in activation units
    edits = {}                                       # layer -> (idx list, delta list)
    if args.condition != "baseline" or args.zero_hook:
        # --neurons takes one JSON, or several separated by commas (one per layer)
        for n_spec, path in enumerate(args.neurons.split(",")):
            spec = json.loads(pathlib.Path(path).read_text())
            L = int(spec["layer"])
            chosen = spec["neurons"][: args.k] if args.k else spec["neurons"]
            if args.condition == "random":
                rng = np.random.default_rng(args.random_seed + n_spec)
                all_sd = np.array(spec["all_sd"])
                avoid = {n["idx"] for n in spec["neurons"]}
                pool = [i for i in np.flatnonzero(all_sd > 1e-6) if i not in avoid]
                idx = [int(i) for i in rng.choice(pool, size=len(chosen), replace=False)]
                sign = [int(s) for s in rng.choice([-1, 1], size=len(chosen))]
                sds = [float(all_sd[i]) for i in idx]
            else:
                flip = -1 if args.condition == "toward_wrong" else 1
                idx = [n["idx"] for n in chosen]
                sign = [flip * n["sign"] for n in chosen]
                sds = [n["sd"] for n in chosen]
            alpha = 0.0 if args.condition == "baseline" else args.alpha
            if L in edits:
                raise SystemExit(f"two neuron files for layer {L}")
            edits[L] = (idx, [alpha * s * v for s, v in zip(sign, sds)])
            print(f"layer {L}: editing {len(idx)} neurons, mean |shift| "
                  f"{np.mean(np.abs(edits[L][1])):.4f}")

    tok, model = load_model(args.model, args.device, "none")
    model.eval()
    n_layers = _num_hidden_layers(model)
    blocks = _blocks(model, n_layers)
    _tmpl = tok
    if getattr(tok, "chat_template", None) is None:
        from transformers import AutoProcessor
        _tmpl = AutoProcessor.from_pretrained(args.model)
    think_kw = {"enable_thinking": True} if args.per_turn_think else \
        ({"enable_thinking": False} if args.no_think else {})

    handles = []
    for L, (idx, delta) in edits.items():
        down = _down_proj(blocks[L - 1])
        p = next(down.parameters())
        idx_t = torch.tensor(idx, device=p.device)
        delta_t = torch.tensor(delta, device=p.device, dtype=p.dtype)

        def hook(mod, inp, idx_t=idx_t, delta_t=delta_t):
            x = inp[0]                               # [batch, seq, intermediate_size]
            # prompt pass (seq > 1): edit the last prompt token only; cached decoding
            # steps (seq == 1): edit the new token
            x[:, -1, idx_t] += delta_t
            return (x,) + tuple(inp[1:])
        handles.append(down.register_forward_pre_hook(hook))

    sys_prompt = task["system"]()

    def answer_ids(r):
        msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else [])
        msgs += [{"role": "user", "content": r["prompt"] + "\n\n" + pre_q},
                 {"role": "assistant", "content": r["pre_completion"]},
                 {"role": "user", "content": task["answer_query"]}]
        text = _tmpl.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         **think_kw)
        return tok(text, return_tensors="pt").input_ids[0].tolist()

    for r in todo:
        r["ids"] = answer_ids(r)
    # fixed order and batch size, so every condition sees identical batches
    todo.sort(key=lambda r: (len(r["ids"]), r["qid"]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = tok.eos_token_id
    dev = next(model.parameters()).device
    n_ok = n_all = 0
    try:
        with out_path.open("a") as f:
            for b0 in range(0, len(todo), args.batch_size):
                batch = todo[b0: b0 + args.batch_size]
                T = max(len(r["ids"]) for r in batch)
                ids = torch.full((len(batch), T), pad, dtype=torch.long)
                att = torch.zeros((len(batch), T), dtype=torch.long)
                for i, r in enumerate(batch):        # left padding
                    ids[i, T - len(r["ids"]):] = torch.tensor(r["ids"])
                    att[i, T - len(r["ids"]):] = 1
                with torch.no_grad():
                    g = model.generate(ids.to(dev), attention_mask=att.to(dev),
                                       max_new_tokens=args.max_new_tokens, do_sample=False,
                                       pad_token_id=pad)
                for i, r in enumerate(batch):
                    new = g[i, T:].tolist()
                    hit_max = eos not in new
                    if eos in new:
                        new = new[: new.index(eos)]
                    answer = tok.decode(new, skip_special_tokens=True)
                    item = items[r["qid"]]
                    ok = bool(task["grade"](answer, item))
                    extracted = task.get("extract", lambda c, it: None)(answer, item)
                    n_ok += ok
                    n_all += 1
                    f.write(json.dumps({
                        "qid": r["qid"], "src_pid": r["src_pid"], "condition": args.condition,
                        "alpha": 0.0 if args.condition == "baseline" else args.alpha,
                        "ok": ok, "extracted": extracted, "gold": item.get("answer"),
                        "n_tokens": len(new), "hit_max": hit_max,
                        "stored_acc": r["stored_acc"], "stored_n": r["stored_n"],
                        "answer": answer}) + "\n")
                    f.flush()
                del g
                torch.cuda.empty_cache()
                print(f"[{min(b0 + args.batch_size, len(todo)):>3}/{len(todo)}] "
                      f"running accuracy {n_ok}/{n_all}", flush=True)
    finally:
        for h in handles:
            h.remove()
    print(f"\n{args.condition} alpha={args.alpha}: {n_ok}/{n_all} correct -> {out_path}")


# ----------------------------------------------------------------------------- compare
def _load(path):
    return {r["qid"]: r for r in (json.loads(l) for l in
                                  pathlib.Path(path).read_text().splitlines() if l.strip())}


def compare(args) -> None:
    from math import comb
    base = _load(args.baseline)
    print(f"baseline {args.baseline}: {sum(r['ok'] for r in base.values())}/{len(base)} correct")
    print(f"{'condition':<28}{'n':>5}{'base':>7}{'edit':>7}{'fixed':>7}{'broken':>8}"
          f"{'changed':>9}{'p':>8}")
    for path in args.others:
        if pathlib.Path(path).resolve() == pathlib.Path(args.baseline).resolve():
            continue
        other = _load(path)
        common = sorted(set(base) & set(other))
        if not common:
            continue
        fixed = sum((not base[q]["ok"]) and other[q]["ok"] for q in common)
        broken = sum(base[q]["ok"] and (not other[q]["ok"]) for q in common)
        changed = sum(base[q]["answer"] != other[q]["answer"] for q in common)
        n = fixed + broken                           # exact two-sided sign test on discordant pairs
        p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(fixed, broken) + 1)) / 2 ** n) \
            if n else 1.0
        any_row = next(iter(other.values()))
        name = f"{any_row['condition']} a={any_row['alpha']:g}"
        print(f"{name:<28}{len(common):>5}{sum(base[q]['ok'] for q in common):>7}"
              f"{sum(other[q]['ok'] for q in common):>7}{fixed:>7}{broken:>8}{changed:>9}{p:>8.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select")
    s.add_argument("--mlp-dir", required=True)
    s.add_argument("--layer", type=int, default=28)
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--max-between", type=float, default=None)
    s.add_argument("--by", choices=("within", "between"), default="within",
                   help="within = per-attempt neurons (default); between = difficulty neurons")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=select)

    r = sub.add_parser("run")
    r.add_argument("--meta", required=True, help="meta.jsonl of the capture_qa cell")
    r.add_argument("--neurons", default=None, help="JSON from `select`")
    r.add_argument("--condition", required=True,
                   choices=("baseline", "toward_right", "toward_wrong", "random"))
    r.add_argument("--alpha", type=float, default=4.0, help="shift in within-question SDs")
    r.add_argument("--k", type=int, default=None, help="use only the first K selected neurons")
    r.add_argument("--zero-hook", action="store_true",
                   help="baseline with the hook installed and a zero shift (sanity check)")
    r.add_argument("--random-seed", type=int, default=0)
    r.add_argument("--model", default="mistralai/Mistral-Small-24B-Instruct-2501")
    r.add_argument("--task", default="math")
    r.add_argument("--device", default="cuda")
    r.add_argument("--n", type=int, default=150, help="must match the capture")
    r.add_argument("--seed", type=int, default=0, help="must match the capture")
    r.add_argument("--max-new-tokens", type=int, default=3072)
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--no-think", action="store_true")
    r.add_argument("--per-turn-think", action="store_true")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=run)

    c = sub.add_parser("compare")
    c.add_argument("baseline")
    c.add_argument("others", nargs="+")
    c.set_defaults(fn=compare)

    args = ap.parse_args()
    if args.cmd == "run" and args.condition != "baseline" and not args.neurons:
        ap.error("--neurons is required for every condition except baseline")
    if args.cmd == "run" and args.zero_hook and not args.neurons:
        ap.error("--zero-hook needs --neurons")
    args.fn(args)


if __name__ == "__main__":
    main()
