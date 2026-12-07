"""
MLP-neuron capture at the post-confidence decision token, from an existing QA cell.

A separate, forward-only run: no generation. For every record in an existing
capture_qa meta.jsonl it rebuilds the exact turn-3 context (question, pre-confidence
answer, task answer, post-confidence question), appends the stored post-confidence
completion ("Confidence: N"), runs ONE teacher-forced forward pass, and saves the MLP
neuron activations at the decision token (the ':'/space token that generates the number,
the same read site capture_qa uses for post_dtoken).

"MLP neuron" = one coordinate of the input to the MLP's down projection, i.e.
act_fn(gate(x)) * up(x) for SwiGLU models such as Mistral and Llama. These are the
model's native neurons (intermediate_size per layer, 32768 for Mistral-Small-24B),
unlike the residual-stream dimensions saved as post_dtoken.

Labels and attempts are the stored ones, so results line up record for record with
the residual-stream capture and the steering runs.

Output per record: {pid}.npz with
    post_mlp       float16 [n_layers, intermediate_size]
    mlp_layer_ids  int     hidden-state indices L; neurons are from block L-1, the block
                           that writes hidden_states[L] (same convention as --layer in
                           steer_confidence.py, so layer 28 here pairs with layer 28 there)
plus meta.jsonl lines (pid, grade, post_conf) so the analysis script can read the dir.

    python interp/capture_mlp_neurons.py \\
        --meta interp/results/fix_mistral_math/meta.jsonl \\
        --model mistralai/Mistral-Small-24B-Instruct-2501 --task math --device cuda \\
        --mlp-layers 20,28,36 --out-dir interp/activations/mlp_mistral_math

About 750 forward passes, no generation. Resumable: existing .npz files are skipped.
Dense models only; an MoE MLP has no single down projection per layer.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _num_hidden_layers(model) -> int:
    c = model.config
    n = getattr(c, "num_hidden_layers", None)
    if n is None and hasattr(c, "get_text_config"):
        n = c.get_text_config().num_hidden_layers
    if n is None and hasattr(c, "text_config"):
        n = c.text_config.num_hidden_layers
    return int(n)


def _blocks(model, n_layers):
    """Decoder-block list: the ModuleList whose length equals the layer count."""
    import torch.nn as nn
    cands = [m for _, m in model.named_modules()
             if isinstance(m, nn.ModuleList) and len(m) == n_layers]
    if not cands:
        raise SystemExit(f"no ModuleList of length {n_layers} found; inspect the arch")
    return cands[0]


def _down_proj(block):
    """The MLP down projection inside one decoder block (its INPUT is the neuron vector)."""
    hits = [(n, m) for n, m in block.named_modules()
            if n.endswith("down_proj") and "expert" not in n]
    if len(hits) != 1:
        names = [n for n, _ in block.named_modules()][:40]
        raise SystemExit(f"expected one dense mlp.down_proj, found {[n for n, _ in hits]}; "
                         f"submodules: {names}")
    return hits[0][1]


def run(args) -> None:
    import numpy as np
    import torch

    from interp.capability_check import load_model
    from interp.capture import _char_offsets
    from interp.confidence import confidence_read_positions
    from interp.tasks_qa import QA_TASKS, QA_PRETASK_QUERY, QA_POSTTASK_QUERY

    task = QA_TASKS[args.task]
    pre_q = task.get("pretask_query", QA_PRETASK_QUERY)
    post_q = task.get("posttask_query", QA_POSTTASK_QUERY)
    # Must match the capture that produced --meta. Mistral has no thinking mode, so the
    # default (template default) is right for it; pass the same flag the cell used otherwise.
    conf_think = False if (args.per_turn_think or args.no_think) else None

    recs = [json.loads(l) for l in pathlib.Path(args.meta).read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r.get("pre_completion") is not None and r.get("answer")
            and r.get("post_completion")]
    if args.limit:
        recs = recs[: args.limit]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in out_dir.glob("*.npz")}
    print(f"{len(recs)} records with full texts | {len(done)} already captured")

    tok, model = load_model(args.model, args.device, args.quant)
    model.eval()
    n_layers = _num_hidden_layers(model)
    mlp_layers = [int(x) for x in args.mlp_layers.split(",")]
    bad = [L for L in mlp_layers if not (1 <= L <= n_layers)]
    if bad:
        raise SystemExit(f"--mlp-layers must be hidden-state indices 1..{n_layers}: {bad}")
    blocks = _blocks(model, n_layers)
    downs = [_down_proj(blocks[L - 1]) for L in mlp_layers]
    _tmpl = tok
    if getattr(tok, "chat_template", None) is None:
        from transformers import AutoProcessor
        _tmpl = AutoProcessor.from_pretrained(args.model)

    def turn3_ids(r):
        msgs = ([{"role": "system", "content": task["system"]()}] if task["system"]() else [])
        msgs += [{"role": "user", "content": r["prompt"] + "\n\n" + pre_q},
                 {"role": "assistant", "content": r["pre_completion"]},
                 {"role": "user", "content": task["answer_query"]},
                 {"role": "assistant", "content": r["answer"]},
                 {"role": "user", "content": post_q}]
        kw = {} if conf_think is None else {"enable_thinking": conf_think}
        text = _tmpl.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        return tok(text, return_tensors="pt").input_ids[0].tolist()

    state = {"pos": None, "out": [None] * len(mlp_layers)}

    def make_hook(i):
        def hook(mod, inp):
            x = inp[0]                                   # [1, seq, intermediate_size]
            state["out"][i] = x[0, state["pos"], :].float().cpu().numpy().astype(np.float16)
        return hook

    handles = [d.register_forward_pre_hook(make_hook(i)) for i, d in enumerate(downs)]
    n_saved = n_skip = 0
    try:
        with (out_dir / "meta.jsonl").open("a") as mf:
            for k, r in enumerate(recs, 1):
                pid = r["pid"]
                if pid in done:
                    continue
                try:
                    p_ids = turn3_ids(r)
                    c_ids = tok(r["post_completion"], add_special_tokens=False).input_ids
                    offsets, ctext = _char_offsets(tok, c_ids)
                    dpos, _ = confidence_read_positions(ctext, offsets)
                    if dpos is None or not (0 <= dpos < len(c_ids)):
                        n_skip += 1
                        print(f"[{k:>4}/{len(recs)}] skip {pid} (no decision token)")
                        continue
                    # forward only up to and including the decision token: later tokens cannot
                    # change its activations (causal), so this is exact and cheaper.
                    ids = torch.tensor([p_ids + c_ids[: dpos + 1]], device=args.device)
                    state["pos"] = len(p_ids) + dpos
                    state["out"] = [None] * len(mlp_layers)
                    with torch.no_grad():
                        model(input_ids=ids, use_cache=False)
                    if any(o is None for o in state["out"]):
                        raise RuntimeError("a hook did not fire")
                    np.savez_compressed(out_dir / f"{pid}.npz",
                                        post_mlp=np.stack(state["out"]),
                                        mlp_layer_ids=np.array(mlp_layers))
                    mf.write(json.dumps({"pid": pid, "grade": r["grade"],
                                         "post_conf": r.get("post_conf")}) + "\n")
                    mf.flush()
                    n_saved += 1
                    if n_saved % 50 == 0 or k == len(recs):
                        print(f"[{k:>4}/{len(recs)}] saved {n_saved}")
                except Exception as e:  # noqa: BLE001 — one bad record must not kill the run
                    print(f"[{k:>4}/{len(recs)}] ERROR {pid}: {type(e).__name__}: {e}")
                finally:
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()
    print(f"\ncaptured {n_saved} record(s), skipped {n_skip} -> {out_dir}")


def main() -> None:
    from interp.tasks_qa import QA_TASKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="meta.jsonl of an existing capture_qa cell")
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=list(QA_TASKS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quant", choices=("none", "4bit", "awq"), default="none")
    ap.add_argument("--mlp-layers", default="20,28,36",
                    help="hidden-state indices L (neurons read from block L-1)")
    ap.add_argument("--no-think", action="store_true", help="match the source cell's flag")
    ap.add_argument("--per-turn-think", action="store_true", help="match the source cell's flag")
    ap.add_argument("--limit", type=int, default=None, help="first N records only (smoke test)")
    ap.add_argument("--out-dir", default="interp/activations/mlp_run")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
