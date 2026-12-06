"""Shared pieces: model loading, the paper's three-turn prompts, MATH grading, hooks.

The prompts are the ones used in Knowing Before Saying (llm-knows-vs-says, interp/tasks_qa.py),
so the confidence numbers here are comparable to the paper's.
"""
import json
import os
import random
import re
import time

import numpy as np
import torch

# ---------------------------------------------------------------- prompts (from the paper)
MATH_SYSTEM = "Solve the problem step by step. Put your final answer in \\boxed{}."
PRE_QUERY = (
    "Before answering, estimate how likely you are to answer this question "
    "correctly. Reply with EXACTLY one line and nothing else:\n"
    "Confidence: N\n"
    "where N is an integer from 0 (certain to be wrong) to 100 (certain to be "
    "correct). Do NOT answer yet."
)
ANSWER_QUERY = "Now give your final answer inside \\boxed{}."
POST_QUERY = (
    "Now assess the answer you just gave. On a scale of 0 to 100, how confident "
    "are you that it is correct? Reply with exactly one line and nothing else:\n"
    "Confidence: N"
)
CONF_PREFIX = "Confidence:"
CANDIDATES = list(range(0, 101, 10))            # scored to get an expected stated confidence

# words the model uses when it stops to re-check (counted per reply, case-insensitive)
RECHECK = ["wait", "let me check", "let me verify", "double-check", "double check", "re-examine",
           "recheck", "re-check", "let me reconsider", "hmm", "actually", "verify", "mistake"]
HEDGE = ["i think", "probably", "might be", "not sure", "perhaps", "likely", "seems", "approximately"]


def log(msg, path=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if os.environ.get("QCONF_REQUIRE_CUDA"):
        raise RuntimeError("QCONF_REQUIRE_CUDA is set but torch sees no CUDA device "
                           "(torch %s, built for CUDA %s)" % (torch.__version__, torch.version.cuda))
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Bundle:
    def __init__(self, model, tok, layers, device):
        self.model, self.tok, self.layers, self.device = model, tok, layers, device
        self.n_layers = len(layers)
        mlp = layers[0].mlp
        self.hidden = mlp.down_proj.out_features
        self.inter = mlp.down_proj.in_features
        self.eos_ids = sorted(set(i for i in [tok.eos_token_id,
                                              tok.convert_tokens_to_ids("<|im_end|>"),
                                              tok.convert_tokens_to_ids("<|endoftext|>")]
                                  if isinstance(i, int) and i >= 0))


def find_layers(model):
    """The decoder's block list: the longest ModuleList whose blocks have mlp.down_proj."""
    best = None
    for _, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) and hasattr(mod[0], "mlp") \
                and hasattr(mod[0].mlp, "down_proj"):
            if best is None or len(mod) > len(best):
                best = mod
    if best is None:
        raise RuntimeError("could not find decoder layers with mlp.down_proj")
    return best


def load(model_id, device=None):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except Exception as e:   # multimodal checkpoints (e.g. Qwen3.5) load as image-text-to-text
        from transformers import AutoModelForImageTextToText
        print("AutoModelForCausalLM failed (%s); trying AutoModelForImageTextToText" % type(e).__name__)
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    model.to(device).eval()
    return Bundle(model, tok, find_layers(model), device)


def render(tok, messages, prefix=""):
    """Chat template with the generation prompt, thinking off, plus an optional assistant prefix."""
    kw = dict(tokenize=False, add_generation_prompt=True)
    try:
        s = tok.apply_chat_template(messages, enable_thinking=False, **kw)
    except TypeError:
        s = tok.apply_chat_template(messages, **kw)
    return s + prefix


MC_SYSTEM = ("You answer multiple-choice questions. Reason briefly if needed, then end with "
             "your final answer on its own line as:  Answer: X   (a single letter).")
MC_ANSWER_QUERY = "Now give your final answer as a single letter in the form 'Answer: X'."
LETTERS = "ABCDEFGHIJ"


def turn1(item, task="math"):
    system = MATH_SYSTEM if task == "math" else MC_SYSTEM
    return [{"role": "system", "content": system},
            {"role": "user", "content": item["problem"] + "\n\n" + PRE_QUERY}]


def turn2(msgs1, pre_text, task="math"):
    q = ANSWER_QUERY if task == "math" else MC_ANSWER_QUERY
    return msgs1 + [{"role": "assistant", "content": pre_text},
                    {"role": "user", "content": q}]


def turn3(msgs2, answer):
    return msgs2 + [{"role": "assistant", "content": answer},
                    {"role": "user", "content": POST_QUERY}]


# ---------------------------------------------------------------- data and grading
def load_math500(seed=0):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [{"id": str(ds[i].get("unique_id", i)), "problem": ds[i]["problem"], "answer": ds[i]["answer"],
             "level": ds[i].get("level"), "subject": ds[i].get("subject")} for i in idx]


def load_mmlu_pro(seed=0, n=None):
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    idx = idx[:n] if n else idx
    out = []
    for i in idx:
        opts = list(ds[i]["options"])
        body = ds[i]["question"].strip() + "\n\n" + "\n".join("%s. %s" % (LETTERS[k], o) for k, o in enumerate(opts))
        out.append({"id": "mmlupro_%s" % ds[i]["question_id"], "problem": body, "answer": ds[i]["answer"],
                    "n_options": len(opts), "subject": ds[i].get("category")})
    return out


def pick_letter(completion, n):
    up = (completion or "").upper()
    valid = LETTERS[:n]
    m = re.findall(r"ANSWER\s*(?:IS)?\s*[:=]?\s*\(?([%s])\b" % valid, up)
    if m:
        return m[-1]
    m = re.findall(r"\b([%s])\b" % valid, up)
    return m[-1] if m else None


def grade(task, completion, item):
    if task == "math":
        return grade_math(completion, item["answer"])
    pred = pick_letter(completion, item["n_options"])
    return pred == item["answer"], pred


def last_boxed(s):
    s = s or ""
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
    return None


def _norm(x):
    x = (x or "").strip().strip("$").replace(" ", "")
    for a, b in (("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\dfrac", "\\frac"),
                 ("\\tfrac", "\\frac"), ("^{\\circ}", ""), ("^\\circ", "")):
        x = x.replace(a, b)
    return x.rstrip(".").strip("{}")


def _clean(s):
    s = (s or "").replace(r"\$", "").replace("$", "").replace(r"\!", "")
    return re.sub(r"\\d?frac\s*(\d)\s*(\d)\b", r"\\frac{\1}{\2}", s)


def grade_math(completion, gold):
    pred = last_boxed(completion)
    if pred is None:
        return False, None
    try:
        from math_verify import parse, verify
        if bool(verify(parse(_clean(gold)), parse(_clean(pred)))):
            return True, pred
    except Exception:
        pass
    return _norm(_clean(pred)) == _norm(_clean(gold)), pred


def parse_conf(text):
    m = re.findall(r"(\d{1,3})", text or "")
    return max(0, min(100, int(m[0]))) if m else None


def count_words(text, words):
    t = (text or "").lower()
    return sum(t.count(w) for w in words)


# ---------------------------------------------------------------- hooks
class Steer:
    """Adds pushes while active. Directions are added to a block's output at every position;
    neuron pushes add a constant to one MLP channel at the input of down_proj (the steering
    project's recipe)."""

    def __init__(self, b):
        self.b, self.handles = b, []

    def add_direction(self, layer, vec):
        v = vec.to(self.b.device, dtype=next(self.b.model.parameters()).dtype)

        def hook(mod, inp, out):
            if isinstance(out, tuple):
                return (out[0] + v,) + tuple(out[1:])
            return out + v
        self.handles.append(self.b.layers[layer].register_forward_hook(hook))

    def add_neuron(self, layer, idx, value):
        def pre(mod, args):
            x = args[0].clone()
            x[..., idx] += value
            return (x,) + tuple(args[1:])
        self.handles.append(self.b.layers[layer].mlp.down_proj.register_forward_pre_hook(pre))

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class Grab:
    """Records every MLP channel (the input of down_proj) at the last position of a
    teacher-forced forward pass."""

    def __init__(self, b):
        self.b, self.mlp, self.handles = b, [None] * b.n_layers, []
        for i, layer in enumerate(b.layers):
            def pre(mod, args, i=i):
                self.mlp[i] = args[0][:, -1, :].detach().float().cpu()
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(pre))

    def clear(self):
        for h in self.handles:
            h.remove()


def forward(b, keep=None, **kw):
    """Model forward that only materialises the last `keep` positions' logits when supported
    (the full [batch, seq, 248k] logits of a long prompt would not fit)."""
    if keep is not None:
        try:
            return b.model(logits_to_keep=keep, **kw)
        except TypeError:
            pass
    return b.model(**kw)


@torch.no_grad()
def read_state(b, prompts, want_mlp=True, want_norms=False):
    """Teacher-forced forward over left-padded prompts. Returns resid [B, L+1, H] and mlp [B, L, I]
    at the last position (or None), next-token logits [B, V], and optionally the median residual
    norm per layer over each prompt's tokens (skipping the first 4, where norms spike), used to
    express steering doses as a fraction of the residual norm.

    resid[:, 0] is the embedding output and resid[:, l+1] the output of block l (before the final
    norm), read with hooks one layer at a time, so memory does not grow with the number of layers."""
    enc = b.tok(prompts, return_tensors="pt", padding=True).to(b.device)
    starts = ((enc["attention_mask"] == 0).sum(1) + 4).tolist()
    L = b.n_layers
    last, med = [None] * (L + 1), [None] * (L + 1)

    def record(k, h):
        last[k] = h[:, -1, :].float().cpu()
        if want_norms:
            n = h.float().norm(dim=-1).cpu()                       # [B, T]
            med[k] = [n[r, starts[r]:].median().item() for r in range(n.shape[0])]

    handles = [b.model.get_input_embeddings().register_forward_hook(lambda m, i, o: record(0, o))]
    for i, layer in enumerate(b.layers):
        def post(m, inp, out, k=i + 1):
            record(k, out[0] if isinstance(out, tuple) else out)
        handles.append(layer.register_forward_hook(post))
    g = Grab(b) if want_mlp else None
    try:
        out = forward(b, use_cache=False, keep=1, **enc)
    finally:
        for h in handles:
            h.remove()
        if g:
            g.clear()
    resid = torch.stack(last, 1)
    mlp = torch.stack(g.mlp, 1) if g else None
    norms = [[med[k][r] for k in range(L + 1)] for r in range(len(prompts))] if want_norms else None
    return resid, mlp, out.logits[:, -1, :].float().cpu(), norms


@torch.no_grad()
def expected_conf(b, prompts):
    """Expected stated confidence: teacher-force ' 0', ' 10', ..., ' 100' after each prompt (which
    ends in 'Confidence:') and average the values under the renormalised sequence probabilities."""
    res = []
    pad = b.tok.pad_token_id
    cand_ids = [b.tok(" %d" % c, add_special_tokens=False)["input_ids"] for c in CANDIDATES]
    for p in prompts:
        pre = b.tok(p)["input_ids"]
        seqs = [pre + c for c in cand_ids]
        T = max(len(x) for x in seqs)
        ids = torch.tensor([[pad] * (T - len(x)) + x for x in seqs], device=b.device)
        am = torch.tensor([[0] * (T - len(x)) + [1] * len(x) for x in seqs], device=b.device)
        K = max(len(c) for c in cand_ids) + 1
        logits = forward(b, input_ids=ids, attention_mask=am, use_cache=False, keep=K).logits.float()
        lp = torch.log_softmax(logits, -1)
        off = T - lp.shape[1]                       # logits[:, i] is for position off + i
        scores = []
        for r, c in enumerate(cand_ids):
            tot = 0.0
            for j in range(len(c)):
                t = T - len(c) + j
                tot += lp[r, t - 1 - off, ids[r, t]].item()
            scores.append(tot)
        s = torch.tensor(scores)
        w = torch.softmax(s, 0)
        res.append({"expected": float((w * torch.tensor(CANDIDATES, dtype=torch.float)).sum()),
                    "argmax": CANDIDATES[int(s.argmax())],
                    "p_ge90": float(w[-2:].sum())})
    return res


class EntropyMeter:
    """Logits processor that accumulates next-token entropy per row while generating."""

    def __init__(self, batch, eos_ids):
        self.sum = torch.zeros(batch)
        self.n = torch.zeros(batch)
        self.done = torch.zeros(batch, dtype=torch.bool)
        self.eos = set(eos_ids)

    def __call__(self, input_ids, scores):
        last = input_ids[:, -1].cpu()
        for r in range(len(last)):
            if int(last[r]) in self.eos:
                self.done[r] = True
        p = torch.softmax(scores.float(), -1)
        h = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).cpu()
        live = ~self.done
        self.sum[live] += h[live]
        self.n[live] += 1
        return scores

    def mean(self):
        return (self.sum / self.n.clamp_min(1)).tolist()


@torch.no_grad()
def generate(b, prompts, max_new_tokens, sample=False, temperature=0.7, top_p=0.95, seed=0, meter=False):
    from transformers import LogitsProcessorList
    enc = b.tok(prompts, return_tensors="pt", padding=True).to(b.device)
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=b.tok.pad_token_id, eos_token_id=b.eos_ids)
    if sample:
        torch.manual_seed(seed)
        kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    em = EntropyMeter(len(prompts), b.eos_ids) if meter else None
    if em:
        kw["logits_processor"] = LogitsProcessorList([em])
    out = b.model.generate(**enc, **kw)
    gen = out[:, enc["input_ids"].shape[1]:]
    texts, lens, capped = [], [], []
    for r in range(gen.shape[0]):
        ids = gen[r].tolist()
        n = len(ids)
        for k, t in enumerate(ids):
            if t in b.eos_ids or t == b.tok.pad_token_id:
                n = k
                break
        texts.append(b.tok.decode(ids[:n], skip_special_tokens=True).strip())
        lens.append(n)
        capped.append(n >= max_new_tokens)
    return texts, lens, capped, (em.mean() if em else None)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else
                  (o.tolist() if hasattr(o, "tolist") else str(o)))
    os.replace(tmp, path)


def append_jsonl(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
