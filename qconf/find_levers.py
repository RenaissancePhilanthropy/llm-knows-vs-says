"""Stage 2: find candidate confidence levers in the captured states, and map the activation structure.

Levers (pushed toward "more confident"; the main direction is also pushed the other way, at -0.20
and -0.35, the "less confident" arm added by Mei on 2026-12-06):
  stated   direction: mean state when the expected stated pre-confidence is in its top third minus
           the bottom third (turn-1 read, block S). "What feeling confident looks like."
  succ     direction: right minus wrong attempts at the turn-1 read (the model's prospective sense
           that it will succeed, before it has written anything).
  corr     direction: right minus wrong at the turn-3 read (the paper's correctness direction).
  neuron   the single MLP channel whose turn-1 activation tracks stated pre-confidence best
           (Spearman), pushed in the direction that raises it.
  n751     Qwen3.5-4B only: L18:751, the next-token-entropy dial from the steering project.
Controls: a random direction and a random channel at the same dose.

Structure (written to structure.json): per-layer probe AUROC for correctness at both reads and
for stated confidence; cosines between the three directions at every layer; single-channel AUROC
distribution and a top-k channel probe; the tokens each direction promotes through the unembedding;
a 2-D PCA of the turn-3 states.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import common as C

# channels that top every contrast hunt on Qwen3.5-4B because of register, not content
# (steering project, lesson 5); excluded from the confidence-neuron pick on that model
REGISTER_CONFOUNDS = {(19, 4988), (26, 1241), (18, 3063), (30, 3828)}


def load_capture(out):
    d = os.path.join(out, "capture")
    meta = C.read_jsonl(os.path.join(d, "meta.jsonl"))
    shards = {}
    for f in sorted(glob.glob(os.path.join(d, "shard_*.npz"))):
        shards[int(os.path.basename(f)[6:10])] = np.load(f)
    arr = {k: [] for k in ("pre_resid", "pre_mlp", "post_resid", "post_mlp", "norms")}
    for r in meta:
        z = shards[r["shard"]]
        for k in arr:
            arr[k].append(z[k][r["row"]])
    return meta, {k: np.stack(v).astype(np.float32) for k, v in arr.items()}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-8)


def col_auroc(X, y):
    """AUROC of every column of X for binary y (ties averaged), vectorised."""
    R = rankdata(X, axis=0)
    npos, nneg = y.sum(), (~y).sum()
    return (R[y].sum(0) - npos * (npos + 1) / 2) / (npos * nneg)


def col_spearman(X, z):
    R = rankdata(X, axis=0)
    rz = rankdata(z)
    R = R - R.mean(0)
    rz = rz - rz.mean()
    return (R * rz[:, None]).sum(0) / (np.sqrt((R ** 2).sum(0) * (rz ** 2).sum()) + 1e-12)


def cv_probe_auroc(X, y, groups, seed=0):
    k = min(5, len(set(groups)))
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(k).split(X, y, groups):
        m = make_pipeline(StandardScaler(), PCA(min(50, len(tr) - 1, X.shape[1]), random_state=seed),
                          LogisticRegression(max_iter=2000))
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def cv_ridge_spearman(X, z, groups, seed=0):
    k = min(5, len(set(groups)))
    oof = np.zeros(len(z))
    for tr, te in GroupKFold(k).split(X, z, groups):
        m = make_pipeline(StandardScaler(), PCA(min(50, len(tr) - 1, X.shape[1]), random_state=seed), Ridge(10.0))
        m.fit(X[tr], z[tr])
        oof[te] = m.predict(X[te])
    return float(spearmanr(oof, z).correlation)


def topk_channel_probe(M, y, groups, ks=(1, 4, 16, 64, 256, 1024)):
    """Out-of-fold AUROC of a logistic probe on the k channels with the most extreme single-channel
    AUROC, chosen inside each training fold (no leakage)."""
    k_f = min(5, len(set(groups)))
    res = {}
    for k in ks:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(k_f).split(M, y, groups):
            a = col_auroc(M[tr], y[tr])
            top = np.argsort(-np.abs(a - 0.5))[:k]
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
            m.fit(M[tr][:, top], y[tr])
            oof[te] = m.predict_proba(M[te][:, top])[:, 1]
        res[str(k)] = float(roc_auc_score(y, oof))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=None, help="block whose output is steered (default: half depth)")
    ap.add_argument("--no-model", action="store_true", help="skip the unembedding and weight steps (tests)")
    a = ap.parse_args()
    logf = os.path.join(a.out, "log.txt")
    meta, A = load_capture(a.out)
    N = len(meta)
    L = A["pre_mlp"].shape[1]
    S = a.layer if a.layer is not None else L // 2
    y = np.array([r["correct"] for r in meta])
    e_pre = np.array([r["pre_expected"] for r in meta])
    groups = np.array([r["id"] for r in meta])
    C.log("find: %d attempts, %d right, %d wrong; pre-confidence mean %.1f sd %.1f; steer block %d"
          % (N, y.sum(), (~y).sum(), e_pre.mean(), e_pre.std(), S), logf)

    # ---------------- directions at block S (its output is hidden_states[S + 1])
    pre_S, post_S = A["pre_resid"][:, S + 1], A["post_resid"][:, S + 1]
    lo, hi = np.quantile(e_pre, [1 / 3, 2 / 3])
    stated_ok = e_pre.std() >= 2.0 and (e_pre >= hi).sum() >= 10 and (e_pre <= lo).sum() >= 10 and hi > lo
    dirs = {}
    if stated_ok:
        dirs["stated"] = unit(pre_S[e_pre >= hi].mean(0) - pre_S[e_pre <= lo].mean(0))
    dirs["succ"] = unit(pre_S[y].mean(0) - pre_S[~y].mean(0))
    dirs["corr"] = unit(post_S[y].mean(0) - post_S[~y].mean(0))
    rng = np.random.default_rng(1234)
    dirs["random"] = unit(rng.standard_normal(pre_S.shape[1])).astype(np.float32)
    norm_S = float(np.median(A["norms"][:, S + 1]))
    os.makedirs(os.path.join(a.out, "levers"), exist_ok=True)
    for k, v in dirs.items():
        np.save(os.path.join(a.out, "levers", "dir_%s.npy" % k), v.astype(np.float32))

    # ---------------- single channels at the turn-1 read
    is_q35_4b = "qwen3.5-4b" in a.model.lower()
    target = e_pre if stated_ok else y.astype(float)
    rho = np.stack([col_spearman(A["pre_mlp"][:, l], target) for l in range(L)])      # [L, I]
    rho_rank = rho.copy()
    if is_q35_4b:
        for (l, n) in REGISTER_CONFOUNDS:
            if l < L and n < rho.shape[1]:
                rho_rank[l, n] = 0.0
    rho_rank = np.nan_to_num(rho_rank)
    flat = np.argsort(-np.abs(rho_rank).ravel())[:20]
    top_conf = [{"layer": int(i // rho.shape[1]), "idx": int(i % rho.shape[1]), "rho": float(rho.ravel()[i])}
                for i in flat]
    auc_post = np.stack([col_auroc(A["post_mlp"][:, l], y) for l in range(L)])       # [L, I]
    flat2 = np.argsort(-np.abs(auc_post - 0.5).ravel())[:20]
    top_corr = [{"layer": int(i // auc_post.shape[1]), "idx": int(i % auc_post.shape[1]),
                 "auroc": float(auc_post.ravel()[i])} for i in flat2]
    neuron = dict(top_conf[0])
    neuron["sign"] = 1.0 if neuron["rho"] > 0 else -1.0
    neuron["tracks"] = "stated pre-confidence" if stated_ok else "correctness (pre-confidence had no spread)"
    acts = A["pre_mlp"][:, neuron["layer"], neuron["idx"]]
    neuron["natural"] = {"mean": float(acts.mean()), "sd": float(acts.std()), "min": float(acts.min()),
                         "max": float(acts.max())}
    rng2 = np.random.default_rng(99)
    rand_neuron = {"layer": neuron["layer"], "idx": int(rng2.integers(rho.shape[1])), "sign": 1.0}
    n751 = None
    if is_q35_4b and L == 32 and rho.shape[1] > 751:
        n751 = {"layer": 18, "idx": 751, "sign": 1.0, "rho_pre": float(rho[18, 751]),
                "auroc_post": float(auc_post[18, 751]),
                "note": "steering project: pushing L18:751 up lowers next-token entropy (3.08 -> 1.46 nats at +0.8)"}

    # ---------------- weights: channel write norms and what each direction promotes
    lens, col_norms = {}, {}
    if not a.no_model:
        b = C.load(a.model)
        W = b.model.get_output_embeddings().weight.detach().float().cpu()          # [V, H]
        for k, v in dirs.items():
            sc = W @ torch.tensor(v, dtype=torch.float32)
            top = torch.topk(sc, 15).indices.tolist()
            bot = torch.topk(-sc, 15).indices.tolist()
            lens[k] = {"promotes": [b.tok.decode([t]) for t in top], "suppresses": [b.tok.decode([t]) for t in bot]}
        for nm, nd in (("neuron", neuron), ("random_neuron", rand_neuron), ("n751", n751)):
            if nd:
                col = b.layers[nd["layer"]].mlp.down_proj.weight[:, nd["idx"]].detach().float().cpu()
                col_norms[nm] = float(col.norm())
        del b

    # ---------------- conditions for stage 3, in priority order
    main_dir = "stated" if stated_ok else "succ"
    conds = [{"name": "baseline"},
             {"name": "%s@0.20" % main_dir, "kind": "dir", "dir": main_dir, "dose": 0.20},
             {"name": "random_dir@0.20", "kind": "dir", "dir": "random", "dose": 0.20},
             {"name": "%s@0.35" % main_dir, "kind": "dir", "dir": main_dir, "dose": 0.35},
             {"name": "random_dir@0.35", "kind": "dir", "dir": "random", "dose": 0.35},
             {"name": "%s@-0.20" % main_dir, "kind": "dir", "dir": main_dir, "dose": -0.20},   # less confident
             {"name": "%s@0.10" % main_dir, "kind": "dir", "dir": main_dir, "dose": 0.10},
             {"name": "%s@-0.35" % main_dir, "kind": "dir", "dir": main_dir, "dose": -0.35}]
    for k in ("succ", "corr"):
        if k != main_dir:
            conds.append({"name": "%s@0.20" % k, "kind": "dir", "dir": k, "dose": 0.20})
    conds.append({"name": "neuron@0.20", "kind": "neuron", "which": "neuron", "dose": 0.20})
    if n751:
        conds.append({"name": "n751@0.20", "kind": "neuron", "which": "n751", "dose": 0.20})
    conds.append({"name": "random_neuron@0.20", "kind": "neuron", "which": "random_neuron", "dose": 0.20})
    bad = [k for k, v in dirs.items() if not np.all(np.isfinite(v))]   # e.g. no right (or no wrong) attempts
    if bad:
        C.log("levers: dropping conditions on undefined directions %s" % bad, logf)
        conds = [c for c in conds if c.get("dir") not in bad]
    norms_by_layer = np.median(A["norms"], 0).tolist()          # index l+1 = output of block l
    C.write_json(os.path.join(a.out, "levers", "levers.json"),
                 {"model": a.model, "steer_block": S, "norm_S": norm_S, "norms_by_layer": norms_by_layer,
                  "stated_ok": stated_ok, "pre_conf_tertiles": [float(lo), float(hi)],
                  "neuron": neuron, "random_neuron": rand_neuron, "n751": n751, "col_norms": col_norms,
                  "top_confidence_channels": top_conf, "top_correctness_channels": top_corr,
                  "conditions": conds})
    C.log("levers: main direction '%s'; confidence channel L%d:%d (rho %.2f); conditions %s"
          % (main_dir, neuron["layer"], neuron["idx"], neuron["rho"], [c["name"] for c in conds]), logf)

    # ---------------- structure
    per_layer = []
    for l in range(L + 1):
        row = {"layer": l,
               "auroc_pre": cv_probe_auroc(A["pre_resid"][:, l], y, groups),
               "auroc_post": cv_probe_auroc(A["post_resid"][:, l], y, groups)}
        if stated_ok:
            row["stated_rho_pre"] = cv_ridge_spearman(A["pre_resid"][:, l], e_pre, groups)
            ds = unit(A["pre_resid"][e_pre >= hi, l].mean(0) - A["pre_resid"][e_pre <= lo, l].mean(0))
        else:
            ds = None
        dsu = unit(A["pre_resid"][y, l].mean(0) - A["pre_resid"][~y, l].mean(0))
        dco = unit(A["post_resid"][y, l].mean(0) - A["post_resid"][~y, l].mean(0))
        row["cos_succ_corr"] = float(dsu @ dco)
        if ds is not None:
            row["cos_stated_succ"] = float(ds @ dsu)
            row["cos_stated_corr"] = float(ds @ dco)
        per_layer.append(row)
        if l % 4 == 0:
            C.log("structure layer %d: probe AUROC pre %.2f post %.2f" % (l, row["auroc_pre"], row["auroc_post"]), logf)
    best_post = int(np.argmax([r["auroc_post"] for r in per_layer]))
    Mpost = A["post_mlp"].reshape(N, -1)
    hist_edges = np.linspace(0, 1, 41)
    struct = {
        "n": N, "n_right": int(y.sum()), "n_wrong": int((~y).sum()),
        "pre_conf": {"mean": float(e_pre.mean()), "sd": float(e_pre.std()),
                     "auroc_for_correctness": float(roc_auc_score(y, e_pre)) if 0 < y.sum() < N else None},
        "post_stated": {"mean": float(np.nanmean([r["post_stated"] if r["post_stated"] is not None else np.nan
                                                  for r in meta]))},
        "per_layer": per_layer, "best_post_layer": best_post,
        "channel_auroc_hist": {"edges": hist_edges.tolist(),
                               "counts": np.histogram(auc_post.ravel(), hist_edges)[0].tolist()},
        "topk_channel_probe_post": topk_channel_probe(Mpost, y, groups),
        "full_probe_post_best": per_layer[best_post]["auroc_post"],
        "lens": lens,
    }
    for tag, l in (("steer_block", S + 1), ("seventy", int(round(0.7 * L)))):
        Z = PCA(2, random_state=0).fit_transform(StandardScaler().fit_transform(A["post_resid"][:, l]))
        struct["pca_post_%s" % tag] = {"layer": l, "xy": np.round(Z, 3).tolist(), "correct": y.tolist(),
                                       "pre_conf": np.round(e_pre, 1).tolist()}
    C.write_json(os.path.join(a.out, "structure.json"), struct)
    C.log("structure: best turn-3 probe layer %d (AUROC %.2f); top-k channel probe %s"
          % (best_post, per_layer[best_post]["auroc_post"], struct["topk_channel_probe_post"]), logf)


if __name__ == "__main__":
    main()
