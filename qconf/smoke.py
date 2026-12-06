"""Stage 0: load the model, show the rendered prompt, solve two problems, and time generation, so a
broken setup fails in the first minutes instead of overnight."""
import argparse
import os
import time

from . import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--items-json", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = os.path.join(a.out, "log.txt")
    if a.items_json:
        import json
        items = json.load(open(a.items_json))
    else:
        items = C.load_math500(0)
    b = C.load(a.model)
    C.log("smoke: %s on %s, %d layers, hidden %d, %d channels/layer, eos %s"
          % (a.model, b.device, b.n_layers, b.hidden, b.inter, b.eos_ids), logf)
    m1 = C.turn1(items[0])
    p1 = C.render(b.tok, m1, C.CONF_PREFIX)
    C.log("rendered turn 1 (tail): %r" % p1[-260:], logf)
    e = C.expected_conf(b, [p1])[0]
    C.log("expected stated confidence on problem 1: %.1f (argmax %d)" % (e["expected"], e["argmax"]), logf)
    p2 = [C.render(b.tok, C.turn2(C.turn1(it), "Confidence: %d" % e["argmax"])) for it in items[:a.batch]]
    t = time.time()
    ans, lens, capped, _ = C.generate(b, p2, 512)
    dt = time.time() - t
    rate = sum(lens) / dt
    C.log("batch of %d, cap 512: %d tokens in %.0f s = %.0f tokens/s; capped %d" % (len(p2), sum(lens), dt, rate, sum(capped)), logf)
    ok = [C.grade("math", x, it)[0] for x, it in zip(ans, items)]
    C.log("smoke accuracy (cap 512) %d/%d; first answer ends: %r" % (sum(ok), len(ok), ans[0][-200:]), logf)
    # rough budget: capture 600 answers + 12 conditions x 200 answers, ~500 tokens each
    est_h = (600 + 12 * 200) * 500 / max(rate, 1e-6) / 3600 * 1.4
    C.write_json(os.path.join(a.out, "smoke.json"), {"tokens_per_s": rate, "est_hours_total": est_h,
                                                      "smoke_acc": sum(ok) / len(ok)})
    C.log("rough time for the whole run: %.1f hours" % est_h, logf)


if __name__ == "__main__":
    main()
