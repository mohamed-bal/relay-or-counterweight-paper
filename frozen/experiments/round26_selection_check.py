import json

import numpy as np

from round12_confirm import coupling_stats, make_teacher
from round13_mechanism import measure
from round26_unit_specific import ARMS, N_SEEDS, WIDTH, train


def per_unit(wt, s):
    teacher = make_teacher()
    g = np.random.default_rng(13400 + 300 + s)
    x_sel = g.normal(size=(4000, 8)).astype(np.float32)
    x_mu = g.normal(size=(8000, 8)).astype(np.float32)
    x_ev = g.normal(size=(8000, 8)).astype(np.float32)

    def h1f(x):
        return np.tanh(x @ wt["W1"].T + wt["b1"])

    def h2f(h):
        return np.tanh(h @ wt["W2"].T + wt["b2"])

    def outf(h, h2):
        return h @ wt["a1"] + wt["c1"] + h2 @ wt["a2"] + wt["c2"]

    hs = h1f(x_sel)
    ys = teacher(x_sel)
    ms = hs.mean(0)
    h2s = h2f(hs)
    full, frozen = [], []
    for i in range(WIDTH):
        ha = hs.copy()
        ha[:, i] = ms[i]
        full.append(float(np.mean((outf(ha, h2f(ha)) - ys) ** 2)))
        frozen.append(float(np.mean((outf(ha, h2s) - outf(hs, h2s)) ** 2)))
    mu = h1f(x_mu).mean(0)
    h = h1f(x_ev)
    h2 = h2f(h)
    y = outf(h, h2)
    rho = []
    for i in range(WIDTH):
        ha = h.copy()
        ha[:, i] = mu[i]
        rho.append(coupling_stats(outf(ha, h2) - y, outf(ha, h2f(ha)) - outf(ha, h2))["rho"])
    top_full = list(np.argsort(full)[::-1][:4])
    top_frozen = list(np.argsort(frozen)[::-1][:4])
    return dict(S_full=float(np.mean([rho[i] for i in top_full])),
                S_frozen=float(np.mean([rho[i] for i in top_frozen])),
                S_all_weighted=float(np.sum(np.array(rho) * np.array(frozen)) / np.sum(frozen)),
                overlap=len(set(top_full) & set(top_frozen)),
                S_measure=measure(wt, teacher, 300 + s, "NONE")[0])


out = {}
for arm in ARMS:
    rows = [per_unit(train(arm, s, measure_fn=None), s) for s in range(N_SEEDS)]
    out[arm] = rows
    f = lambda k: (float(np.median([r[k] for r in rows])), sum(r[k] < 0 for r in rows))
    print(f"{arm:8s} measure {f('S_measure')} | top4 by full damage {f('S_full')} | top4 by frozen damage {f('S_frozen')} | "
          f"all units weighted by frozen damage {f('S_all_weighted')} | overlap {np.mean([r['overlap'] for r in rows]):.2f}/4", flush=True)
json.dump(out, open("results/round26_selection_check.json", "w"), indent=1)
