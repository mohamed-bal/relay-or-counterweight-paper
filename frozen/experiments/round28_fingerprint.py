import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr

from round12_confirm import calibration, coupling_stats, make_teacher
from round13_mechanism import measure
from round26_unit_specific import ARMS, D_IN, N_SEEDS, WIDTH, train

PROTOCOL = "R28_protocol.md"
R26_RESULTS = os.path.join("results", "round26_unit_specific.json")
TOP_K = 4
N_FIT = 8000
N_EV = 8000
K_PLANT = 0.7
Q_MIN = 0.3


def forward(wt):
    W1, b1 = wt["W1"].astype(np.float64), wt["b1"].astype(np.float64)
    W2, b2 = wt["W2"].astype(np.float64), wt["b2"].astype(np.float64)
    a1, a2 = wt["a1"].astype(np.float64), wt["a2"].astype(np.float64)

    def h1(x):
        return np.tanh(x.astype(np.float64) @ W1.T + b1)

    def block(h):
        return np.tanh(h @ W2.T + b2) @ a2

    def grad(h):
        t = np.tanh(h @ W2.T + b2)
        return ((1 - t * t) * a2) @ W2

    def tangent_proj(h):
        J = (1 - h * h)[:, :, None] * W1[None]
        q, _ = np.linalg.qr(J)
        return np.einsum("nik,njk->nij", q, q)

    return h1, block, grad, tangent_proj, a1


def top_units(wt, s):
    g = np.random.default_rng(13400 + 300 + s)
    x_sel = g.normal(size=(4000, D_IN)).astype(np.float32)
    x_mu = g.normal(size=(8000, D_IN)).astype(np.float32)
    x_ev = g.normal(size=(8000, D_IN)).astype(np.float32)
    teacher = make_teacher()

    def h1f(x):
        return np.tanh(x @ wt["W1"].T + wt["b1"])

    def h2f(h):
        return np.tanh(h @ wt["W2"].T + wt["b2"])

    def outf(h, h2):
        return h @ wt["a1"] + wt["c1"] + h2 @ wt["a2"] + wt["c2"]

    hs = h1f(x_sel)
    ys = teacher(x_sel)
    ms = hs.mean(0)
    damage = []
    for i in range(WIDTH):
        ha = hs.copy()
        ha[:, i] = ms[i]
        damage.append(float(np.mean((outf(ha, h2f(ha)) - ys) ** 2)))
    top = [int(i) for i in np.argsort(damage)[::-1][:TOP_K]]
    mu = h1f(x_mu).mean(0)
    h = h1f(x_ev)
    h2 = h2f(h)
    y = outf(h, h2)
    rhos = []
    for i in top:
        ha = h.copy()
        ha[:, i] = mu[i]
        rhos.append(coupling_stats(outf(ha, h2) - y, outf(ha, h2f(ha)) - outf(ha, h2))["rho"])
    return top, float(np.mean(rhos))


def slope(r, d):
    dc = d - d.mean()
    v = float(np.mean(dc * dc))
    return float(np.mean(dc * (r - r.mean())) / v) if v > 0 else float("nan")


def fit_peer_map(hf, i):
    u = np.delete(hf, i, axis=1)
    mu_u, mu_t = u.mean(0), hf[:, i].mean()
    L, *_ = np.linalg.lstsq(u - mu_u, hf[:, i] - mu_t, rcond=None)
    return L, mu_u, mu_t


def unit_gains(h, g, a1, i, L, mu_u, mu_t):
    u = np.delete(h, i, axis=1)
    du = u - mu_u
    dm = du @ L
    pred = mu_t + dm
    r2 = 1 - float(np.sum((h[:, i] - pred) ** 2) / np.sum((h[:, i] - h[:, i].mean()) ** 2))
    a_peer = np.delete(a1, i)
    g_peer = np.delete(g, i, axis=1)
    d_P = a1[i] * dm
    r_own = g[:, i] * dm
    r_peer = np.einsum("nj,nj->n", g_peer, du)
    r_joint = r_own + r_peer
    d_joint = d_P + du @ a_peer
    lhat = L / np.linalg.norm(L)
    dk = du - np.outer(du @ lhat, lhat)
    nk = np.linalg.norm(dk, axis=1, keepdims=True)
    dk = np.where(nk > 0, dk * np.linalg.norm(du, axis=1, keepdims=True) / np.where(nk > 0, nk, 1), 0)
    r_ker = np.einsum("nj,nj->n", g_peer, dk)
    b_own = slope(r_own, d_P)
    b_joint = slope(r_joint, d_joint)
    q = (b_joint - b_own) / abs(b_own) if b_own < 0 else float("nan")
    return dict(unit=i, r2_ev=r2, b_own=b_own, b_joint=b_joint, D=b_joint - b_own, Q=q,
                own_P=b_own, peer_P=slope(r_peer, d_P), joint_P=slope(r_joint, d_P), ker_P=slope(r_ker, d_P))


def manifold_contrast(h, g, a1, tangent_proj):
    PT = tangent_proj(h)
    aT = PT @ a1
    aN = a1[None] - aT
    gT = np.einsum("nij,nj->ni", PT, g)
    gN = g - gT
    kN = -float(np.sum(aN * gN) / np.sum(aN * aN))
    kT = -float(np.sum(aT * gT) / np.sum(aT * aT))
    return kN, kT


def analyse_net(wt, s):
    h1, block, grad, tangent_proj, a1 = forward(wt)
    rng = np.random.default_rng(28000 + s)
    x_fit = rng.normal(size=(N_FIT, D_IN))
    x_ev = rng.normal(size=(N_EV, D_IN))
    hf, h = h1(x_fit), h1(x_ev)
    g = grad(h)
    top, S = top_units(wt, s)
    units = [unit_gains(h, g, a1, i, *fit_peer_map(hf, i)) for i in top]
    kN, kT = manifold_contrast(h, g, a1, tangent_proj)
    qs = [u["Q"] for u in units if not np.isnan(u["Q"])]
    return dict(S=S, units=units, n_own_neg=sum(u["b_own"] < 0 for u in units),
                r2_median=float(np.median([u["r2_ev"] for u in units])),
                Q=float(np.median(qs)) if qs else float("nan"),
                D=float(np.median([u["D"] for u in units])),
                own_P=float(np.median([u["own_P"] for u in units])),
                peer_P=float(np.median([u["peer_P"] for u in units])),
                joint_P=float(np.median([u["joint_P"] for u in units])),
                ker_P=float(np.median([u["ker_P"] for u in units])),
                kappa_N=kN, kappa_T=kT, C=kN - kT)


def count_verdict(n, lo=5, hi=8):
    return "SUPPORTED" if n >= hi else "NOT_SUPPORTED" if n <= lo else "INTERMEDIATE"


def analyse(out):
    nets = out["arms"]
    ind = nets["IND"]
    t = dict(median={a: {k: float(np.nanmedian([r[k] for r in rows])) for k in
                         ("S", "Q", "D", "own_P", "peer_P", "joint_P", "ker_P", "kappa_N", "kappa_T", "C", "r2_median")}
                     for a, rows in nets.items()},
             n_Q_ge_min={a: int(sum(r["Q"] >= Q_MIN for r in rows if not np.isnan(r["Q"]))) for a, rows in nets.items()},
             n_C_pos={a: int(sum(r["C"] > 0 for r in rows)) for a, rows in nets.items()},
             n_peer_P_pos={a: int(sum(r["peer_P"] > 0 for r in rows)) for a, rows in nets.items()},
             n_S_neg={a: int(sum(r["S"] < 0 for r in rows)) for a, rows in nets.items()})
    t["gate_fit"] = bool(np.median([r["r2_median"] for r in ind]) >= 0.5)
    if not (out["gate_replication"]["passed"] and t["gate_fit"]):
        t["H28_1"] = t["H28_2"] = t["H28_3"] = t["H28_4"] = "INCONCLUSIVE_GATE"
        return t
    t["H28_1"] = dict(n=t["n_Q_ge_min"]["IND"], verdict=count_verdict(t["n_Q_ge_min"]["IND"]))
    t["H28_2"] = dict(n=t["n_C_pos"]["IND"], verdict=count_verdict(t["n_C_pos"]["IND"]))
    allD = [r["D"] for rows in nets.values() for r in rows]
    allC = [r["C"] for rows in nets.values() for r in rows]
    sp = spearmanr(allD, allC)
    rho, p = float(sp.correlation), float(sp.pvalue)
    v = "SUPPORTED" if rho >= 0.5 and p < 0.01 else "NOT_SUPPORTED" if rho < 0.2 or p >= 0.05 else "INTERMEDIATE"
    t["H28_3"] = dict(spearman=rho, p=p, verdict=v)
    t["H28_4"] = dict(n=t["n_peer_P_pos"]["IND"], verdict=count_verdict(t["n_peer_P_pos"]["IND"]))
    return t


def planted_checks(wt, s):
    h1, block, grad, tangent_proj, a1 = forward(wt)
    rng = np.random.default_rng(28000 + s)
    hf = h1(rng.normal(size=(N_FIT, D_IN)))
    h = h1(rng.normal(size=(N_EV, D_IN)))
    i = int(np.argmax(np.abs(a1)))
    L, mu_u, mu_t = fit_peer_map(hf, i)
    anchor = np.zeros((len(h), WIDTH))
    anchor[:, i] = -K_PLANT * a1[i]
    anchor[:, np.arange(WIDTH) != i] = K_PLANT * a1[i] * L
    PT = tangent_proj(h)
    denoise = -K_PLANT * (a1[None] - PT @ a1)
    readers = dict(BLANKET=np.tile(-K_PLANT * a1, (len(h), 1)), RELAY=np.tile(K_PLANT * a1, (len(h), 1)),
                   ANCHOR=anchor, DENOISE=denoise)
    expect = dict(BLANKET=dict(b_own=-K_PLANT, b_joint=-K_PLANT, kN=K_PLANT, kT=K_PLANT),
                  RELAY=dict(b_own=K_PLANT, b_joint=K_PLANT, kN=-K_PLANT, kT=-K_PLANT),
                  ANCHOR=dict(b_own=-K_PLANT, b_joint=0.0, peer_P=K_PLANT, joint_P=0.0, Q=1.0),
                  DENOISE=dict(kN=K_PLANT, kT=0.0))
    ok = True
    for name, g in readers.items():
        u = unit_gains(h, g, a1, i, L, mu_u, mu_t)
        kN, kT = manifold_contrast(h, g, a1, tangent_proj)
        got = dict(u, kN=kN, kT=kT)
        good = all(abs(got[k] - v) < 1e-6 for k, v in expect[name].items())
        print(f"planted {name:8s} " + " ".join(f"{k}={got[k]:+.6f}" for k in expect[name]) + f" ok={good}")
        ok &= good
    dh = rng.normal(size=h.shape)
    eps = 1e-5
    fd = (block(h + eps * dh) - block(h - eps * dh)) / (2 * eps)
    an = np.einsum("nj,nj->n", grad(h), dh)
    rel = float(np.linalg.norm(fd - an) / np.linalg.norm(an))
    print(f"finite-difference gradient relative error {rel:.2e}")
    ok &= rel < 1e-6
    P = tangent_proj(h[:50])
    J = (1 - h[:50] ** 2)[:, :, None] * wt["W1"].astype(np.float64)[None]
    proj_ok = bool(np.allclose(P @ J, J, atol=1e-10) and np.allclose(P @ P, P, atol=1e-10))
    print(f"tangent projector idempotent and spans J: {proj_ok}")
    return ok and proj_ok


def selftest():
    ok = True
    cal, cal_ok = calibration()
    print("gate0 calibration", cal_ok)
    ok &= cal_ok
    wt = train("IND", 999, measure_fn=None)
    ok &= planted_checks(wt, 999)
    top, S = top_units(wt, 999)
    S_ref = measure(wt, make_teacher(), 300 + 999, "NONE")[0]
    same = abs(S - S_ref) < 1e-12
    print(f"top-unit S reproduces round13 measure: {same}")
    ok &= same
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def pilot():
    for arm in ("NONE", "IND"):
        wt = train(arm, 999, measure_fn=None)
        h1, *_ = forward(wt)
        rng = np.random.default_rng(28000 + 999)
        hf, h = h1(rng.normal(size=(N_FIT, D_IN))), h1(rng.normal(size=(N_EV, D_IN)))
        top, _ = top_units(wt, 999)
        r2 = []
        for i in top:
            L, mu_u, mu_t = fit_peer_map(hf, i)
            pred = mu_t + (np.delete(h, i, axis=1) - mu_u) @ L
            r2.append(1 - np.sum((h[:, i] - pred) ** 2) / np.sum((h[:, i] - h[:, i].mean()) ** 2))
        print(f"pilot seed 999 {arm}: top-unit peer-map R2 on evaluation split {np.round(r2, 3).tolist()}")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", default=os.path.join("results", "round28_fingerprint.json"))
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.pilot:
        pilot()
        return
    t0 = time.time()
    cal, ok = calibration()
    ref = json.load(open(R26_RESULTS))
    out = dict(protocol_sha256=sha(PROTOCOL), script_sha256=sha(__file__), r26_results_sha256=sha(R26_RESULTS),
               gate0=dict(passed=ok, values=cal), arms={})
    print("gate0", ok, flush=True)
    if not ok:
        json.dump(out, open(a.out, "w"), default=float, indent=1)
        return
    max_dS = 0.0
    for arm in ARMS:
        rows = []
        for s in range(N_SEEDS):
            wt = train(arm, s, measure_fn=None)
            r = dict(seed=s, **analyse_net(wt, s))
            max_dS = max(max_dS, abs(r["S"] - ref["arms"][arm][s]["S"]))
            rows.append(r)
        out["arms"][arm] = rows
        print(f"{arm:8s} done {time.time() - t0:.0f}s", flush=True)
    out["gate_replication"] = dict(max_abs_dS_vs_R26=max_dS, passed=bool(max_dS < 1e-9))
    out["tests"] = analyse(out)
    print(json.dumps(dict(gate_replication=out["gate_replication"], tests=out["tests"]), indent=1, default=float))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
