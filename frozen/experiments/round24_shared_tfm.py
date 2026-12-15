import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu

from tfm_lab import H, HALF, T, V, Model, accuracy, batch, score_heads

torch.set_num_threads(2)

PROTOCOL = "R24_protocol.md"
ARMS = ("NONE", "DH_SHARED", "DH_SPLIT", "DH_INDEP")
P_DROP = 0.2
SEEDS = range(101, 111)
STEPS = 2000
CHECKPOINTS = (100, 250, 500, 1000, 2000)
KEYS = ("rho", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks", "damage_frozen")


def readers(n_layers):
    out = []
    for li in range(n_layers):
        out += [("attn", li), ("mlp", li)]
    return out + [("final", n_layers)]


def reads(reader, li):
    kind, at = reader
    return at > li or (kind == "mlp" and at == li)


def draw_masks(arm, n, n_layers, gen, rate):
    if arm == "NONE" or rate == 0:
        return None
    rs = readers(n_layers)

    def one():
        return (torch.rand(n, H, 1, 1, generator=gen) >= rate).float() / (1 - rate)

    masks = {}
    for li in range(n_layers):
        later = [r for r in rs if reads(r, li)]
        if arm == "DH_SHARED":
            m = one()
            masks.update({(r, li): m for r in later})
        elif arm == "DH_SPLIT":
            m_down, m_direct = one(), one()
            masks.update({(r, li): (m_direct if r[0] == "final" else m_down) for r in later})
        else:
            masks.update({(r, li): one() for r in later})
    return masks


def forward_masked(model, tok, masks):
    base = model.emb(tok) + model.pos
    head_w, mlp_w = [], []

    def stream(reader):
        x = base
        for li, hw in enumerate(head_w):
            if reads(reader, li):
                x = x + (hw * masks[(reader, li)] if masks is not None else hw).sum(1)
        for mo in mlp_w:
            x = x + mo
        return x

    for li, blk in enumerate(model.blocks):
        head_w.append(blk.heads(stream(("attn", li))))
        mlp_w.append(blk.mlp(stream(("mlp", li))))
    return stream(("final", len(model.blocks)))


def summarize(rows):
    out = {k: float(np.median([r[k] for r in rows])) for k in KEYS}
    out["bookkeeping_max"] = float(max(r["bookkeeping_err"] for r in rows))
    return out


def run(arm, seed, steps=STEPS, checkpoints=CHECKPOINTS, rate=P_DROP):
    torch.manual_seed(24000 + seed)
    model = Model(True)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    rng = np.random.default_rng(24100 + seed)
    gen = torch.Generator().manual_seed(24200 + seed)
    ev = np.random.default_rng(24300 + seed)
    tok_sel, tok_mu, tok_ev, tok_acc = batch(ev, 256), batch(ev, 256), batch(ev, 512), batch(ev, 512)
    traj = {}
    for step in range(1, steps + 1):
        tok = batch(rng, 64)
        model.train()
        resid = forward_masked(model, tok, draw_masks(arm, tok.shape[0], len(model.blocks), gen, rate))
        lg = model.logits(resid)[:, HALF - 1:T - 1]
        loss = F.cross_entropy(lg.reshape(-1, V), tok[:, HALF:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in checkpoints:
            model.eval()
            _, rows = score_heads(model, tok_sel, tok_mu, tok_ev)
            traj[step] = dict(acc=accuracy(model, tok_acc), **summarize(rows))
    model.eval()
    _, rows = score_heads(model, tok_sel, tok_mu, tok_ev)
    return dict(arm=arm, seed=seed, acc=accuracy(model, tok_acc), final=summarize(rows), heads=rows, traj=traj)


def p_less(a, b):
    return float(mannwhitneyu(a, b, alternative="less").pvalue)


def p_two(a, b):
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def verdict(blk, other):
    sh = blk["DH_SHARED"]
    if p_less(sh, other) < 0.05:
        return "SHARING_MATTERS"
    if p_two(sh, other) >= 0.05 and p_less(other, blk["NONE"]) < 0.05:
        return "SHARING_NOT_NEEDED"
    return "INTERMEDIATE"


def analyse(rows):
    fin = {a: [r["final"] for r in rows if r["arm"] == a] for a in ARMS}
    blk = {a: [f["c_dr_blocks"] for f in v] for a, v in fin.items()}
    t = dict(
        medians={a: {k: float(np.median([f[k] for f in v])) for k in KEYS} for a, v in fin.items()},
        neg_blocks={a: int(sum(x < 0 for x in v)) for a, v in blk.items()},
        accuracy_min={a: float(min(r["acc"] for r in rows if r["arm"] == a)) for a in ARMS},
        bookkeeping_max=float(max(r["final"]["bookkeeping_max"] for r in rows)),
        p_less_vs_NONE={a: p_less(blk[a], blk["NONE"]) for a in ARMS if a != "NONE"},
        p_shared_less_split=p_less(blk["DH_SHARED"], blk["DH_SPLIT"]),
        p_shared_less_indep=p_less(blk["DH_SHARED"], blk["DH_INDEP"]),
        secondary_rho_blocks_p_two={a: p_two([f["rho_blocks"] for f in fin[a]], [f["rho_blocks"] for f in fin["NONE"]])
                                    for a in ARMS if a != "NONE"},
    )
    t["gate_T0"] = t["bookkeeping_max"] < 1e-3
    t["gate_replication"] = t["p_less_vs_NONE"]["DH_SHARED"] < 0.05
    if not (t["gate_T0"] and t["gate_replication"]):
        t["H24_1_SPLIT"] = t["H24_2_INDEP"] = "INCONCLUSIVE_GATE"
    else:
        t["H24_1_SPLIT"] = verdict(blk, blk["DH_SPLIT"])
        t["H24_2_INDEP"] = verdict(blk, blk["DH_INDEP"])
    return t


def selftest():
    ok = True
    torch.manual_seed(0)
    model = Model(True).eval()
    tok = batch(np.random.default_rng(0), 8)
    with torch.no_grad():
        ref, _ = model(tok)
        same = float((forward_masked(model, tok, None) - ref).abs().max())
    print(f"no masks = Model.forward: {same:.1e}")
    ok &= same < 1e-5
    g = torch.Generator().manual_seed(9)
    hd = [(torch.rand(8, H, 1, 1, generator=g) >= P_DROP).float() / (1 - P_DROP) for _ in range(3)]
    shared = {(r, li): hd[li] for li in range(3) for r in readers(3) if reads(r, li)}
    with torch.no_grad():
        x = forward_masked(model, tok, shared)
        resid = model.emb(tok) + model.pos
        for li, blk in enumerate(model.blocks):
            resid = resid + (blk.heads(resid) * hd[li]).sum(1)
            resid = resid + blk.mlp(resid)
        eq_shared = float((x - resid).abs().max())
    print(f"shared masks = DropHead on the residual stream: {eq_shared:.1e}")
    ok &= eq_shared < 1e-5
    for arm in ARMS[1:]:
        g = torch.Generator().manual_seed(5)
        m = draw_masks(arm, 4000, 3, g, P_DROP)
        groups = {}
        for (r, li), v in m.items():
            groups.setdefault(li, []).append((r, v))
        distinct = {li: len({id(v) for _, v in lst}) for li, lst in groups.items()}
        n_readers = {li: len(lst) for li, lst in groups.items()}
        expect = {li: (1 if arm == "DH_SHARED" else 2 if arm == "DH_SPLIT" else n_readers[li]) for li in groups}
        allv = torch.cat([v.flatten() for v in m.values()])
        mean, var = float(allv.mean()), float(allv.var())
        a, b = groups[0][0][1].flatten(), groups[0][-1][1].flatten()
        c = float(np.corrcoef(a.numpy(), b.numpy())[0, 1]) if arm != "DH_SHARED" else 1.0
        good = distinct == expect and abs(mean - 1) < 0.02 and abs(var - 0.25) < 0.02
        good &= (abs(c) < 0.03) if arm != "DH_SHARED" else True
        good &= all(reads(r, li) for (r, li) in m)
        print(f"{arm:10s} masks per layer {distinct} (readers {n_readers}) mean {mean:.3f} var {var:.3f} corr {c:+.3f} ok={good}")
        ok &= good
    t0 = time.time()
    r = run("DH_SPLIT", 0, steps=30, checkpoints=(30,))
    print(f"30-step run: acc {r['acc']:.3f} bookkeeping {r['final']['bookkeeping_max']:.1e} ({time.time() - t0:.1f}s)")
    ok &= r["final"]["bookkeeping_max"] < 1e-3
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=os.path.join("results", "round24_shared_tfm.jsonl"))
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows, done = [], set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if r.get("record") == "run":
                rows.append(r)
                done.add((r["arm"], r["seed"]))
    else:
        with open(a.out, "a") as f:
            f.write(json.dumps(dict(record="meta", protocol_sha256=sha(PROTOCOL), script_sha256=sha(__file__),
                                    lab_sha256=sha("tfm_lab.py"))) + "\n")
    t0 = time.time()
    for seed in SEEDS:
        for arm in ARMS:
            if (arm, seed) in done:
                continue
            r = dict(record="run", **run(arm, seed))
            rows.append(r)
            with open(a.out, "a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            fin = r["final"]
            print(f"{arm:10s} {seed} acc {r['acc']:.3f} rho {fin['rho']:+.3f} ln {fin['c_dr_ln']:+.3f} "
                  f"blk {fin['c_dr_blocks']:+.3f} rho_blk {fin['rho_blocks']:+.3f} {time.time() - t0:.0f}s", flush=True)
    t = analyse(rows)
    with open(a.out, "a") as f:
        f.write(json.dumps(dict(record="tests", **t), default=float) + "\n")
    print(json.dumps(t, indent=1, default=float))


if __name__ == "__main__":
    main()
