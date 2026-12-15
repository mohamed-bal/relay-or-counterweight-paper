import argparse
import gc
import os
import subprocess
import sys
import time

import numpy as np
import torch

import round17_pythia as R
import round18_dose as Q

PROTOCOL = "R18c_protocol.md"
MEAN_DOSES = (0.0, 0.03, 1.0)
CONTROLS = ("rot_n", "gauss_n", "rot_d", "gauss_d")
K_DRAWS = 3
SEED = 1803
STEPS_B = [4000, 16000, 143000]


def plan(tier):
    if tier == "A":
        jobs = [(f"EleutherAI/pythia-410m{r}", 143000) for r in Q.RUNS]
        jobs += [(f"EleutherAI/pythia-160m{r}", 143000) for r in Q.RUNS]
        return jobs + [("EleutherAI/pythia-1b", 143000), ("EleutherAI/pythia-1.4b", 143000)]
    if tier == "B":
        return [(f"EleutherAI/pythia-410m{r}", st) for r in Q.RUNS[:3] for st in STEPS_B[:-1]]
    raise ValueError(tier)


class PerturbProbe(R.Probe):
    def _pre(self, li):
        def f(mod, args):
            st = self.state
            z = args[0]
            if st["record"] is not None:
                st["record"]["z"][li] = z.detach()
            if st["clamp_z"] is not None and li in st["clamp_z"]:
                z = st["clamp_z"][li].clone()
            if st["add"] is not None and li in st["add"]:
                z = z + st["add"][li]
            return (z,) + tuple(args[1:])
        return f

    def run(self, ids, add=None, clamp_z=None, clamp_mlp=None, record=False):
        rec = dict(z={}, mlp={}) if record else None
        self.state = dict(record=rec, add=add, clamp_z=clamp_z, clamp_mlp=clamp_mlp, resid=None, ablate=None)
        self.base(input_ids=ids, use_cache=False)
        resid = self.state["resid"]
        self.state = None
        return resid, rec


def gen(*key):
    g = torch.Generator(device="cpu")
    g.manual_seed(int(np.random.SeedSequence([SEED] + [int(k) for k in key]).generate_state(1)[0]))
    return g


def rotation(dh, g):
    a = torch.randn(dh, dh, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


def norm_match(u, target, W):
    ur = u @ W.T
    n = ur.norm(dim=-1, keepdim=True)
    scale = torch.where(n > 0, target / n.clamp_min(1e-30), torch.zeros_like(n))
    return u * scale


def control_z(kind, e, W, key, identity=False):
    target = (e @ W.T).norm(dim=-1, keepdim=True)
    g = gen(*key)
    if kind.startswith("rot"):
        Qm = torch.eye(e.shape[-1], dtype=torch.float64) if identity else rotation(e.shape[-1], g)
        u = e @ Qm.to(e.dtype).to(e.device).T
    else:
        u = torch.randn(e.shape, generator=g, dtype=torch.float64).to(e.dtype).to(e.device)
    return norm_match(u, target, W)


def kinds():
    out = [("mean", a, 0) for a in MEAN_DOSES]
    out += [(k, 1.0, j) for k in CONTROLS for j in range(K_DRAWS)]
    return out


def measure_specific(task, probe, chunks, mz, dev, WU, wmean, heads, identity=False):
    L = probe.L
    ks = kinds()
    keys = ("d", "r", "rln", "rblk", "yc")
    acc = {(i, k): {kk: [] for kk in keys} for i in range(len(heads)) for k in ks}
    book = {(i, k): 0.0 for i in range(len(heads)) for k in ks if k[1] > 0 and k[2] == 0}
    zero = 0.0
    lin_d = 0.0
    norm_err = 0.0
    e2 = {(i, k): 0.0 for i in range(len(heads)) for k in ks if k[1] == 1.0}

    def pert(i, kind, j, ci, e, W):
        if kind == "mean":
            return e
        base = kind.split("_")[0]
        return control_z(base, e, W, (ci, i, CONTROLS.index(base + "_n"), j), identity)

    def frozen_d(resid, mu, sd, yc, c, ur):
        return R.readout(task, c, probe.ln_frozen(resid + ur, mu, sd), WU, wmean) - yc

    for ci, c in enumerate(chunks):
        ids = c["ids"].to(dev)
        resid, rec = probe.run(ids, record=True)
        mu, sd = probe.stats(resid)
        yc0 = R.readout(task, c, probe.ln_frozen(resid, mu, sd), WU, wmean)
        m = mz[c["key"]]
        for i, (li, h) in enumerate(heads):
            s = probe.sl(h)
            W = probe.Wo[li][:, s]
            e = m[li][..., s] - rec["z"][li][..., s]
            for k in ks:
                if k[1] != 1.0 or k[0].endswith("_d"):
                    continue
                u = pert(i, k[0], k[2], ci, e, W)
                d = frozen_d(resid, mu, sd, yc0, c, u @ W.T).double()
                e2[(i, k)] += float((d * d).sum())
    scale = {}
    for i in range(len(heads)):
        ref = e2[(i, ("mean", 1.0, 0))]
        for k in ks:
            if k[0].endswith("_d"):
                src = e2[(i, (k[0].replace("_d", "_n"), 1.0, k[2]))]
                scale[(i, k)] = float(np.sqrt(ref / src)) if src > 0 else 0.0
            else:
                scale[(i, k)] = 1.0
    for ci, c in enumerate(chunks):
        ids = c["ids"].to(dev)
        m = mz[c["key"]]
        resid, rec = probe.run(ids, record=True)
        mu, sd = probe.stats(resid)
        yc = R.readout(task, c, probe.lnf(resid), WU, wmean)
        g = lambda t: t.double().cpu().numpy()
        for i, (li, h) in enumerate(heads):
            s = probe.sl(h)
            W = probe.Wo[li][:, s]
            e = m[li][..., s] - rec["z"][li][..., s]
            target = (e @ W.T).norm(dim=-1)
            d1 = None
            for k in sorted(ks, key=lambda t: (t[0] != "mean", -t[1])):
                kind, a, j = k
                u = a * scale[(i, k)] * pert(i, kind, j, ci, e, W)
                if kind.endswith("_n"):
                    norm_err = max(norm_err, float(((u @ W.T).norm(dim=-1) - target).abs().max() / (1 + target.max())))
                full_add = torch.zeros_like(rec["z"][li])
                full_add[..., s] = u
                ur = u @ W.T
                yfr = R.readout(task, c, probe.ln_frozen(resid + ur, mu, sd), WU, wmean)
                yll = R.readout(task, c, probe.lnf(resid + ur), WU, wmean)
                full, _ = probe.run(ids, add={li: full_add})
                yfu = R.readout(task, c, probe.lnf(full), WU, wmean)
                if kind == "mean":
                    if a == 1.0:
                        d1 = yfr - yc
                    elif a > 0:
                        lin_d = max(lin_d, float(((yfr - yc) / a - d1).abs().max()))
                    else:
                        zero = max(zero, float((yfu - yc).abs().max()))
                if (i, k) in book:
                    cz = {lj: rec["z"][lj] for lj in range(li + 1, L)}
                    cm = {lj: rec["mlp"][lj] for lj in range(li + (1 if probe.parallel else 0), L)}
                    clamped, _ = probe.run(ids, add={li: full_add}, clamp_z=cz, clamp_mlp=cm)
                    ycl = R.readout(task, c, probe.lnf(clamped), WU, wmean)
                    book[(i, k)] = max(book[(i, k)], float((ycl - yll).abs().max()))
                x = acc[(i, k)]
                x["d"].append(g(yfr - yc))
                x["r"].append(g(yfu - yfr))
                x["rln"].append(g(yll - yfr))
                x["rblk"].append(g(yfu - yll))
                x["yc"].append(g(yc))
    out = {k: {kk: np.concatenate(vv) for kk, vv in v.items()} for k, v in acc.items()}
    return out, book, zero, lin_d, norm_err, scale


def head_rows(xs, heads, scale):
    rows = []
    for i, hd in enumerate(heads):
        row = dict(head=list(hd), mean={}, controls={})
        for a in MEAN_DOSES:
            row["mean"][str(a)] = Q.dose_row(xs[(i, ("mean", a, 0))])
        for kind in CONTROLS:
            draws = [Q.dose_row(xs[(i, (kind, 1.0, j))]) for j in range(K_DRAWS)]
            row["controls"][kind] = dict(
                draws=draws, scale=[scale[(i, (kind, 1.0, j))] for j in range(K_DRAWS)],
                rho_blocks=float(np.mean([dd["rho_blocks"] for dd in draws])),
                b_blocks=float(np.mean([dd["b_blocks"] for dd in draws])),
                damage_frozen=float(np.mean([dd["damage_frozen"] for dd in draws])))
        rb = row["mean"]["1.0"]["rho_blocks"]
        row["specificity"] = {kind: rb - row["controls"][kind]["rho_blocks"] for kind in CONTROLS}
        row["in_domain"] = row["mean"]["1.0"]["damage_frozen"] >= R.FLOOR
        rows.append(row)
    return rows


def summarise(rows):
    keep = [r for r in rows if r["in_domain"]]
    med = lambda v: float(np.median(v)) if keep else None
    out = dict(n_in_domain=len(keep), in_domain=len(keep) >= R.MIN_HEADS,
               rho_blocks_mean_1=med([r["mean"]["1.0"]["rho_blocks"] for r in keep]),
               rho_blocks_mean_003=med([r["mean"]["0.03"]["rho_blocks"] for r in keep]),
               b_blocks_mean_003=med([r["mean"]["0.03"]["b_blocks"] for r in keep]),
               rho_mean_1=med([r["mean"]["1.0"]["rho"] for r in keep]))
    for kind in CONTROLS:
        out[f"rho_blocks_{kind}"] = med([r["controls"][kind]["rho_blocks"] for r in keep])
        out[f"specificity_{kind}"] = med([r["specificity"][kind] for r in keep])
        out[f"damage_ratio_{kind}"] = med([r["controls"][kind]["damage_frozen"] / r["mean"]["1.0"]["damage_frozen"]
                                           for r in keep])
    return out


def analyse_model(model, enc, data, dev, meta, tasks=R.TASKS, heads_by_task=None, identity=False):
    t0 = time.time()
    probe = PerturbProbe(model)
    WU = probe.WU
    wmean = WU[:enc.n_vocab].mean(0)
    recs = []
    try:
        for task in tasks:
            sel, mu, ev = data[task]["sel"], data[task]["mu"], data[task]["ev"]
            mz = R.mean_z_by_key(probe, mu, dev)
            acc = R.accuracy(task, probe, ev, dev, WU, enc.n_vocab)
            if heads_by_task is None:
                top, _, _ = R.select(task, probe, sel, mz, dev, WU, wmean)
                source = "own"
            else:
                top = [tuple(h) for h in heads_by_task[task]]
                source = "given"
            xs, book, zero, lin_d, nerr, scale = measure_specific(task, probe, ev, mz, dev, WU, wmean, top, identity)
            yc = xs[(0, ("mean", 1.0, 0))]["yc"]
            sdy = float(np.std(yc))
            tol = R.TOL_REL * (1 + sdy)
            share, qs = R.tail(yc)
            rows = head_rows(xs, top, scale)
            gates = dict(tol=tol, book_max=max(book.values()), lin_d_err=lin_d, zero_noise=zero, norm_match_err=nerr,
                         accuracy=acc, acc_threshold=R.ACC_GATE[task], tail_share=share)
            gates["pipeline_pass"] = bool(gates["book_max"] <= tol and lin_d <= tol and zero <= tol and nerr <= 1e-4)
            gates["acc_pass"] = bool(acc >= R.ACC_GATE[task])
            gates["tail_pass"] = bool(share <= R.TAIL_MAX)
            summ = summarise(rows)
            recs.append(dict(meta, task=task, gates=gates, heads=rows, head_source=source,
                             selected=[list(h) for h in top], summary=summ, n_in_domain=summ["n_in_domain"],
                             in_domain=summ["in_domain"], y_clean_sd=sdy, y_clean_quantiles=qs,
                             task_sha256=data["sha256_task"][task], seconds=time.time() - t0))
    finally:
        probe.close()
    return recs


def tiny(parallel, scale=8.0):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    cfg = GPTNeoXConfig(vocab_size=256, hidden_size=64, num_attention_heads=4, num_hidden_layers=4,
                        intermediate_size=256, max_position_embeddings=128, rotary_pct=0.25,
                        use_parallel_residual=parallel, hidden_dropout=0.0, attention_dropout=0.0,
                        tie_word_embeddings=False)
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "layernorm" not in n and "layer_norm" not in n:
                p.mul_(scale)
    return model


def selftest():
    R.setup_torch()
    dev = torch.device("cpu")
    ok = True
    for parallel in (True, False):
        model = tiny(parallel)
        enc = R.Enc(None, n_vocab=256, bos=0)
        data = R.build_data(enc, (130, 256))
        meta = dict(record="run", repo=f"selftest-parallel{int(parallel)}", step=0, params=0)
        new = analyse_model(model, enc, data, dev, meta)
        old = Q.analyse_model(model, enc, data, dev, meta)
        ident = analyse_model(model, enc, data, dev, meta, heads_by_task={r["task"]: r["selected"] for r in new},
                              identity=True)
        for a, b, c in zip(new, old, ident):
            g = a["gates"]
            heads_same = [h["head"] for h in a["heads"]] == [h["heads"][0] for h in b["heads"]]
            repro = max(max(abs(ha["mean"][d]["rho_blocks"] - hb["doses"][d]["rho_blocks"]) for d in ("1.0", "0.03"))
                        for ha, hb in zip(a["heads"], b["heads"]))
            idn = max(abs(hc["controls"]["rot_n"]["rho_blocks"] - hc["mean"]["1.0"]["rho_blocks"]) for hc in c["heads"])
            dmatch = max(abs(h["controls"]["rot_d"]["damage_frozen"] / h["mean"]["1.0"]["damage_frozen"] - 1)
                         for h in a["heads"] if h["mean"]["1.0"]["damage_frozen"] > 0)
            good = g["pipeline_pass"] and heads_same and repro < 1e-5 and idn < 1e-6 and dmatch < 1e-6
            ok &= good
            s = a["summary"]
            print(a["repo"], a["task"], "ok" if good else "FAIL",
                  "book %.1e lin_d %.1e zero %.1e norm %.1e tol %.1e | R18 repro %.1e | identity-rotation %.1e | damage match %.1e"
                  % (g["book_max"], g["lin_d_err"], g["zero_noise"], g["norm_match_err"], g["tol"], repro, idn, dmatch),
                  "| rho_blk mean %.3f rot_n %.3f gauss_n %.3f" % (s["rho_blocks_mean_1"], s["rho_blocks_rot_n"],
                                                                  s["rho_blocks_gauss_n"]))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", action="append", choices=["A", "B"], default=[])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--out", default=os.path.join("results", "round18c_specific.jsonl"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--attn", default="eager", choices=["eager", "sdpa"])
    ap.add_argument("--purge-cache", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--isolate", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    jobs = []
    for t in a.tier:
        jobs += plan(t)
    for s in a.only:
        repo, step = s.split("@")
        jobs.append((repo, int(step)))
    seen = set()
    jobs = [j for j in jobs if not (j in seen or seen.add(j))]
    if a.list or not jobs:
        for j in jobs:
            print(f"{j[0]}@{j[1]}")
        print(len(jobs), "jobs")
        return
    if a.isolate:
        done = R.done_keys(a.out)
        for k, (repo, step) in enumerate(jobs):
            if all((repo, step, t) in done for t in R.TASKS):
                print(f"[{k + 1}/{len(jobs)}] skip {repo}@{step}")
                continue
            print(f"[{k + 1}/{len(jobs)}] {repo}@{step} (own process)", flush=True)
            cmd = [sys.executable, os.path.abspath(__file__), "--only", f"{repo}@{step}", "--out", a.out,
                   "--device", a.device, "--attn", a.attn] + (["--purge-cache"] if a.purge_cache else [])
            subprocess.run(cmd)
        return
    R.setup_torch()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m", revision="step143000")
    enc = R.Enc(tok)
    data = R.build_data(enc, R.IND_RANGE)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    R.append(a.out, dict(record="header", protocol=PROTOCOL, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                         env=R.environment(dev), attn=a.attn, mean_doses=list(MEAN_DOSES), controls=list(CONTROLS),
                         k_draws=K_DRAWS, seed=SEED, task_sha256=data["sha256_task"]))
    done = R.done_keys(a.out)
    for k, (repo, step) in enumerate(jobs):
        todo = [t for t in R.TASKS if (repo, step, t) not in done]
        if not todo:
            print(f"[{k + 1}/{len(jobs)}] skip {repo}@{step}")
            continue
        print(f"[{k + 1}/{len(jobs)}] {repo}@{step}", flush=True)
        t0 = time.time()
        try:
            model = R.load(repo, step, dev, a.attn)
        except Exception as e:
            R.append(a.out, dict(record="missing", repo=repo, step=step, error=repr(e)))
            print("  MISSING", repr(e))
            continue
        meta = dict(record="run", repo=repo, step=step, params=int(sum(p.numel() for p in model.parameters())),
                    commit=R.commit_sha(repo, step), attn=a.attn, memory_after_load=Q.memory())
        try:
            recs = analyse_model(model, enc, data, dev, meta, todo)
        except Exception as e:
            R.append(a.out, dict(record="error", repo=repo, step=step, error=repr(e)))
            print("  ERROR", repr(e))
            recs = []
        for r in recs:
            R.append(a.out, r)
            g, s = r["gates"], r["summary"]
            f = lambda v: "None" if v is None else f"{v:+.2f}"
            print(f"  {r['task']:11s} pipe={g['pipeline_pass']} acc={g['accuracy']:.3f} tail={g['tail_share']:.2f} "
                  f"rho_blk mean={f(s['rho_blocks_mean_1'])} rot_n={f(s['rho_blocks_rot_n'])} "
                  f"gauss_n={f(s['rho_blocks_gauss_n'])}", flush=True)
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if a.purge_cache:
            R.purge(repo, step)
        print(f"  {time.time() - t0:.0f}s memory {Q.memory()}", flush=True)


if __name__ == "__main__":
    main()
