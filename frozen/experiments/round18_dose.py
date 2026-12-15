import argparse
import gc
import os
import subprocess
import sys
import time

import numpy as np
import torch

import round17_pythia as R

PROTOCOL = "R18_protocol.md (frozen 2026-10-28)"
DOSES = (0.0, 0.03, 0.1, 0.3, 1.0)
SIZES = ["160m", "410m"]
RUNS = [""] + [f"-seed{i}" for i in range(1, 10)]
STEPS_B = [4000, 8000, 16000, 32000, 64000, 143000]


def memory():
    try:
        import psutil
        m = psutil.Process().memory_info()
        v = psutil.virtual_memory()
        return dict(rss_gb=m.rss / 2 ** 30, private_gb=getattr(m, "private", m.vms) / 2 ** 30,
                    system_used_pct=v.percent)
    except ImportError:
        return None


def plan(tier):
    if tier == "A":
        jobs = [(f"EleutherAI/pythia-{s}{r}", 143000) for s in SIZES for r in RUNS]
        return jobs + [("EleutherAI/pythia-1b", 143000), ("EleutherAI/pythia-1.4b", 143000)]
    if tier == "B":
        return [(f"EleutherAI/pythia-410m{r}", st) for r in RUNS[:3] for st in STEPS_B]
    raise ValueError(tier)


class DoseProbe(R.Probe):
    def _pre(self, li):
        def f(mod, args):
            st = self.state
            z = args[0]
            if st["record"] is not None:
                st["record"]["z"][li] = z.detach()
            if st["clamp_z"] is not None and li in st["clamp_z"]:
                z = st["clamp_z"][li].clone()
            if st["ablate"] is not None and li in st["ablate"]:
                z = z.clone()
                a = st["alpha"]
                for h in st["ablate"][li]:
                    s = self.sl(h)
                    z[..., s] = z[..., s] + a * (st["mean_z"][li][..., s] - z[..., s])
            return (z,) + tuple(args[1:])
        return f

    def run(self, ids, ablate=None, mean_z=None, clamp_z=None, clamp_mlp=None, record=False, alpha=1.0):
        rec = dict(z={}, mlp={}) if record else None
        self.state = dict(record=rec, ablate=ablate, mean_z=mean_z, clamp_z=clamp_z, clamp_mlp=clamp_mlp,
                          resid=None, alpha=alpha)
        self.base(input_ids=ids, use_cache=False)
        resid = self.state["resid"]
        self.state = None
        return resid, rec


def measure_dose(task, probe, chunks, mz, dev, WU, wmean, heads_list):
    L = probe.L
    keys = ("d", "r", "rln", "rblk", "yc")
    acc = {(i, a): {k: [] for k in keys} for i in range(len(heads_list)) for a in DOSES}
    book = {(i, a): 0.0 for i in range(len(heads_list)) for a in DOSES if a > 0}
    zero = {i: 0.0 for i in range(len(heads_list))}
    lin_d = 0.0
    for c in chunks:
        ids = c["ids"].to(dev)
        m = mz[c["key"]]
        resid, rec = probe.run(ids, record=True)
        mu, sd = probe.stats(resid)
        yc = R.readout(task, c, probe.lnf(resid), WU, wmean)
        g = lambda t: t.double().cpu().numpy()
        for i, heads in enumerate(heads_list):
            ab = {}
            for li, h in heads:
                ab.setdefault(li, []).append(h)
            lmin = min(ab)
            full_delta = probe.delta(rec, m, heads)
            d1 = None
            for a in sorted(DOSES, reverse=True):
                rf = resid + a * full_delta
                yfr = R.readout(task, c, probe.ln_frozen(rf, mu, sd), WU, wmean)
                yll = R.readout(task, c, probe.lnf(rf), WU, wmean)
                full, _ = probe.run(ids, ablate=ab, mean_z=m, alpha=a)
                yfu = R.readout(task, c, probe.lnf(full), WU, wmean)
                if a == 1.0:
                    d1 = yfr - yc
                elif a > 0:
                    lin_d = max(lin_d, float(((yfr - yc) / a - d1).abs().max()))
                if a == 0.0:
                    zero[i] = max(zero[i], float((yfu - yc).abs().max()))
                else:
                    cz = {li: rec["z"][li] for li in range(lmin + 1, L)}
                    cm = {li: rec["mlp"][li] for li in range(lmin + (1 if probe.parallel else 0), L)}
                    clamped, _ = probe.run(ids, ablate=ab, mean_z=m, clamp_z=cz, clamp_mlp=cm, alpha=a)
                    ycl = R.readout(task, c, probe.lnf(clamped), WU, wmean)
                    book[(i, a)] = max(book[(i, a)], float((ycl - yll).abs().max()))
                x = acc[(i, a)]
                x["d"].append(g(yfr - yc))
                x["r"].append(g(yfu - yfr))
                x["rln"].append(g(yll - yfr))
                x["rblk"].append(g(yfu - yll))
                x["yc"].append(g(yc))
    out = {k: {kk: np.concatenate(vv) for kk, vv in v.items()} for k, v in acc.items()}
    return out, book, zero, lin_d


def dose_row(x):
    d, r = x["d"], x["r"]
    ed2 = float(np.mean(d * d))
    vy = float(np.var(x["yc"]))
    c = lambda v: float(np.mean(d * v)) / ed2 if ed2 > 0 else 0.0
    vd = float(np.var(d))
    b = lambda v: float(np.mean((d - d.mean()) * (v - v.mean()))) / vd if vd > 0 else 0.0
    return dict(rho=R.corr(d, r), rho_ln=R.corr(d, x["rln"]), rho_blocks=R.corr(d, x["rblk"]),
                c_dr=c(r), c_dr_ln=c(x["rln"]), c_dr_blocks=c(x["rblk"]),
                b=b(r), b_ln=b(x["rln"]), b_blocks=b(x["rblk"]),
                damage_frozen=ed2 / vy if vy > 0 else 0.0,
                sd_r_blocks=float(np.std(x["rblk"])), n=int(d.shape[0]))


def analyse_model(model, enc, data, dev, meta, tasks=R.TASKS):
    t0 = time.time()
    probe = DoseProbe(model)
    WU = probe.WU
    wmean = WU[:enc.n_vocab].mean(0)
    recs = []
    try:
        for task in tasks:
            sel, mu, ev = data[task]["sel"], data[task]["mu"], data[task]["ev"]
            mz = R.mean_z_by_key(probe, mu, dev)
            acc = R.accuracy(task, probe, ev, dev, WU, enc.n_vocab)
            top, _, _ = R.select(task, probe, sel, mz, dev, WU, wmean)
            heads_list = [[h] for h in top]
            xs, book, zero, lin_d = measure_dose(task, probe, ev, mz, dev, WU, wmean, heads_list)
            yc = xs[(0, 1.0)]["yc"]
            sdy = float(np.std(yc))
            tol = R.TOL_REL * (1 + sdy)
            share, qs = R.tail(yc)
            rows = []
            for i, hs in enumerate(heads_list):
                row = dict(heads=[list(h) for h in hs], doses={})
                for a in DOSES:
                    row["doses"][str(a)] = dose_row(xs[(i, a)])
                row["in_domain"] = row["doses"]["1.0"]["damage_frozen"] >= R.FLOOR
                row["zero_dose_noise"] = zero[i]
                rows.append(row)
            keep = [r for r in rows if r["in_domain"]]
            summary = {}
            for a in DOSES:
                if a == 0.0:
                    continue
                summary[str(a)] = {k: (float(np.median([r["doses"][str(a)][k] for r in keep])) if keep else None)
                                   for k in ("rho", "rho_ln", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks",
                                             "b", "b_ln", "b_blocks")}
            gates = dict(tol=tol, book_max=max(book.values()), lin_d_err=lin_d, zero_noise=max(zero.values()),
                         accuracy=acc, acc_threshold=R.ACC_GATE[task], tail_share=share)
            gates["pipeline_pass"] = bool(gates["book_max"] <= tol and lin_d <= tol and gates["zero_noise"] <= tol)
            gates["acc_pass"] = bool(acc >= R.ACC_GATE[task])
            gates["tail_pass"] = bool(share <= R.TAIL_MAX)
            recs.append(dict(meta, task=task, gates=gates, heads=rows, summary=summary,
                             n_in_domain=len(keep), in_domain=len(keep) >= R.MIN_HEADS,
                             y_clean_sd=sdy, y_clean_quantiles=qs, task_sha256=data["sha256_task"][task],
                             seconds=time.time() - t0))
    finally:
        probe.close()
    return recs


def order_gate():
    rng = np.random.default_rng(0)
    d1 = rng.gamma(2.0, 1.0, 20000) - 2.0
    e = rng.normal(size=d1.shape)
    rows = []
    for a in DOSES[1:]:
        d = a * d1
        lin = -0.5 * a * d1 + 0.1 * a * e
        quad = -0.5 * a * a * (d1 * d1 - np.mean(d1 * d1)) + 0.1 * a * a * e
        b = lambda r: float(np.mean((d - d.mean()) * (r - r.mean())) / np.var(d))
        rows.append(dict(alpha=a, b_lin=b(lin), b_quad=b(quad), rho_lin=R.corr(d, lin), rho_quad=R.corr(d, quad)))
    lam_lin = rows[0]["b_lin"] / rows[-1]["b_lin"]
    lam_quad = rows[0]["b_quad"] / rows[-1]["b_quad"]
    rho_inv = max(abs(r["rho_quad"] - rows[-1]["rho_quad"]) for r in rows)
    ok = abs(lam_lin - 1) < 0.02 and abs(lam_quad - DOSES[1]) < 0.005 and rho_inv < 1e-9 and rows[-1]["rho_quad"] < -0.1
    return ok, dict(rows=rows, lambda_linear=lam_lin, lambda_quadratic=lam_quad, rho_quadratic_dose_invariance=rho_inv)


def selftest():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    R.setup_torch()
    dev = torch.device("cpu")
    ok, info = order_gate()
    print("order gate", ok, "lambda_lin %.3f lambda_quad %.4f rho_quad %.3f (dose-invariant to %.1e)"
          % (info["lambda_linear"], info["lambda_quadratic"], info["rows"][-1]["rho_quad"], info["rho_quadratic_dose_invariance"]))
    for parallel in (True, False):
        cfg = GPTNeoXConfig(vocab_size=256, hidden_size=64, num_attention_heads=4, num_hidden_layers=4,
                            intermediate_size=256, max_position_embeddings=128, rotary_pct=0.25,
                            use_parallel_residual=parallel, hidden_dropout=0.0, attention_dropout=0.0,
                            tie_word_embeddings=False)
        torch.manual_seed(0)
        model = GPTNeoXForCausalLM(cfg).float().eval()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "layernorm" not in n and "layer_norm" not in n:
                    p.mul_(8.0)
        enc = R.Enc(None, n_vocab=256, bos=0)
        data = R.build_data(enc, (130, 256))
        meta = dict(record="run", repo=f"selftest-parallel{int(parallel)}", step=0, params=0)
        new = analyse_model(model, enc, data, dev, meta)
        old = R.analyse_model(model, enc, data, dev, meta)
        for a, b in zip(new, old):
            g = a["gates"]
            heads_same = [h["heads"] for h in a["heads"]] == [h["heads"] for h in b["heads"]]
            diff = max(abs(ha["doses"]["1.0"]["rho_blocks"] - hb["rho_blocks"]) for ha, hb in zip(a["heads"], b["heads"]))
            small = [h["doses"]["0.03"]["rho_blocks"] for h in a["heads"]]
            good = g["pipeline_pass"] and heads_same and diff < 1e-5
            ok &= good
            print(a["repo"], a["task"], "ok" if good else "FAIL",
                  "book %.1e lin_d %.1e zero %.1e tol %.1e | repro diff %.1e | rho_blk(0.03) med %.3f rho_blk(1) med %.3f"
                  % (g["book_max"], g["lin_d_err"], g["zero_noise"], g["tol"], diff, np.median(small),
                     np.median([h["doses"]["1.0"]["rho_blocks"] for h in a["heads"]])))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", action="append", choices=["A", "B"], default=[])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--out", default=os.path.join("results", "round18_dose.jsonl"))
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
    print("task sha256", data["sha256_task"], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    ok, info = order_gate()
    R.append(a.out, dict(record="header", protocol=PROTOCOL, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                         env=R.environment(dev), attn=a.attn, doses=list(DOSES), task_sha256=data["sha256_task"],
                         induction_pool_size=data["pool_size"], order_gate=dict(ok=ok, **info)))
    if not ok:
        print("order gate failed; nothing is read")
        sys.exit(1)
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
                    commit=R.commit_sha(repo, step), attn=a.attn, memory_after_load=memory())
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
                  + " ".join(f"b_blk@{d}={f(s[d]['b_blocks'])}" for d in s) + f" rho_blk@0.03={f(s['0.03']['rho_blocks'])}", flush=True)
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if a.purge_cache:
            R.purge(repo, step)
        print(f"  {time.time() - t0:.0f}s memory {memory()}", flush=True)


if __name__ == "__main__":
    main()
