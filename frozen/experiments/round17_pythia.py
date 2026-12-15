import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import sys
import time

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch

PROTOCOL = "R17_protocol.md (frozen 2026-10-28, amendment A 2026-10-28)"
K_HEADS = 8
K_JOINT = 3
DATA_SEED = 17
HALF = 24
IND_RANGE = (1000, 20000)
N_IND = dict(sel=32, mu=128, ev=64)
N_IOI = dict(sel=8, mu=24, ev=24)
FLOOR = 1e-3
MIN_HEADS = 4
CHUNK = 32
BOOT = 1000
TOL_REL = 1e-3
ACC_GATE = dict(induction_w=0.5, ioi=0.75)
TASKS = ("induction_w", "ioi")
WORD_RE = re.compile(r"^ [a-z]{3,}$")
TAIL_MAX = 0.5

NAMES = ["Mary", "John", "Tom", "James", "Dan", "Sid", "Martin", "Amy", "Paul", "Kate", "Mark", "Anna",
         "Sarah", "David", "Michael", "Lisa", "Laura", "Jack", "Peter", "Alice", "Bob", "Eric", "Steve",
         "Jane", "Emma", "Chris", "Alex", "Ryan", "Adam", "Ben", "Sam", "Rose", "Joe", "Mike", "Lucy",
         "Grace", "Henry", "George", "Frank", "Kevin"]
PLACES = ["store", "garden", "restaurant", "school", "hospital", "office", "house", "station", "park",
          "beach", "bank", "church"]
OBJECTS = ["ring", "kiss", "bone", "basketball", "computer", "necklace", "drink", "snack", "book", "ball",
           "flower", "pen"]
BASE_TEMPLATES = [
    "Then, {X} and {Y} went to the {P}. {B} gave a {O} to",
    "Then, {X} and {Y} had a lot of fun at the {P}. {B} gave a {O} to",
    "When {X} and {Y} got a {O} at the {P}, {B} decided to give it to",
    "After {X} and {Y} went to the {P}, {B} gave a {O} to",
    "While {X} and {Y} were working at the {P}, {B} gave a {O} to",
    "Friends {X} and {Y} went to the {P}. {B} gave a {O} to",
]

SIZES = ["14m", "31m", "70m", "160m", "410m"]
RUNS = [""] + [f"-seed{i}" for i in range(1, 10)]
STEPS_B = [0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]
STEPS_C14 = [1000, 4000, 16000, 64000, 143000]


def plan(tier):
    if tier == "A":
        jobs = [(f"EleutherAI/pythia-{s}{r}", 143000) for s in SIZES for r in RUNS]
        jobs += [("EleutherAI/pythia-1b", 143000), ("EleutherAI/pythia-1.4b", 143000)]
        return jobs
    if tier == "B":
        return [(f"EleutherAI/pythia-{s}{r}", st) for s in ["160m", "410m"] for r in RUNS[:3] for st in STEPS_B]
    if tier == "C":
        jobs = [(f"EleutherAI/pythia-70m{r}", st) for r in RUNS[:3] for st in STEPS_B]
        jobs += [("EleutherAI/pythia-1.4b", st) for st in STEPS_C14]
        return jobs
    raise ValueError(tier)


class Enc:
    def __init__(self, tok=None, n_vocab=None, bos=0):
        self.tok = tok
        self.vocab = {}
        self.bos = tok.eos_token_id if tok is not None else bos
        self.n_vocab = len(tok) if tok is not None else n_vocab

    def __call__(self, text):
        if self.tok is not None:
            return list(self.tok(text, add_special_tokens=False)["input_ids"])
        return [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in re.findall(r"\s?\w+|[^\w\s]", text)]


def single(enc, words):
    return [w for w in words if len(enc(" " + w)) == 1]


def induction_pool(enc, lo, hi):
    if enc.tok is None:
        return np.arange(lo, hi)
    return np.array([i for i in range(lo, hi) if WORD_RE.match(enc.tok.decode([i])) and enc(enc.tok.decode([i])) == [i]])


def build_induction(rng, n, bos, pool):
    a = pool[rng.integers(0, len(pool), size=(n, HALF))]
    ids = np.concatenate([np.full((n, 1), bos), a, a], 1)
    return [dict(key=0, ids=torch.tensor(ids, dtype=torch.long), cluster=np.arange(n))]


IND_POS = np.arange(HALF + 1, 2 * HALF)
IND_POS_T = torch.as_tensor(IND_POS)


def templates():
    out = []
    for t in BASE_TEMPLATES:
        out.append(t.replace("{X}", "{A}").replace("{Y}", "{B}"))
        out.append(t.replace("{X}", "{B}").replace("{Y}", "{A}"))
    return out


def build_ioi(rng, enc, names, places, objects, n_per):
    groups = []
    for ti, tpl in enumerate(templates()):
        rows, io, s = [], [], []
        length = None
        tries = 0
        while len(rows) < n_per:
            tries += 1
            if tries > 100 * n_per:
                raise RuntimeError(f"template {ti} cannot reach fixed length")
            a, b = rng.choice(len(names), 2, replace=False)
            text = tpl.format(A=names[a], B=names[b], P=places[rng.integers(len(places))],
                              O=objects[rng.integers(len(objects))])
            ids = [enc.bos] + enc(text)
            if length is None:
                length = len(ids)
            if len(ids) != length:
                continue
            rows.append(ids)
            io.append(enc(" " + names[a])[0])
            s.append(enc(" " + names[b])[0])
        groups.append(dict(key=ti, ids=torch.tensor(rows, dtype=torch.long),
                           io=torch.tensor(io, dtype=torch.long), s=torch.tensor(s, dtype=torch.long)))
    return groups


def chunked(groups, offset=0):
    out = []
    for g in groups:
        n = g["ids"].shape[0]
        for i in range(0, n, CHUNK):
            c = {k: (v[i:i + CHUNK] if k != "key" else v) for k, v in g.items()}
            c["cluster"] = np.arange(offset + i, offset + min(i + CHUNK, n))
            out.append(c)
        offset += n
    return out


def build_data(enc, ind_range):
    names = single(enc, NAMES)
    places = single(enc, PLACES)
    objects = single(enc, OBJECTS)
    pool = induction_pool(enc, *ind_range)
    data = dict(names=names, places=places, objects=objects, pool_size=int(len(pool)),
                pool_sha256=hashlib.sha256(pool.astype(np.int64).tobytes()).hexdigest())
    for task in TASKS:
        data[task] = {}
        for si, split in enumerate(("sel", "mu", "ev")):
            rng = np.random.default_rng([DATA_SEED, TASKS.index(task), si])
            if task == "induction_w":
                g = build_induction(rng, N_IND[split], enc.bos, pool)
            else:
                g = build_ioi(rng, enc, names, places, objects, N_IOI[split])
            data[task][split] = chunked(g)
    h = hashlib.sha256()
    data["sha256_task"] = {}
    for task in TASKS:
        ht = hashlib.sha256()
        for split in ("sel", "mu", "ev"):
            for c in data[task][split]:
                h.update(c["ids"].numpy().tobytes())
                ht.update(c["ids"].numpy().tobytes())
        data["sha256_task"][task] = ht.hexdigest()
    data["sha256"] = h.hexdigest()
    return data


class Probe:
    def __init__(self, model):
        cfg = model.config
        self.base = model.gpt_neox
        self.L = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads
        self.D = cfg.hidden_size
        self.dh = self.D // self.H
        self.parallel = bool(cfg.use_parallel_residual)
        self.lnf = self.base.final_layer_norm
        self.WU = model.get_output_embeddings().weight
        self.Wo = [blk.attention.dense.weight for blk in self.base.layers]
        self.state = None
        self.handles = []
        for li, blk in enumerate(self.base.layers):
            self.handles.append(blk.attention.dense.register_forward_pre_hook(self._pre(li)))
            self.handles.append(blk.mlp.register_forward_hook(self._post(li)))
        self.handles.append(self.lnf.register_forward_pre_hook(self._final))

    def close(self):
        for h in self.handles:
            h.remove()

    def sl(self, h):
        return slice(h * self.dh, (h + 1) * self.dh)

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
                for h in st["ablate"][li]:
                    z[..., self.sl(h)] = st["mean_z"][li][..., self.sl(h)]
            return (z,) + tuple(args[1:])
        return f

    def _post(self, li):
        def f(mod, args, out):
            st = self.state
            if st["record"] is not None:
                st["record"]["mlp"][li] = out.detach()
            if st["clamp_mlp"] is not None and li in st["clamp_mlp"]:
                return st["clamp_mlp"][li]
            return None
        return f

    def _final(self, mod, args):
        if self.state is not None:
            self.state["resid"] = args[0].detach()
        return None

    def run(self, ids, ablate=None, mean_z=None, clamp_z=None, clamp_mlp=None, record=False):
        rec = dict(z={}, mlp={}) if record else None
        self.state = dict(record=rec, ablate=ablate, mean_z=mean_z, clamp_z=clamp_z, clamp_mlp=clamp_mlp, resid=None)
        self.base(input_ids=ids, use_cache=False)
        resid = self.state["resid"]
        self.state = None
        return resid, rec

    def stats(self, x):
        mu = x.mean(-1, keepdim=True)
        sd = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + self.lnf.eps)
        return mu, sd

    def ln_frozen(self, x, mu, sd):
        return (x - mu) / sd * self.lnf.weight + self.lnf.bias

    def ln_sigma(self, x, sd):
        return (x - x.mean(-1, keepdim=True)) / sd * self.lnf.weight + self.lnf.bias

    def delta(self, rec, mean_z, heads):
        out = 0.0
        for li, h in heads:
            s = self.sl(h)
            out = out + (mean_z[li][..., s] - rec["z"][li][..., s]) @ self.Wo[li][:, s].T
        return out


def readout(task, c, h, WU, wmean):
    if task.startswith("induction"):
        tgt = c["ids"][:, IND_POS_T + 1].to(h.device)
        x = h[:, IND_POS_T.to(h.device)]
        return ((x * WU[tgt]).sum(-1) - x @ wmean).reshape(-1)
    x = h[:, -1]
    return (x * (WU[c["io"].to(h.device)] - WU[c["s"].to(h.device)])).sum(-1)


def clusters(task, c):
    if task.startswith("induction"):
        return np.repeat(c["cluster"], len(IND_POS))
    return c["cluster"]


def corr(a, b):
    if np.std(b) <= 1e-7 * max(np.std(a), 1e-12) or np.std(a) == 0:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / math.sqrt(float((a * a).sum()) * float((b * b).sum())))


def stat_gate():
    rng = np.random.default_rng(0)
    d = rng.normal(size=4000)
    rows = []
    ok = True
    for a in (0.25, 0.5, 0.75, 1.0):
        vals = dict(counterweight=corr(d, -a * d), relay=corr(d, a * d), null=corr(d, 0 * d))
        ok &= abs(vals["counterweight"] + 1) < 1e-9 and abs(vals["relay"] - 1) < 1e-9 and vals["null"] == 0.0
        rows.append(dict(dose=a, **vals))
    return ok, rows


def mean_z_by_key(probe, chunks, dev):
    acc = {}
    for c in chunks:
        _, rec = probe.run(c["ids"].to(dev), record=True)
        s, n = acc.get(c["key"], (None, 0))
        part = {li: z.sum(0) for li, z in rec["z"].items()}
        acc[c["key"]] = (part if s is None else {li: s[li] + part[li] for li in part}, n + c["ids"].shape[0])
    return {k: {li: v / n for li, v in s.items()} for k, (s, n) in acc.items()}


def accuracy(task, probe, chunks, dev, WU, n_vocab):
    hit, tot = 0.0, 0
    for c in chunks:
        ids = c["ids"].to(dev)
        resid, _ = probe.run(ids)
        h = probe.lnf(resid)
        if task.startswith("induction"):
            p = IND_POS_T.to(dev)
            lg = h[:, p] @ WU[:n_vocab].T
            hit += float((lg.argmax(-1) == ids[:, p + 1]).float().sum())
            tot += lg.shape[0] * lg.shape[1]
        else:
            y = readout(task, c, h, WU, None)
            hit += float((y > 0).float().sum())
            tot += y.shape[0]
    return hit / tot


def select(task, probe, chunks, mz, dev, WU, wmean):
    L, H = probe.L, probe.H
    e2 = np.zeros((L, H))
    e1 = np.zeros((L, H))
    n = 0
    for c in chunks:
        ids = c["ids"].to(dev)
        resid, rec = probe.run(ids, record=True)
        mu, sd = probe.stats(resid)
        y0 = readout(task, c, probe.ln_frozen(resid, mu, sd), WU, wmean)
        m = mz[c["key"]]
        for li in range(L - 1):
            for h in range(H):
                yf = readout(task, c, probe.ln_frozen(resid + probe.delta(rec, m, [(li, h)]), mu, sd), WU, wmean)
                d = (yf - y0).double().cpu().numpy()
                e2[li, h] += float((d * d).sum())
                e1[li, h] += float(d.sum())
        n += y0.shape[0]
    e2 /= n
    e1 /= n
    flat = [(e2[li, h], li, h) for li in range(L - 1) for h in range(H)]
    flat.sort(reverse=True)
    top = [(li, h) for _, li, h in flat[:K_HEADS]]
    jflat = [(-e1[li, h], li, h) for li in range(L - 1) for h in range(H)]
    jflat.sort(reverse=True)
    joint = [(li, h) for _, li, h in jflat[:K_JOINT]]
    return top, joint, dict(e2=e2.tolist(), e1=e1.tolist())


def null_gate(task, probe, chunks, mz, dev, WU, wmean):
    L, H = probe.L, probe.H
    err, scale = 0.0, 0.0
    for c in chunks[:2]:
        ids = c["ids"].to(dev)
        resid, rec = probe.run(ids, record=True)
        m = mz[c["key"]]
        for h in sorted({0, H - 1}):
            heads = [(L - 1, h)]
            yll = readout(task, c, probe.lnf(resid + probe.delta(rec, m, heads)), WU, wmean)
            rf, _ = probe.run(ids, ablate={L - 1: [h]}, mean_z=m)
            yfu = readout(task, c, probe.lnf(rf), WU, wmean)
            err = max(err, float((yfu - yll).abs().max()))
        scale = max(scale, float(readout(task, c, probe.lnf(resid), WU, wmean).std()))
    return err, scale


def measure(task, probe, chunks, mz, dev, WU, wmean, headsets, skip=False):
    L = probe.L
    keys = ("d", "r", "rln", "rmu", "rsg", "rblk", "yc", "cl")
    acc = [{k: [] for k in keys} for _ in headsets]
    book = [0.0 for _ in headsets]
    parity = 0.0
    for c in chunks:
        ids = c["ids"].to(dev)
        m = mz[c["key"]]
        resid, rec = probe.run(ids, record=True)
        mu, sd = probe.stats(resid)
        yc = readout(task, c, probe.lnf(resid), WU, wmean)
        yp = readout(task, c, probe.ln_frozen(resid, mu, sd), WU, wmean)
        parity = max(parity, float((yc - yp).abs().max()))
        cl = clusters(task, c)
        for i, heads in enumerate(headsets):
            ab = {}
            for li, h in heads:
                ab.setdefault(li, []).append(h)
            lmin = min(ab)
            rf = resid + probe.delta(rec, m, heads)
            yfr = readout(task, c, probe.ln_frozen(rf, mu, sd), WU, wmean)
            ysg = readout(task, c, probe.ln_sigma(rf, sd), WU, wmean)
            yll = readout(task, c, probe.lnf(rf), WU, wmean)
            full, _ = probe.run(ids, ablate=ab, mean_z=m)
            yfu = readout(task, c, probe.lnf(full), WU, wmean)
            cz = {li: rec["z"][li] for li in range(lmin + (2 if skip else 1), L)}
            cm = {li: rec["mlp"][li] for li in range(lmin + (1 if probe.parallel else 0), L)}
            clamped, _ = probe.run(ids, ablate=ab, mean_z=m, clamp_z=cz, clamp_mlp=cm)
            ycl = readout(task, c, probe.lnf(clamped), WU, wmean)
            book[i] = max(book[i], float((ycl - yll).abs().max()))
            g = lambda t: t.double().cpu().numpy()
            a = acc[i]
            a["d"].append(g(yfr - yc))
            a["r"].append(g(yfu - yfr))
            a["rln"].append(g(yll - yfr))
            a["rmu"].append(g(ysg - yfr))
            a["rsg"].append(g(yll - ysg))
            a["rblk"].append(g(yfu - yll))
            a["yc"].append(g(yc))
            a["cl"].append(cl)
    out = [{k: np.concatenate(v) for k, v in a.items()} for a in acc]
    return out, book, parity


def head_row(x, heads, book):
    d, r = x["d"], x["r"]
    ed2 = float(np.mean(d * d))
    vy = float(np.var(x["yc"]))
    c = lambda v: float(np.mean(d * v)) / ed2 if ed2 > 0 else 0.0
    return dict(
        heads=[list(h) for h in heads],
        rho=corr(d, r), rho_ln=corr(d, x["rln"]), rho_blocks=corr(d, x["rblk"]),
        c_dr=c(r), c_dr_ln=c(x["rln"]), c_dr_ln_mu=c(x["rmu"]), c_dr_ln_sigma=c(x["rsg"]), c_dr_blocks=c(x["rblk"]),
        e_dr=float(np.mean(d * r)), e_dr_ln=float(np.mean(d * x["rln"])), e_dr_blocks=float(np.mean(d * x["rblk"])),
        mean_d=float(d.mean()), mean_r=float(r.mean()), mean_r_ln=float(x["rln"].mean()),
        mean_r_blocks=float(x["rblk"].mean()),
        kappa=-(2 * float(np.mean(d * r)) + float(np.mean(r * r))) / ed2 if ed2 > 0 else None,
        damage_frozen=ed2 / vy if vy > 0 else 0.0,
        bookkeeping_err=book, n=int(d.shape[0]),
    )


def joint_row(x):
    d, r, rln, cl = x["d"], x["r"], x["rln"], x["cl"]
    comp = -float(r.sum()) / float(d.sum()) if d.sum() != 0 else None
    share = float(rln.sum()) / float(r.sum()) if r.sum() != 0 else None
    ids = np.unique(cl)
    idx = {k: np.where(cl == k)[0] for k in ids}
    sd = np.array([d[idx[k]].sum() for k in ids])
    sr = np.array([r[idx[k]].sum() for k in ids])
    rng = np.random.default_rng(DATA_SEED)
    bs = []
    for _ in range(BOOT):
        j = rng.integers(0, len(ids), len(ids))
        den = sd[j].sum()
        if den != 0:
            bs.append(-sr[j].sum() / den)
    lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else (None, None)
    return dict(comp_mean=comp, comp_ci=[lo, hi], share_ln=share)


def summarise(rows):
    keep = [r for r in rows if r["damage_frozen"] >= FLOOR]
    out = dict(n_heads=len(rows), n_in_domain=len(keep), in_domain=len(keep) >= MIN_HEADS)
    for k in ("rho", "rho_ln", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_ln_mu", "c_dr_ln_sigma", "c_dr_blocks"):
        out[k] = float(np.median([r[k] for r in keep])) if keep else None
    edr = sum(r["e_dr"] for r in keep)
    out["share_ln"] = sum(r["e_dr_ln"] for r in keep) / edr if keep and edr < 0 else None
    return out


def tail(y):
    y = np.asarray(y, float)
    dev2 = (y - y.mean()) ** 2
    k = max(1, len(y) // 100)
    share = float(np.sort(dev2)[::-1][:k].sum() / dev2.sum()) if dev2.sum() > 0 else 0.0
    return share, {str(q): float(np.quantile(y, q)) for q in (0, 0.01, 0.5, 0.99, 1)}


def analyse_model(model, enc, data, dev, meta, tasks=TASKS):
    t0 = time.time()
    probe = Probe(model)
    WU = probe.WU
    wmean = WU[:enc.n_vocab].mean(0)
    recs = []
    try:
        for task in tasks:
            sel, mu, ev = data[task]["sel"], data[task]["mu"], data[task]["ev"]
            mz = mean_z_by_key(probe, mu, dev)
            acc = accuracy(task, probe, ev, dev, WU, enc.n_vocab)
            top, joint, sel_info = select(task, probe, sel, mz, dev, WU, wmean)
            nerr, nscale = null_gate(task, probe, sel, mz, dev, WU, wmean)
            headsets = [[h] for h in top] + [joint]
            xs, book, parity = measure(task, probe, ev, mz, dev, WU, wmean, headsets)
            sdy = float(np.std(xs[0]["yc"]))
            tol = TOL_REL * (1 + sdy)
            rows = [head_row(x, hs, b) for x, hs, b in zip(xs[:-1], headsets[:-1], book[:-1])]
            jr = head_row(xs[-1], headsets[-1], book[-1])
            jr.update(joint_row(xs[-1]))
            gates = dict(tol=tol, parity_err=parity, null_err=nerr, null_scale=nscale, book_max=max(book),
                         accuracy=acc, acc_threshold=ACC_GATE[task])
            null_ok = nerr <= TOL_REL * (1 + nscale) if probe.parallel else None
            gates["null_pass"] = null_ok
            gates["pipeline_pass"] = bool(parity <= tol and max(book) <= tol and null_ok is not False)
            gates["acc_pass"] = bool(acc >= ACC_GATE[task])
            share, qs = tail(xs[0]["yc"])
            gates["tail_share"] = share
            gates["tail_pass"] = bool(share <= TAIL_MAX)
            recs.append(dict(meta, task=task, gates=gates, heads=rows, joint=jr, summary=summarise(rows),
                             y_clean_mean=float(np.mean(xs[0]["yc"])), y_clean_sd=sdy, y_clean_quantiles=qs,
                             task_sha256=data["sha256_task"][task],
                             selection=dict(top=[list(h) for h in top], joint=[list(h) for h in joint]),
                             selection_scores=sel_info, seconds=time.time() - t0))
    finally:
        probe.close()
    return recs


def load(repo, step, dev, attn="eager"):
    import transformers
    from transformers import GPTNeoXForCausalLM
    kw = dict(revision=f"step{step}", attn_implementation=attn)
    kw["dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"] = torch.float32
    if importlib.util.find_spec("accelerate") is not None:
        kw["device_map"] = {"": str(dev)}
    model = GPTNeoXForCausalLM.from_pretrained(repo, **kw)
    return model.float().to(dev).eval()


def commit_sha(repo, step):
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo, revision=f"step{step}").sha
    except Exception as e:
        return f"unknown: {e!r}"


def purge(repo, step):
    from huggingface_hub import scan_cache_dir
    info = scan_cache_dir()
    hashes = [rv.commit_hash for r in info.repos if r.repo_id == repo for rv in r.revisions]
    if hashes:
        info.delete_revisions(*hashes).execute()
    return hashes


def environment(dev):
    import transformers
    return dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__,
                numpy=np.__version__, platform=platform.platform(), device=str(dev),
                gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                hip=getattr(torch.version, "hip", None), cuda=torch.version.cuda)


def env_check(dev):
    print(json.dumps(environment(dev), indent=1))
    g = torch.Generator().manual_seed(0)
    a = torch.randn(512, 2048, generator=g, dtype=torch.float64)
    b = torch.randn(2048, 2048, generator=g, dtype=torch.float64)
    ref = a @ b
    got = (a.float().to(dev) @ b.float().to(dev)).double().cpu()
    err = float(((got - ref).abs().max() / ref.abs().max()))
    print("fp32 matmul rel err vs fp64 cpu: %.2e" % err, "OK" if err < 1e-5 else "TOO LARGE")
    return err < 1e-5


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("record") == "run":
                    keys.add((r["repo"], r["step"], r["task"]))
    return keys


def append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def setup_torch():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def selftest():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    setup_torch()
    dev = torch.device("cpu")
    ok, cal = stat_gate()
    print("stat gate", ok)
    allok = ok
    out = []
    for parallel in (True, False):
        for scale in (1.0, 8.0):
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
            enc = Enc(None, n_vocab=256, bos=0)
            data = build_data(enc, (130, 256))
            meta = dict(record="run", repo=f"selftest-parallel{int(parallel)}-scale{scale}", step=0, params=0)
            for rec in analyse_model(model, enc, data, dev, meta):
                g = rec["gates"]
                good = g["pipeline_pass"] and (g["null_pass"] if parallel else g["null_err"] > g["tol"])
                allok &= good
                out.append(rec)
                print(rec["repo"], rec["task"], "ok" if good else "FAIL",
                      "book %.2e parity %.2e null %.2e tol %.2e" % (g["book_max"], g["parity_err"], g["null_err"], g["tol"]),
                      "rho %.3f rho_blk %.3f c_blk %.3f in_domain %d" % (rec["summary"]["rho"], rec["summary"]["rho_blocks"],
                                                                     rec["summary"]["c_dr_blocks"], rec["summary"]["n_in_domain"]))
            probe = Probe(model)
            try:
                task = "ioi"
                mz = mean_z_by_key(probe, data[task]["mu"], dev)
                wm = probe.WU[:enc.n_vocab].mean(0)
                hs = [[(0, 0)], [(0, 1), (1, 2), (2, 3)]]
                _, book_ok, _ = measure(task, probe, data[task]["ev"], mz, dev, probe.WU, wm, hs)
                _, book_bad, _ = measure(task, probe, data[task]["ev"], mz, dev, probe.WU, wm, hs, skip=True)
            finally:
                probe.close()
            sens = max(book_ok) < 1e-4 and min(book_bad) > 1e-3
            allok &= sens
            print("  bookkeeping sensitivity", "ok" if sens else "FAIL", book_ok, book_bad)
    print("SELFTEST", "PASS" if allok else "FAIL")
    return allok, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", action="append", choices=["A", "B", "C"], default=[])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--out", default=os.path.join("results", "round17_pythia_v2.jsonl"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--purge-cache", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-out", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--env", action="store_true")
    ap.add_argument("--attn", default="eager", choices=["eager", "sdpa"])
    a = ap.parse_args()
    if a.selftest:
        ok, recs = selftest()
        if a.selftest_out:
            for r in recs:
                append(a.selftest_out, r)
        sys.exit(0 if ok else 1)
    jobs = []
    for t in a.tier:
        jobs += plan(t)
    for s in a.only:
        repo, step = s.split("@")
        jobs.append((repo, int(step)))
    seen = set()
    jobs = [j for j in jobs if not (j in seen or seen.add(j))]
    if a.env:
        setup_torch()
        dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
        sys.exit(0 if env_check(dev) else 1)
    if a.list or not jobs:
        for j in jobs:
            print(f"{j[0]}@{j[1]}")
        print(len(jobs), "jobs")
        return
    setup_torch()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m", revision="step143000")
    enc = Enc(tok)
    data = build_data(enc, IND_RANGE)
    print("induction word pool", data["pool_size"], "tokens; task sha256", data["sha256_task"], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    ok, cal = stat_gate()
    append(a.out, dict(record="header", protocol=PROTOCOL, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                       env=environment(dev), attn=a.attn, stat_gate=dict(ok=ok, rows=cal), data_sha256=data["sha256"],
                       names=data["names"], places=data["places"], objects=data["objects"],
                       tasks=list(TASKS), task_sha256=data["sha256_task"], induction_pool_size=data["pool_size"],
                       induction_pool_sha256=data["pool_sha256"], tail_max=TAIL_MAX,
                       constants=dict(K_HEADS=K_HEADS, K_JOINT=K_JOINT, DATA_SEED=DATA_SEED, HALF=HALF,
                                      IND_RANGE=IND_RANGE, N_IND=N_IND, N_IOI=N_IOI, FLOOR=FLOOR,
                                      MIN_HEADS=MIN_HEADS, TOL_REL=TOL_REL, ACC_GATE=ACC_GATE, BOOT=BOOT)))
    if not ok:
        print("statistic gate failed; nothing is read")
        sys.exit(1)
    done = done_keys(a.out)
    for k, (repo, step) in enumerate(jobs):
        todo = [t for t in TASKS if (repo, step, t) not in done]
        if not todo:
            print(f"[{k + 1}/{len(jobs)}] skip {repo}@{step}")
            continue
        print(f"[{k + 1}/{len(jobs)}] {repo}@{step}", flush=True)
        t0 = time.time()
        try:
            model = load(repo, step, dev, a.attn)
        except Exception as e:
            append(a.out, dict(record="missing", repo=repo, step=step, error=repr(e)))
            print("  MISSING", repr(e))
            continue
        cfg = model.config
        meta = dict(record="run", repo=repo, step=step, params=int(sum(p.numel() for p in model.parameters())),
                    n_layers=cfg.num_hidden_layers, n_heads=cfg.num_attention_heads, d_model=cfg.hidden_size,
                    parallel=bool(cfg.use_parallel_residual), attn=a.attn,
                    load_device_map=importlib.util.find_spec("accelerate") is not None,
                    hidden_dropout=getattr(cfg, "hidden_dropout", None),
                    attention_dropout=getattr(cfg, "attention_dropout", None),
                    commit=commit_sha(repo, step), data_sha256=data["sha256"],
                    tie_word_embeddings=bool(getattr(cfg, "tie_word_embeddings", False)),
                    unembed_shares_embed=bool(model.get_output_embeddings().weight.data_ptr()
                                              == model.get_input_embeddings().weight.data_ptr()))
        try:
            recs = analyse_model(model, enc, data, dev, meta, todo)
        except Exception as e:
            append(a.out, dict(record="error", repo=repo, step=step, error=repr(e)))
            print("  ERROR", repr(e))
            recs = []
        for r in recs:
            append(a.out, r)
            s, g = r["summary"], r["gates"]
            print(f"  {r['task']:11s} pipe={g['pipeline_pass']} acc={g['accuracy']:.3f} tail={g['tail_share']:.2f} "
                  f"rho={s['rho']} rho_blk={s['rho_blocks']} c_blk={s['c_dr_blocks']} "
                  f"comp_joint={r['joint']['comp_mean']}", flush=True)
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if a.purge_cache:
            purge(repo, step)
        print(f"  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
