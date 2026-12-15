import argparse
import copy
import hashlib
import json
import math
import os
import platform
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = os.path.join(HERE, "R30_protocol.md")
HASHES = os.path.join(HERE, "R30_hashes.json")
HASHED_FILES = ("R30_protocol.md", "round30_screen.py")
DATA = os.path.join(HERE, "data", "r19_tokens")
REPO = "EleutherAI/pythia-70m"
STEPS = (1000, 0, 10000, 143000)
SELECT_STEP = 1000
DECISION_STEPS = (10000, 143000)
WIN = 128
N_DOCS = 256
N_CAL = 128
MB = 8
DOSES = (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)
BASE_FRAC = 0.1
N_ROT = 16
BLOCK_SEEDS = dict(confirm=dict(rot=8401, boot=8400), pilot=dict(rot=9401, boot=9400))
BOOT = 10000
MARGIN = 0.10
MIN_AGREE = 4
NULL_TOL = 1e-5
PREC_TOL = 1e-2
PATH_TOL = 1e-3
ROT_TOL = 1e-9
ROWS = 128
EOS = 0
DIGITS = 12
FAMILIES = ("mean", "mean_rot", "rot+1", "rot-1") + tuple(f"grad{a:+g}" for a in DOSES)


def environment(dev):
    import transformers
    return dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__,
                numpy=np.__version__, platform=platform.platform(), device=str(dev),
                gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                hip=getattr(torch.version, "hip", None), cuda=torch.version.cuda,
                hf_home=os.environ.get("HF_HOME"))


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def tensor_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def windows_from_tokens(arr, block):
    arr = np.asarray(arr)
    eos = np.flatnonzero(arr == EOS)
    starts = np.concatenate([[0], eos[:-1] + 1])
    lengths = eos - starts
    eligible = np.flatnonzero(lengths >= WIN)
    if len(eligible) < 2 * N_DOCS:
        raise RuntimeError("not enough complete documents of 128 tokens")
    pick = eligible[-N_DOCS:] if block == "confirm" else eligible[-2 * N_DOCS:-N_DOCS]
    win = np.stack([arr[starts[d]:starts[d] + WIN] for d in pick]).astype(np.int64)
    return dict(windows=win, doc_index=pick.tolist(), offsets=starts[pick].tolist(), sha256=sha_bytes(win.tobytes()),
                eligible_docs=int(len(eligible)))


def load_windows(block):
    meta = json.load(open(DATA + ".json", encoding="utf-8"))
    arr = np.load(DATA + ".npy", mmap_mode="r")
    out = windows_from_tokens(arr, block)
    out["source"] = dict(meta, file_sha256_recorded=meta.get("sha256"))
    return out


def load_model(step, dev):
    import transformers
    from transformers import GPTNeoXForCausalLM
    kw = dict(revision=f"step{step}", attn_implementation="eager")
    kw["dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"] = torch.float32
    model = GPTNeoXForCausalLM.from_pretrained(REPO, **kw)
    return model.float().to(dev).eval()


def commit_sha(step):
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(REPO, revision=f"step{step}").sha
    except Exception as e:
        return f"unknown: {e!r}"


class Probe:
    def __init__(self, model):
        cfg = model.config
        self.model = model
        self.base = model.gpt_neox
        self.L = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads
        self.D = cfg.hidden_size
        self.dh = self.D // self.H
        self.lnf = self.base.final_layer_norm
        self.WU = model.get_output_embeddings().weight
        self.Wo = [blk.attention.dense.weight for blk in self.base.layers]
        self.st = None
        self.handles = []
        for li, blk in enumerate(self.base.layers):
            self.handles.append(blk.attention.dense.register_forward_pre_hook(self._dense(li)))
            self.handles.append(blk.register_forward_hook(self._block(li)))
        self.handles.append(self.lnf.register_forward_pre_hook(self._final))

    def close(self):
        for h in self.handles:
            h.remove()

    def sl(self, h):
        return slice(h * self.dh, (h + 1) * self.dh)

    def _dense(self, li):
        def f(mod, args):
            st = self.st
            if st is None:
                return None
            z = args[0]
            st["z"][li] = z[:, -1].detach().clone()
            rep = st["zrep"].get(li)
            if rep is None:
                return None
            mask, val = rep
            z = z.clone()
            z[:, -1] = torch.where(mask, val.to(z.dtype), z[:, -1])
            return (z,) + tuple(args[1:])
        return f

    def _block(self, li):
        def f(mod, args, out):
            st = self.st
            if st is None:
                return None
            t = out[0] if isinstance(out, tuple) else out
            st["pre"][li] = t[:, -1].detach().clone()
            add = st["add"].get(li)
            if add is None:
                st["post"][li] = st["pre"][li]
                return None
            t = t.clone()
            t[:, -1] = t[:, -1] + add.to(t.dtype)
            st["post"][li] = t[:, -1].detach().clone()
            return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return f

    def _final(self, mod, args):
        if self.st is not None:
            self.st["R"] = args[0][:, -1].detach().clone()
        return None

    def run(self, ids, add=None, zrep=None):
        self.st = dict(z={}, pre={}, post={}, R=None, add=add or {}, zrep=zrep or {})
        try:
            self.base(input_ids=ids, use_cache=False)
            st = self.st
        finally:
            self.st = None
        return st


def np64(t):
    return t.detach().double().cpu().numpy()


def clean_pass(probe, win, dev, n_vocab):
    ids_all = torch.as_tensor(win[:, :WIN - 1])
    R, z, logits = [], {li: [] for li in range(probe.L)}, []
    for i in range(0, len(win), ROWS):
        ids = ids_all[i:i + ROWS].to(dev)
        st = probe.run(ids)
        R.append(st["R"])
        for li in range(probe.L):
            z[li].append(st["z"][li])
        lg = probe.lnf(st["R"]) @ probe.WU[:n_vocab].T
        logits.append(lg)
    R = torch.cat(R)
    lg = torch.cat(logits)
    true = torch.as_tensor(win[:, WIN - 1]).to(dev)
    masked = lg.clone()
    masked[torch.arange(len(win)), true] = -float("inf")
    wrong = masked.argmax(-1)
    return dict(R=np64(R), z={li: np64(torch.cat(v)) for li, v in z.items()}, true=np64(true).astype(int),
                wrong=np64(wrong).astype(int), correct=float((lg.argmax(-1) == true).float().mean()))


def readout_rows(probe, R, true, wrong):
    gam = np64(probe.lnf.weight)
    bet = np64(probe.lnf.bias)
    eps = float(probe.lnf.eps)
    WU = probe.WU
    du = np64(WU[torch.as_tensor(true)] - WU[torch.as_tensor(wrong)])
    sig = np.sqrt(R.var(-1) + eps)
    gd = gam * du
    w = (gd - gd.mean(-1, keepdims=True)) / sig[:, None]
    return dict(w=w, du=du, gam=gam, bet=bet, eps=eps)


def y_full(R, ro, idx):
    mu = R.mean(-1, keepdims=True)
    sd = np.sqrt(R.var(-1, keepdims=True) + ro["eps"])
    return np.sum(((R - mu) / sd * ro["gam"] + ro["bet"]) * ro["du"][idx], -1)


def gradients(model, probe, win, dev):
    out = []
    params = [p for p in model.parameters()]
    flags = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        for W in probe.Wo:
            W.requires_grad_(True)
        with torch.enable_grad():
            for b in range(N_CAL // MB):
                ids = torch.as_tensor(win[b * MB:(b + 1) * MB]).to(dev)
                for W in probe.Wo:
                    W.grad = None
                loss = model(input_ids=ids, labels=ids, use_cache=False).loss
                loss.backward()
                out.append([np64(W.grad) for W in probe.Wo])
    finally:
        for p, f in zip(params, flags):
            p.requires_grad_(f)
            p.grad = None
    G = np.array(out)
    return G - G.mean(0, keepdims=True), float(np.abs(G.mean(0)).max())


def rotate(delta, w, g):
    wn = w / np.linalg.norm(w, axis=-1, keepdims=True)
    par = np.sum(delta * wn, -1, keepdims=True) * wn
    perp = delta - par
    g = g - np.sum(g * wn, -1, keepdims=True) * wn
    gn = g / np.linalg.norm(g, axis=-1, keepdims=True)
    pn = np.linalg.norm(perp, axis=-1, keepdims=True)
    return par + pn * gn, (pn[..., 0] > 1e-12 * np.linalg.norm(delta, axis=-1)) & (np.linalg.norm(w, axis=-1) > 0)


def head_rows(probe, head, z_eval, zbar, ro_w, G, rng_seed, step, full):
    li, h = head
    s = probe.sl(h)
    Wo = np64(probe.Wo[li])[:, s]
    v = z_eval[li][:, s]
    n = len(v)
    writes = v @ Wo.T
    base = BASE_FRAC * math.sqrt(float(np.mean(np.sum(writes ** 2, -1))))
    mean_delta = (zbar[li][s] - v) @ Wo.T
    raw = -np.einsum("bdk,nk->bnd", G[:, li][:, :, s], v)
    rms = np.sqrt(np.mean(np.sum(raw ** 2, -1), 1))
    scale = np.where(rms > 0, base / np.where(rms > 0, rms, 1.0), 0.0)
    unit = raw * scale[:, None, None]
    rows = [("mean", 0, 1.0, mean_delta)]
    for a in DOSES if full else (-1.0, 1.0):
        rows += [(f"grad{a:+g}", b, a, a * unit[b]) for b in range(len(unit))]
    info = dict(head=[li, h], base=base, grad_scale=scale.tolist(), grad_rms_raw=rms.tolist(), informative=[])
    if full:
        rng = np.random.default_rng(np.random.SeedSequence([rng_seed, step, li, h]))
        gg = rng.normal(size=(len(unit), n, probe.D))
        gm = rng.normal(size=(N_ROT, n, probe.D))
        rot_err = 0.0
        ok_all = np.ones((len(unit), n), bool)
        for b in range(len(unit)):
            rot, ok = rotate(unit[b], ro_w, gg[b])
            ok_all[b] = ok
            rot_err = max(rot_err, rot_check(unit[b], rot, ro_w))
            rows += [("rot+1", b, 1.0, rot), ("rot-1", b, -1.0, -rot)]
        for k in range(N_ROT):
            rot, _ = rotate(mean_delta, ro_w, gm[k])
            rot_err = max(rot_err, rot_check(mean_delta, rot, ro_w))
            rows.append(("mean_rot", k, 1.0, rot))
        info["rotation_err"] = rot_err
        info["informative"] = ok_all.tolist()
    return rows, info


def rot_check(delta, rot, w):
    dn = np.linalg.norm(delta, axis=-1)
    de = np.abs(np.sum(delta * w, -1) - np.sum(rot * w, -1)) / (np.abs(np.sum(delta * w, -1)) + 1e-300)
    ne = np.abs(np.linalg.norm(rot, axis=-1) - dn) / np.where(dn > 0, dn, 1.0)
    de = np.where(np.abs(np.sum(delta * w, -1)) > 0, de, 0.0)
    return float(max(de.max(), ne.max()))


def run_rows(probe, ids, rows, dev, dtype=torch.float32):
    B = len(rows) + 1
    add = {}
    for j, (li, delta) in enumerate(rows):
        if li not in add:
            add[li] = torch.zeros(B, probe.D, dtype=dtype)
        add[li][j + 1] = torch.as_tensor(delta, dtype=dtype)
    add = {li: t.to(dev) for li, t in add.items()}
    st = probe.run(ids.expand(B, -1).to(dev), add=add)
    R = np64(st["R"])
    pre = {li: np64(t) for li, t in st["pre"].items()}
    post = {li: np64(t) for li, t in st["post"].items()}
    return R, pre, post


def effects(R, pre, post, rows, w, ro, i):
    out = np.zeros((len(rows), 3))
    yc = y_full(R[:1], ro, [i])[0]
    yk = y_full(R[1:], ro, [i] * len(rows))
    for j, (li, _) in enumerate(rows):
        k = j + 1
        realized = post[li][k] - pre[li][k]
        d = float(realized @ w)
        r = float(((R[k] - post[li][k]) - (R[0] - pre[li][0])) @ w)
        out[j] = (d, r, (yk[j] - yc) - d - r)
    return out


def measure_checkpoint(probe, win, dev, n_vocab, heads, null_head, rng_seed, step, sens=True, model64=None, log=print):
    t0 = time.time()
    cal, ev = win[:N_CAL], win[N_CAL:]
    cp_cal = clean_pass(probe, cal, dev, n_vocab)
    cp_ev = clean_pass(probe, ev, dev, n_vocab)
    zbar = {li: cp_cal["z"][li].mean(0) for li in range(probe.L)}
    ro_cal = readout_rows(probe, cp_cal["R"], cp_cal["true"], cp_cal["wrong"])
    sel = np.zeros((probe.L, probe.H))
    for li in range(probe.L):
        Wo = np64(probe.Wo[li])
        for h in range(probe.H):
            s = probe.sl(h)
            dl = np.sum(((zbar[li][s] - cp_cal["z"][li][:, s]) @ Wo[:, s].T) * ro_cal["w"], -1)
            sel[li, h] = float(np.mean(dl ** 2))
    G, gmean = gradients(probe.model, probe, cal, dev)
    ro = readout_rows(probe, cp_ev["R"], cp_ev["true"], cp_ev["wrong"])
    w = ro["w"]
    n = len(ev)
    full_heads = list(heads) + [null_head]
    sens_heads = [(li, h) for li in range(probe.L - 1) for h in range(probe.H)] if sens else []
    plan = []
    infos = {}
    for hd in full_heads:
        rows, info = head_rows(probe, hd, cp_ev["z"], zbar, w, G, rng_seed, step, True)
        plan.append((tuple(hd), rows))
        infos[str(tuple(hd))] = info
    for hd in sens_heads:
        if hd in [tuple(x) for x in full_heads]:
            continue
        rows, info = head_rows(probe, hd, cp_ev["z"], zbar, w, G, rng_seed, step, False)
        plan.append((hd, rows))
        infos[str(hd)] = info
    sums = {(hd, fam): np.zeros((n, 3)) for hd, rows in plan for fam in {r[0] for r in rows}}
    extra = {(hd, fam): np.zeros(n) for hd, _ in plan for fam in ("mean", "grad+1", "grad-1")}
    clean_dev = 0.0
    flat = [(hd, fam, b, a, d) for hd, rows in plan for fam, b, a, d in rows]
    ids_ev = torch.as_tensor(ev[:, :WIN - 1])
    for i in range(n):
        ids = ids_ev[i:i + 1]
        for j in range(0, len(flat), ROWS - 1):
            chunk = flat[j:j + ROWS - 1]
            rr = [(hd[0], d[i]) for hd, fam, b, a, d in chunk]
            R, pre, post = run_rows(probe, ids, rr, dev)
            clean_dev = max(clean_dev, float(np.abs(R[0] - cp_ev["R"][i]).max() / (np.abs(cp_ev["R"][i]).max() + 1e-30)))
            eff = effects(R, pre, post, rr, w[i], ro, i)
            for (hd, fam, b, a, d), (dd, r, x) in zip(chunk, eff):
                keep = True
                if fam in ("rot+1", "rot-1", "grad+1", "grad-1") and infos[str(hd)]["informative"]:
                    keep = infos[str(hd)]["informative"][b][i]
                if keep:
                    sums[(hd, fam)][i] += (dd * dd, r * r, dd * r)
                if (hd, fam) in extra:
                    extra[(hd, fam)][i] += x * x
        if i % 16 == 15:
            log(f"    step{step}: {i + 1}/{n} windows, {time.time() - t0:.0f}s")
    gates = dict(clean_consistency=clean_dev, grad_center_max=gmean,
                 rotation_err=max(v.get("rotation_err", 0.0) for v in infos.values()))
    gates["path"] = path_gate(probe, ev, dev, full_heads, zbar, cp_ev, ro)
    if model64 is not None:
        gates["precision"] = precision_gate(probe, model64, ev, dev, plan, ro)
    rec = dict(step=step, n_eval=n, correct=cp_ev["correct"], selection_scores=sel.tolist(),
               heads=[list(h) for h in heads], null_head=list(null_head),
               sums={f"{hd[0]},{hd[1]}|{fam}": v.tolist() for (hd, fam), v in sums.items()},
               ln_extra_sq={f"{hd[0]},{hd[1]}|{fam}": v.tolist() for (hd, fam), v in extra.items()},
               head_info=infos, gates=gates, seconds=time.time() - t0,
               true_tokens=cp_ev["true"].tolist(), wrong_tokens=cp_ev["wrong"].tolist())
    return rec


def path_gate(probe, ev, dev, heads, zbar, cp, ro):
    worst, scale = 0.0, 0.0
    for i in range(min(4, len(ev))):
        ids = torch.as_tensor(ev[i:i + 1, :WIN - 1])
        rows, zr = [], []
        for li, h in heads:
            s = probe.sl(h)
            Wo = np64(probe.Wo[li])[:, s]
            rows.append((li, (zbar[li][s] - cp["z"][li][i, s]) @ Wo.T))
        R, pre, post = run_rows(probe, ids, rows, dev)
        eff = effects(R, pre, post, rows, ro["w"][i], ro, i)
        tot_a = eff[:, 0] + eff[:, 1]
        rc = np64(probe.run(ids.to(dev))["R"])[0]
        for j, (li, h) in enumerate(heads):
            s = probe.sl(h)
            mask = torch.zeros(1, probe.D, dtype=torch.bool)
            mask[0, s] = True
            val = torch.as_tensor(zbar[li], dtype=torch.float32)[None]
            st = probe.run(ids.to(dev), zrep={li: (mask.to(dev), val.to(dev))})
            yb = float((np64(st["R"])[0] - rc) @ ro["w"][i])
            worst = max(worst, abs(yb - tot_a[j]))
        scale = max(scale, float(np.sqrt(np.mean(eff[:, 0] ** 2))))
    return dict(max_abs=worst, direct_rms=scale, rel=worst / scale if scale > 0 else None)


def precision_gate(probe, model64, ev, dev, plan, ro):
    p64 = Probe(model64)
    try:
        worst, ds = 0.0, []
        for i in range(min(2, len(ev))):
            ids = torch.as_tensor(ev[i:i + 1, :WIN - 1])
            rows = []
            for hd, rr in plan[:6]:
                for fam, b, a, d in rr:
                    if fam == "mean" or (b == 0 and fam in ("grad-0.25", "grad+0.25", "rot+1")):
                        rows.append((hd[0], d[i]))
            R, pre, post = run_rows(probe, ids, rows, dev)
            e32 = effects(R, pre, post, rows, ro["w"][i], ro, i)
            R, pre, post = run_rows(p64, ids, rows, torch.device("cpu"), torch.float64)
            e64 = effects(R, pre, post, rows, ro["w"][i], ro, i)
            worst = max(worst, float(np.abs(e32[:, 1] - e64[:, 1]).max()))
            ds += list(e64[:, 0])
        rms = float(np.sqrt(np.mean(np.square(ds))))
        return dict(max_abs_r=worst, direct_rms=rms, rel=worst / rms if rms > 0 else None)
    finally:
        p64.close()


def pooled(S):
    A, B2, X = S[..., 0], S[..., 1], S[..., 2]
    tot = A + B2
    C = np.where(tot > 0, -2 * X / np.where(tot > 0, tot, 1.0), np.nan)
    K = np.where(A > 0, (-2 * X - B2) / np.where(A > 0, A, 1.0), np.nan)
    return C, K


def rnd(x):
    return round(float(x), DIGITS)


def boot_counts(n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(BOOT, n))
    M = np.zeros((BOOT, n))
    np.add.at(M, (np.repeat(np.arange(BOOT), n), idx.ravel()), 1.0)
    return M


def fam_sum(rec, hd, fams):
    return sum(np.array(rec["sums"][f"{hd[0]},{hd[1]}|{f}"]) for f in fams)


def analyse(recs, block):
    by = {r["step"]: r for r in recs}
    out = dict(block=block, gates={}, steps={})
    seeds = BLOCK_SEEDS[block]
    ok = True
    missing = [s for s in STEPS if s not in by]
    if missing:
        out["H30_1"] = dict(verdict="INCONCLUSIVE_GATE", reason=f"missing steps {missing}")
        return out
    shas = [by[s]["commit"] for s in STEPS]
    th = [by[s]["tensor_sha256"] for s in STEPS]
    g = dict(revisions_known=all(isinstance(x, str) and not x.startswith("unknown") for x in shas),
             tensors_distinct=len(set(th)) == len(th), revisions_distinct=len(set(shas)) == len(shas),
             heads_fixed=all(by[s]["heads"] == by[SELECT_STEP]["heads"] for s in STEPS),
             same_windows=len({by[s]["windows_sha256"] for s in STEPS}) == 1)
    for s in STEPS:
        gg = by[s]["gates"]
        g[f"step{s}_rotation"] = gg["rotation_err"] <= ROT_TOL
        g[f"step{s}_path"] = gg["path"]["rel"] is not None and gg["path"]["rel"] <= PATH_TOL
        g[f"step{s}_precision"] = gg.get("precision", {}).get("rel") is not None and gg["precision"]["rel"] <= PREC_TOL
    out["gates"] = g
    ok = all(g.values())
    n = by[SELECT_STEP]["n_eval"]
    M = boot_counts(n, seeds["boot"])
    heads = [tuple(h) for h in by[SELECT_STEP]["heads"]]
    null = tuple(by[SELECT_STEP]["null_head"])
    for s in STEPS:
        rec = by[s]
        res = dict(per_head={}, families={})
        null_ok = True
        nd = fam_sum(rec, null, ("mean", "grad+1", "grad-1"))
        rms_d, rms_r = math.sqrt(nd[:, 0].sum()), math.sqrt(nd[:, 1].sum())
        null_ratio = rms_r / rms_d if rms_d > 0 else None
        null_ok = null_ratio is not None and null_ratio < NULL_TOL
        res["null"] = dict(head=list(null), ratio=null_ratio, passed=null_ok)
        g_grad = sum(fam_sum(rec, hd, ("grad+1", "grad-1")) for hd in heads)
        g_rot = sum(fam_sum(rec, hd, ("rot+1", "rot-1")) for hd in heads)
        Cg, Kg = pooled(g_grad.sum(0))
        Cr, Kr = pooled(g_rot.sum(0))
        bg = M @ g_grad
        br = M @ g_rot
        Cgb, Kgb = pooled(bg)
        Crb, _ = pooled(br)
        adv = rnd(Cg - Cr)
        advb = Cgb - Crb
        agree = 0
        for hd in heads:
            hg = fam_sum(rec, hd, ("grad+1", "grad-1")).sum(0)
            hr = fam_sum(rec, hd, ("rot+1", "rot-1")).sum(0)
            a = pooled(hg)[0] - pooled(hr)[0]
            agree += int(rnd(a) > 0)
            row = dict(advantage=float(a))
            for fam in FAMILIES:
                c, k = pooled(fam_sum(rec, hd, (fam,)).sum(0))
                row[fam] = dict(C=float(c), K=float(k))
            res["per_head"][f"{hd[0]},{hd[1]}"] = row
        res["advantage"] = dict(value=adv, lo=float(np.percentile(advb, 2.5)), hi=float(np.percentile(advb, 97.5)),
                                heads_positive=agree, C_grad=float(Cg), C_rot=float(Cr), K_grad=float(Kg), K_rot=float(Kr))
        res["screen_pass"] = bool(adv > MARGIN and rnd(res["advantage"]["lo"]) > 0 and agree >= MIN_AGREE)
        for fam, fams in (("mean", ("mean",)), ("grad_pm1", ("grad+1", "grad-1"))):
            S = sum(fam_sum(rec, hd, fams) for hd in heads)
            c, k = pooled(S.sum(0))
            cb, kb = pooled(M @ S)
            ci = [float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))]
            ki = [float(np.percentile(kb, 2.5)), float(np.percentile(kb, 97.5))]
            lab = ("OPPOSITION_WITHOUT_PROTECTION" if ci[0] > 0 and ki[1] < 0 else
                   "OPPOSITION_WITH_PROTECTION" if ci[0] > 0 and ki[0] > 0 else
                   "COOPERATION" if ci[1] < 0 else "UNRESOLVED")
            res["families"][fam] = dict(C=float(c), K=float(k), C_ci=ci, K_ci=ki, label=lab)
        sens = {}
        for key in rec["sums"]:
            hd, fam = key.split("|")
            if fam in ("mean", "grad+1", "grad-1"):
                sens.setdefault(hd, {})[fam] = np.array(rec["sums"][key]).sum(0)
        res["sensitivity"] = {hd: dict(mean=dict(zip(("C", "K"), map(float, pooled(v["mean"])))),
                                       grad_pm1=dict(zip(("C", "K"), map(float, pooled(v["grad+1"] + v["grad-1"])))))
                              for hd, v in sens.items()}
        res["ln_extra_rms_over_direct_rms"] = {
            k.split("|")[0] + "|" + k.split("|")[1]: (math.sqrt(sum(v)) / math.sqrt(np.array(rec["sums"][k])[:, 0].sum())
                                                     if np.array(rec["sums"][k])[:, 0].sum() > 0 else None)
            for k, v in rec["ln_extra_sq"].items() if tuple(map(int, k.split("|")[0].split(","))) in heads}
        out["steps"][str(s)] = res
        if s in DECISION_STEPS:
            ok = ok and null_ok
    if not ok:
        out["H30_1"] = dict(verdict="INCONCLUSIVE_GATE", failed=[k for k, v in g.items() if not v] +
                            [f"null step{s}" for s in DECISION_STEPS if not out["steps"][str(s)]["null"]["passed"]])
    else:
        passes = {s: out["steps"][str(s)]["screen_pass"] for s in DECISION_STEPS}
        out["H30_1"] = dict(verdict="PASS" if all(passes.values()) else "FAIL", per_step=passes)
    out["H30_2"] = {str(s): {f: out["steps"][str(s)]["families"][f]["label"] for f in ("mean", "grad_pm1")}
                    for s in DECISION_STEPS}
    return out


def strip(o):
    if isinstance(o, dict):
        return {str(k): strip(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.ndarray):
        return strip(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(strip(obj), fh, allow_nan=False)
    os.replace(tmp, path)


def select_heads(sel, L):
    sel = np.asarray(sel)
    return [(li, int(np.argmax(sel[li]))) for li in range(L - 1)], (L - 1, int(np.argmax(sel[L - 1])))


def tiny_model(seed, layers=4, scale=4.0):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    cfg = GPTNeoXConfig(vocab_size=96, hidden_size=64, num_attention_heads=4, num_hidden_layers=layers,
                        intermediate_size=256, max_position_embeddings=256, rotary_pct=0.25, use_parallel_residual=True,
                        hidden_dropout=0.0, attention_dropout=0.0, tie_word_embeddings=False, attn_implementation="eager")
    torch.manual_seed(seed)
    model = GPTNeoXForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for nme, p in model.named_parameters():
            if "layernorm" not in nme and "layer_norm" not in nme:
                p.mul_(scale)
    return model


def synthetic_tokens(n_docs=900, seed=3):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n_docs):
        parts.append(rng.integers(1, 96, size=int(rng.integers(60, 400))))
        parts.append(np.array([EOS]))
    return np.concatenate(parts).astype(np.uint16)


def selftest():
    torch.set_grad_enabled(False)
    ok = True

    def report(name, good):
        nonlocal ok
        print(f"{'PASS' if good else 'FAIL'}  {name}", flush=True)
        ok &= bool(good)

    S = np.zeros((5, 3))
    d = np.random.default_rng(0).normal(size=5)
    for r, c, k in ((-d, 1.0, 1.0), (-3 * d, 0.6, -3.0), (0 * d, 0.0, 0.0), (d, -1.0, -3.0)):
        S = np.stack([d * d, r * r, d * r], 1).sum(0)
        C, K = pooled(S)
        report(f"C and K formulas (C={c}, K={k})", abs(C - c) < 1e-12 and abs(K - k) < 1e-12)
    arr = synthetic_tokens()
    wa, wb = windows_from_tokens(arr, "confirm"), windows_from_tokens(arr, "pilot")
    good = wa["windows"].shape == (N_DOCS, WIN) and not set(wa["doc_index"]) & set(wb["doc_index"])
    good &= all(EOS not in row for row in wa["windows"]) and wa["doc_index"] == sorted(wa["doc_index"])
    report("windows: 256 complete documents, one window each, blocks disjoint, file order", good)
    dev = torch.device("cpu")
    model = tiny_model(1)
    probe = Probe(model)
    win = wa["windows"][:, :WIN] % 96
    ev = win[N_CAL:N_CAL + 6]
    cp = clean_pass(probe, ev, dev, 96)
    ro = readout_rows(probe, cp["R"], cp["true"], cp["wrong"])
    good = np.all(cp["true"] != cp["wrong"])
    report("wrong token differs from true token", good)
    yf = y_full(cp["R"], ro, list(range(len(ev))))
    lg = np64(probe.lnf(torch.as_tensor(cp["R"], dtype=torch.float32)) @ probe.WU.T)
    ref = lg[np.arange(len(ev)), cp["true"]] - lg[np.arange(len(ev)), cp["wrong"]]
    report("readout equals the logit contrast on the clean pass", np.allclose(yf, ref, atol=1e-4))
    rng = np.random.default_rng(1)
    i = 2
    rows = [(li, rng.normal(size=64) * 0.3) for li in range(probe.L)]
    R, pre, post = run_rows(probe, torch.as_tensor(ev[i:i + 1, :WIN - 1]), rows, dev)
    eff = effects(R, pre, post, rows, ro["w"][i], ro, i)
    yfro = lambda RR: (RR - RR.mean(-1, keepdims=True)) / np.sqrt(cp["R"][i].var() + ro["eps"]) * ro["gam"] @ ro["du"][i]
    tot = np.array([yfro(R[j + 1]) - yfro(R[0]) for j in range(len(rows))])
    report("d + r equals the frozen-scale readout change", np.allclose(eff[:, 0] + eff[:, 1], tot, atol=1e-5))
    report("last layer: r is exactly zero", eff[-1, 1] == 0.0 and abs(eff[-1, 0]) > 0)
    report("earlier layers: r is not zero", np.all(np.abs(eff[:-1, 1]) > 1e-6))
    R2, _, _ = run_rows(probe, torch.as_tensor(ev[i:i + 1, :WIN - 1]), rows[::-1] + rows, dev)
    report("clean row does not depend on batch composition", np.allclose(R2[0], R[0], atol=1e-5))
    wv = ro["w"][:3]
    delta = rng.normal(size=(3, 64))
    rot, inf = rotate(delta, wv, rng.normal(size=(3, 64)))
    report("rotation keeps direct effect and norm (< 1e-9)", rot_check(delta, rot, wv) < ROT_TOL and inf.all())
    same, _ = rotate(delta, wv, delta - np.sum(delta * wv, -1, keepdims=True) * wv / np.sum(wv * wv, -1, keepdims=True))
    report("rotation towards the original orthogonal part returns the original", np.allclose(same, delta, atol=1e-12))
    par = np.sum(delta * wv, -1, keepdims=True) * wv / np.sum(wv * wv, -1, keepdims=True)
    _, inf2 = rotate(par, wv, rng.normal(size=(3, 64)))
    report("zero orthogonal energy is flagged uninformative", not inf2.any())
    G, gmean = gradients(model, probe, win[:N_CAL], dev)
    report("gradient directions are centred over minibatches", float(np.abs(G.sum(0)).max()) < 1e-9 and G.shape[0] == N_CAL // MB)
    torch.set_grad_enabled(False)
    zb = {li: cp["z"][li].mean(0) for li in range(probe.L)}
    rows, info = head_rows(probe, (1, 2), cp["z"], zb, ro["w"], G, 5, 0, True)
    unit = [d for fam, b, a, d in rows if fam == "grad+1"]
    rms = [math.sqrt(float(np.mean(np.sum(u ** 2, -1)))) for u in unit]
    report("dose +1 has RMS equal to 10% of the clean head-write RMS", np.allclose(rms, info["base"]) and info["base"] > 0)
    report("rotation error of constructed controls < 1e-9", info["rotation_err"] < ROT_TOL)
    pg = path_gate(probe, ev, dev, [(0, 1), (1, 3), (2, 0), (3, 2)], {li: cp["z"][li].mean(0) for li in range(probe.L)}, cp, ro)
    report(f"mean ablation through z equals the block-output write (rel {pg['rel']:.1e})", pg["rel"] < PATH_TOL)
    m64 = copy.deepcopy(model).double()
    plan = [((1, 2), rows)]
    pr = precision_gate(probe, m64, ev, dev, plan, ro)
    report(f"fp32 vs fp64 response (rel {pr['rel']:.1e})", pr["rel"] < PREC_TOL)
    probe.close()
    t0 = time.time()
    small = small_run(arr_to_tiny(wa["windows"]), dev)
    report(f"end-to-end small run (4 checkpoints, {time.time() - t0:.0f}s): gates computed, verdict reachable",
           small["H30_1"]["verdict"] in ("PASS", "FAIL"))
    good = decision_fixtures()
    report("decision rule: PASS; FAIL on margin, on one decision step, on head agreement and on the bootstrap lower bound; INCONCLUSIVE on null, rotation, duplicate tensors and a missing step", good)
    json.dumps(strip(small), allow_nan=False)
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def arr_to_tiny(win):
    return np.where(win == EOS, 1, win % 96).astype(np.int64)


def selection_only(probe, win, dev, n_vocab):
    cal = win[:N_CAL]
    cp = clean_pass(probe, cal, dev, n_vocab)
    zbar = {li: cp["z"][li].mean(0) for li in range(probe.L)}
    ro = readout_rows(probe, cp["R"], cp["true"], cp["wrong"])
    sel = np.zeros((probe.L, probe.H))
    for li in range(probe.L):
        Wo = np64(probe.Wo[li])
        for h in range(probe.H):
            s = probe.sl(h)
            dl = np.sum(((zbar[li][s] - cp["z"][li][:, s]) @ Wo[:, s].T) * ro["w"], -1)
            sel[li, h] = float(np.mean(dl ** 2))
    return sel


def small_run(win, dev):
    global N_ROT, BOOT
    keep = (N_ROT, BOOT)
    N_ROT, BOOT = 2, 200
    try:
        w = np.concatenate([win[:N_CAL], win[N_CAL:N_CAL + 4]])
        recs = []
        heads = null = None
        for k, s in enumerate(STEPS):
            mdl = tiny_model(10 + k)
            pb = Probe(mdl)
            if heads is None:
                heads, null = select_heads(selection_only(pb, w, dev, 96), pb.L)
            rec = measure_checkpoint(pb, w, dev, 96, heads, null, 8401, s, sens=True, model64=copy.deepcopy(mdl).double(),
                                     log=lambda *a: None)
            pb.close()
            rec.update(commit=f"tiny{k}", tensor_sha256=tensor_hash(mdl), windows_sha256=sha_bytes(w.tobytes()))
            recs.append(rec)
        return analyse(recs, "confirm")
    finally:
        N_ROT, BOOT = keep


def decision_fixtures():
    global BOOT
    keep = BOOT
    BOOT = 400
    try:
        rng = np.random.default_rng(7)
        n = 32
        heads = [(li, 0) for li in range(5)]
        null = (5, 0)

        def rec(step, rho_grad, rho_rot, null_r=0.0, flip=0, rot_err=0.0):
            sums = {}
            for j, hd in enumerate(heads + [null]):
                for fam in FAMILIES:
                    d = rng.normal(size=(n, 4))
                    if hd == null:
                        r = null_r * d
                    elif fam.startswith("grad"):
                        r = (-rho_grad if j >= flip else rho_grad) * d + 0.05 * rng.normal(size=d.shape)
                    elif fam.startswith("rot"):
                        r = -rho_rot * d + 0.05 * rng.normal(size=d.shape)
                    else:
                        r = 0.5 * d
                    sums[f"{hd[0]},{hd[1]}|{fam}"] = np.stack([(d * d).sum(1), (r * r).sum(1), (d * r).sum(1)], 1).tolist()
            return dict(step=step, n_eval=n, heads=[list(h) for h in heads], null_head=list(null), sums=sums,
                        ln_extra_sq={}, commit=f"c{step}", tensor_sha256=f"t{step}", windows_sha256="w",
                        gates=dict(rotation_err=rot_err, path=dict(rel=0.0), precision=dict(rel=0.0)))

        def verdict(**kw):
            fail_step = kw.pop("fail_step", None)
            recs = []
            for s in STEPS:
                args = dict(kw)
                if s == fail_step:
                    args.update(rho_grad=0.1)
                recs.append(rec(s, **args))
            return analyse(recs, "confirm")["H30_1"]["verdict"]

        good = verdict(rho_grad=0.6, rho_rot=0.1) == "PASS"
        good &= verdict(rho_grad=0.6, rho_rot=0.55) == "FAIL"
        good &= verdict(rho_grad=0.6, rho_rot=0.1, flip=2) == "FAIL"
        good &= verdict(rho_grad=0.6, rho_rot=0.1, fail_step=143000) == "FAIL"
        good &= verdict(rho_grad=0.6, rho_rot=0.1, null_r=1e-3) == "INCONCLUSIVE_GATE"
        good &= verdict(rho_grad=0.6, rho_rot=0.1, rot_err=1e-6) == "INCONCLUSIVE_GATE"
        rs = [rec(s, 0.6, 0.1) for s in STEPS]
        rs[2]["tensor_sha256"] = rs[1]["tensor_sha256"]
        good &= analyse(rs, "confirm")["H30_1"]["verdict"] == "INCONCLUSIVE_GATE"
        good &= analyse([x for x in rs if x["step"] != 0], "confirm")["H30_1"]["verdict"] == "INCONCLUSIVE_GATE"
        def heavy(step):
            x = rec(step, 0.6, 0.1)
            for key in x["sums"]:
                hd, fam = key.split("|")
                v = np.zeros((n, 3))
                v[:, 0] = 1.0
                if fam.startswith("grad") and hd != "5,0":
                    v[:, 2] = -0.5
                    v[0] = (30.0, 0.0, 10.0)
                x["sums"][key] = v.tolist()
            return x

        res = analyse([heavy(s) for s in STEPS], "confirm")
        a = res["steps"]["10000"]["advantage"]
        good &= a["value"] > MARGIN and a["lo"] <= 0 and a["heads_positive"] == 5 and res["H30_1"]["verdict"] == "FAIL"
        return bool(good)
    finally:
        BOOT = keep


def sha(path):
    return sha_file(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--block", choices=["pilot", "confirm"], default=None)
    ap.add_argument("--steps", type=str, default=None)
    ap.add_argument("--limit-eval", type=int, default=None)
    ap.add_argument("--no-sens", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyse", type=str, default=None)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.analyse:
        recs = [json.loads(l) for l in open(a.analyse, encoding="utf-8") if l.strip()]
        head = [r for r in recs if r.get("record") == "header"]
        runs = [r for r in recs if r.get("record") == "step"]
        res = analyse(runs, head[-1]["block"])
        out = a.analyse.replace(".jsonl", "_analysis.json")
        write_json(res, out)
        print(json.dumps(strip(dict(H30_1=res["H30_1"], H30_2=res.get("H30_2"), gates=res["gates"],
                                    adv={k: v["advantage"] for k, v in res.get("steps", {}).items()})), indent=1))
        return
    if a.block is None:
        ap.print_help()
        return
    if a.block == "confirm":
        expected = json.load(open(HASHES))
        actual = {n: sha(os.path.join(HERE, n)) for n in HASHED_FILES}
        if expected != actual or a.limit_eval or a.steps or a.no_sens:
            print("confirmatory run refused: hash mismatch or a pilot-only option", json.dumps(dict(expected=expected, actual=actual)))
            sys.exit(2)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    if not selftest():
        print("selftest failed; nothing is measured")
        sys.exit(1)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(REPO, revision="step143000")
    n_vocab = len(tok)
    W = load_windows(a.block)
    win = W["windows"]
    if a.limit_eval:
        win = np.concatenate([win[:N_CAL], win[N_CAL:N_CAL + a.limit_eval]])
    out = a.out or os.path.join(HERE, "results", f"round30_screen_{a.block}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    steps = tuple(int(s) for s in a.steps.split(",")) if a.steps else STEPS
    seeds = BLOCK_SEEDS[a.block]
    hdr = dict(record="header", block=a.block, time=time.strftime("%Y-%m-%d %H:%M:%S"), env=environment(dev),
               hashes={n: sha(os.path.join(HERE, n)) for n in HASHED_FILES if os.path.exists(os.path.join(HERE, n))},
               n_vocab=n_vocab, windows_sha256=sha_bytes(win.tobytes()), doc_index=W["doc_index"], offsets=W["offsets"],
               eligible_docs=W["eligible_docs"], data=W["source"], seeds=seeds, limit_eval=a.limit_eval,
               sensitivity=not a.no_sens, steps=list(steps))
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(strip(hdr)) + "\n")
    done = {}
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            r = json.loads(l)
            if r.get("record") == "step" and r.get("windows_sha256") == hdr["windows_sha256"]:
                done[r["step"]] = r
    heads = null = None
    if SELECT_STEP in done:
        heads = [tuple(h) for h in done[SELECT_STEP]["heads"]]
        null = tuple(done[SELECT_STEP]["null_head"])
    order = [SELECT_STEP] + [s for s in steps if s != SELECT_STEP]
    for s in order:
        if s in done:
            print(f"step{s}: already measured")
            continue
        t0 = time.time()
        sha_c = commit_sha(s)
        model = load_model(s, dev)
        th = tensor_hash(model)
        prev = [r["tensor_sha256"] for r in done.values()]
        if th in prev:
            print(f"step{s}: tensors identical to an earlier checkpoint; stopping")
            sys.exit(3)
        probe = Probe(model)
        try:
            if heads is None:
                heads, null = select_heads(selection_only(probe, win, dev, n_vocab), probe.L)
                print("heads fixed at step1000:", heads, "null:", null, flush=True)
            m64 = copy.deepcopy(model).double().cpu()
            rec = measure_checkpoint(probe, win, dev, n_vocab, heads, null, seeds["rot"], s, sens=not a.no_sens, model64=m64)
        finally:
            probe.close()
        rec.update(record="step", commit=sha_c, tensor_sha256=th, windows_sha256=hdr["windows_sha256"], repo=REPO)
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(strip(rec)) + "\n")
        done[s] = rec
        g = rec["gates"]
        print(f"step{s}: {time.time() - t0:.0f}s correct {rec['correct']:.3f} path {g['path']['rel']} precision {g['precision']['rel']} "
              f"rotation {g['rotation_err']:.1e} clean {g['clean_consistency']:.1e}", flush=True)
        del model, m64
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if all(s in done for s in STEPS):
        res = analyse([done[s] for s in STEPS], a.block)
        write_json(res, out.replace(".jsonl", "_analysis.json"))
        print(json.dumps(strip(dict(H30_1=res["H30_1"], H30_2=res.get("H30_2"))), indent=1))


if __name__ == "__main__":
    main()
