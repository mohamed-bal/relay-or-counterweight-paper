import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V = 32
HALF = 16
T = 2 * HALF
D = 64
H = 4
DH = D // H
L = 3
DMLP = 128


def batch(rng, n):
    first = rng.integers(0, V, size=(n, HALF))
    seq = np.concatenate([first, first], 1)
    return torch.tensor(seq, dtype=torch.long)


def batch_multi(rng, n):
    task = rng.integers(0, 3, size=n)
    first = rng.integers(0, V - 3, size=(n, HALF))
    first[:, 0] = V - 3 + task
    body = first[:, 1:]
    second = np.empty_like(first)
    second[:, 0] = first[:, 0]
    rev = body[:, ::-1]
    shift = (body + 1) % (V - 3)
    second[:, 1:] = np.where(task[:, None] == 0, body, np.where(task[:, None] == 1, rev, shift))
    return torch.tensor(np.concatenate([first, second], 1), dtype=torch.long)


class Block(nn.Module):
    def __init__(self, use_ln):
        super().__init__()
        self.use_ln = use_ln
        self.ln1 = nn.LayerNorm(D) if use_ln else nn.Identity()
        self.ln2 = nn.LayerNorm(D) if use_ln else nn.Identity()
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.o = nn.Parameter(torch.randn(H, DH, D) / math.sqrt(D))
        self.m1 = nn.Linear(D, DMLP)
        self.m2 = nn.Linear(DMLP, D)

    def heads(self, x):
        n = x.shape[0]
        a = self.ln1(x)
        q = self.q(a).view(n, T, H, DH).transpose(1, 2)
        k = self.k(a).view(n, T, H, DH).transpose(1, 2)
        v = self.v(a).view(n, T, H, DH).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(DH)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        z = att @ v
        return torch.einsum("nhtd,hde->nhte", z, self.o)

    def mlp(self, x):
        return self.m2(F.gelu(self.m1(self.ln2(x))))


class Model(nn.Module):
    def __init__(self, use_ln=True, n_layers=L):
        super().__init__()
        self.use_ln = use_ln
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Parameter(torch.randn(T, D) * 0.02)
        self.blocks = nn.ModuleList([Block(use_ln) for _ in range(n_layers)])
        self.lnf = nn.LayerNorm(D) if use_ln else nn.Identity()
        self.unemb = nn.Linear(D, V, bias=False)

    def forward(self, tok, head_drop=0.0, res_drop=0.0, gen=None, override=None, clamp=None):
        x = self.emb(tok) + self.pos
        writes = {}
        for li, blk in enumerate(self.blocks):
            hw = blk.heads(x)
            if override is not None and ("head", li) in override:
                hw = override[("head", li)](hw)
            if clamp is not None and ("heads", li) in clamp:
                hw = clamp[("heads", li)]
            if head_drop > 0:
                keep = (torch.rand(hw.shape[0], H, 1, 1, generator=gen) > head_drop).float() / (1 - head_drop)
                hw = hw * keep
            att_out = hw.sum(1)
            if res_drop > 0:
                att_out = F.dropout(att_out, res_drop, True)
            writes[("heads", li)] = hw
            x = x + att_out
            mo = blk.mlp(x)
            if clamp is not None and ("mlp", li) in clamp:
                mo = clamp[("mlp", li)]
            if res_drop > 0:
                mo = F.dropout(mo, res_drop, True)
            writes[("mlp", li)] = mo
            x = x + mo
        return x, writes

    def logits(self, resid, ln_stats=None):
        if not self.use_ln:
            return self.unemb(resid)
        if ln_stats is None:
            return self.unemb(self.lnf(resid))
        mu, sd = ln_stats
        return self.unemb((resid - mu) / sd * self.lnf.weight + self.lnf.bias)

    def ln_stats(self, resid):
        mu = resid.mean(-1, keepdim=True)
        sd = torch.sqrt(resid.var(-1, unbiased=False, keepdim=True) + self.lnf.eps)
        return mu, sd


def margin(logits, tok):
    tgt = tok[:, HALF:]
    lg = logits[:, HALF - 1:T - 1]
    correct = lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return (correct - lg.mean(-1)).reshape(-1)


def accuracy(model, tok):
    with torch.no_grad():
        resid, _ = model(tok)
        lg = model.logits(resid)[:, HALF - 1:T - 1]
        return float((lg.argmax(-1) == tok[:, HALF:]).float().mean())


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum()) / den if den > 0 else 0.0


def measure_head(model, tok, li, hi, mean_hw):
    with torch.no_grad():
        resid, writes = model(tok)
        y_clean = margin(model.logits(resid), tok)
        stats = model.ln_stats(resid) if model.use_ln else None
        resid_frozen = resid + (mean_hw[hi] - writes[("heads", li)][:, hi])
        y_frozen = margin(model.logits(resid_frozen, stats), tok)
        y_lnlive = margin(model.logits(resid_frozen), tok)

        def repl(hw):
            hw = hw.clone()
            hw[:, hi] = mean_hw[hi]
            return hw

        resid_full, _ = model(tok, override={("head", li): repl})
        y_full = margin(model.logits(resid_full), tok)
        clamp = {k: w for k, w in writes.items() if k[1] > li or k == ("mlp", li)}
        resid_clamped, _ = model(tok, override={("head", li): repl}, clamp=clamp)
        bookkeeping = float((margin(model.logits(resid_clamped), tok) - y_lnlive).abs().max())
    d = (y_frozen - y_clean).numpy()
    r = (y_full - y_frozen).numpy()
    r_ln = (y_lnlive - y_frozen).numpy()
    r_blk = (y_full - y_lnlive).numpy()
    ed2 = float(np.mean(d * d))
    vy = float(np.var(y_clean.numpy()))
    return dict(
        layer=li, head=hi,
        rho=corr(d, r) if np.std(r) > 1e-7 * max(np.std(d), 1e-12) else 0.0,
        rho_blocks=corr(d, r_blk) if np.std(r_blk) > 1e-7 * max(np.std(d), 1e-12) else 0.0,
        c_dr=float(np.mean(d * r)) / ed2 if ed2 > 0 else 0.0,
        c_dr_ln=float(np.mean(d * r_ln)) / ed2 if ed2 > 0 else 0.0,
        c_dr_blocks=float(np.mean(d * r_blk)) / ed2 if ed2 > 0 else 0.0,
        damage_frozen=ed2 / vy if vy > 0 else 0.0,
        bookkeeping_err=bookkeeping,
    )


def head_means(model, tok):
    with torch.no_grad():
        _, writes = model(tok)
    return {li: writes[("heads", li)].mean(0) for li in range(len(model.blocks))}


def score_heads(model, tok_sel, tok_mu, tok_ev, top_k=4, layers=None):
    if layers is None:
        layers = range(len(model.blocks) - 1)
    means = head_means(model, tok_mu)
    with torch.no_grad():
        resid, writes = model(tok_sel)
        y0 = margin(model.logits(resid), tok_sel)
    dmg = []
    for li in layers:
        for hi in range(H):
            def repl(hw, hi=hi, li=li):
                hw = hw.clone()
                hw[:, hi] = means[li][hi]
                return hw
            with torch.no_grad():
                r2, _ = model(tok_sel, override={("head", li): repl})
                y1 = margin(model.logits(r2), tok_sel)
            dmg.append((float(((y1 - y0) ** 2).mean()), li, hi))
    dmg.sort(reverse=True)
    rows = [measure_head(model, tok_ev, li, hi, means[li]) for _, li, hi in dmg[:top_k]]
    return float(np.mean([r["rho"] for r in rows])), rows
