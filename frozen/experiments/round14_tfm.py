import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from tfm_lab import HALF, T, V, Model, accuracy, batch, score_heads

torch.set_num_threads(4)

ARMS = {
    "NONE": dict(use_ln=True, head_drop=0.0, res_drop=0.0),
    "DROPHEAD": dict(use_ln=True, head_drop=0.2, res_drop=0.0),
    "RESDO": dict(use_ln=True, head_drop=0.0, res_drop=0.1),
    "NOLN": dict(use_ln=False, head_drop=0.0, res_drop=0.0),
}
SEEDS = range(1, 9)
STEPS = 2000
CHECKPOINTS = (100, 250, 500, 1000, 2000)
OUT = "/home/user/genesis/round14_tfm_runs.jsonl"


def summarize(rows):
    keys = ("rho", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks", "damage_frozen")
    out = {k: float(np.median([r[k] for r in rows])) for k in keys}
    out["bookkeeping_max"] = float(max(r["bookkeeping_err"] for r in rows))
    return out


def run(arm, seed):
    cfg = ARMS[arm]
    torch.manual_seed(1000 + seed)
    model = Model(cfg["use_ln"])
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    rng = np.random.default_rng(2000 + seed)
    gen = torch.Generator().manual_seed(3000 + seed)
    ev = np.random.default_rng(4000 + seed)
    tok_sel, tok_mu, tok_ev, tok_acc = batch(ev, 256), batch(ev, 256), batch(ev, 512), batch(ev, 512)
    traj = {}
    for step in range(1, STEPS + 1):
        tok = batch(rng, 64)
        model.train()
        resid, _ = model(tok, head_drop=cfg["head_drop"], res_drop=cfg["res_drop"], gen=gen)
        lg = model.logits(resid)[:, HALF - 1:T - 1]
        loss = F.cross_entropy(lg.reshape(-1, V), tok[:, HALF:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in CHECKPOINTS:
            model.eval()
            S, rows = score_heads(model, tok_sel, tok_mu, tok_ev)
            traj[step] = dict(acc=accuracy(model, tok_acc), **summarize(rows))
    model.eval()
    S, rows = score_heads(model, tok_sel, tok_mu, tok_ev)
    return dict(arm=arm, seed=seed, acc=accuracy(model, tok_acc), final=summarize(rows), heads=rows, traj=traj)


def main():
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            done.add((r["arm"], r["seed"]))
    order = [(a, s) for s in SEEDS for a in ARMS]
    t0 = time.time()
    for arm, seed in order:
        if (arm, seed) in done:
            continue
        r = run(arm, seed)
        with open(OUT, "a") as f:
            f.write(json.dumps(r, default=float) + "\n")
        fin = r["final"]
        print(arm, seed, "acc", round(r["acc"], 3), "rho", round(fin["rho"], 3), "ln", round(fin["c_dr_ln"], 3),
              "blk", round(fin["c_dr_blocks"], 3), "bk", fin["bookkeeping_max"], round(time.time() - t0), "s",
              flush=True)


if __name__ == "__main__":
    main()
