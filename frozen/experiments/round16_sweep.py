import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from tfm_lab import HALF, T, V, Model, accuracy, batch, batch_multi, score_heads

torch.set_num_threads(2)

CELLS = {
    "S3": dict(n_layers=3, multi=False),
    "S6": dict(n_layers=6, multi=False),
    "M3": dict(n_layers=3, multi=True),
    "M6": dict(n_layers=6, multi=True),
}
SEEDS = range(11, 16)
STEPS = 2000
OUT = "/home/user/genesis/round16_runs.jsonl"


def summarize(rows):
    keys = ("rho", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks", "damage_frozen")
    out = {k: float(np.median([r[k] for r in rows])) for k in keys}
    out["bookkeeping_max"] = float(max(r["bookkeeping_err"] for r in rows))
    return out


def run(cell, seed):
    cfg = CELLS[cell]
    make = batch_multi if cfg["multi"] else batch
    torch.manual_seed(1000 + seed)
    model = Model(True, n_layers=cfg["n_layers"])
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    rng = np.random.default_rng(2000 + seed)
    ev = np.random.default_rng(4000 + seed)
    tok_sel, tok_mu, tok_ev, tok_acc = make(ev, 256), make(ev, 256), make(ev, 512), make(ev, 512)
    for _ in range(STEPS):
        tok = make(rng, 64)
        resid, _ = model(tok)
        lg = model.logits(resid)[:, HALF - 1:T - 1]
        loss = F.cross_entropy(lg.reshape(-1, V), tok[:, HALF:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    _, rows = score_heads(model, tok_sel, tok_mu, tok_ev)
    return dict(cell=cell, seed=seed, acc=accuracy(model, tok_acc), final=summarize(rows), heads=rows)


def main():
    done = set()
    if os.path.exists(OUT):
        done = {(json.loads(l)["cell"], json.loads(l)["seed"]) for l in open(OUT)}
    t0 = time.time()
    for seed in SEEDS:
        for cell in CELLS:
            if (cell, seed) in done:
                continue
            r = run(cell, seed)
            with open(OUT, "a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            fin = r["final"]
            print(cell, seed, "acc", round(r["acc"], 3), "rho", round(fin["rho"], 3), "ln", round(fin["c_dr_ln"], 3),
                  "blk", round(fin["c_dr_blocks"], 3), "rho_blk", round(fin["rho_blocks"], 3),
                  round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
