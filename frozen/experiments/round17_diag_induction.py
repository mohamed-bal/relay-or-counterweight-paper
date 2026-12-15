import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
import round17_pythia as R


def main():
    repos = sys.argv[1:] or ["EleutherAI/pythia-14m@143000", "EleutherAI/pythia-14m-seed6@143000"]
    R.setup_torch()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m", revision="step143000")
    enc = R.Enc(tok)
    data = R.build_data(enc, R.IND_RANGE)
    out = {}
    for spec in repos:
        repo, step = spec.split("@")
        model = R.load(repo, int(step), dev)
        probe = R.Probe(model)
        WU = probe.WU
        wmean = WU[:enc.n_vocab].mean(0)
        norms = WU[:enc.n_vocab].norm(dim=-1).double().cpu().numpy()
        rows = []
        for c in data["induction_w"]["ev"]:
            ids = c["ids"].to(dev)
            resid, _ = probe.run(ids)
            h = probe.lnf(resid)
            p = R.IND_POS_T.to(dev)
            x = h[:, p]
            tgt = ids[:, p + 1]
            corr = (x * WU[tgt]).sum(-1)
            mean = x @ wmean
            lp = torch.log_softmax(x @ WU[:enc.n_vocab].T, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            rn = resid[:, p].norm(dim=-1)
            for i in range(x.shape[0]):
                for j in range(x.shape[1]):
                    t = int(tgt[i, j])
                    rows.append(dict(seq=int(c["cluster"][i]), pos=int(p[j]), tgt=t, tok=tok.decode([t]),
                                     y=float(corr[i, j] - mean[i, j]), logit=float(corr[i, j]), mean=float(mean[i, j]),
                                     logprob=float(lp[i, j]), wu_norm=float(norms[t]), resid_norm=float(rn[i, j])))
        probe.close()
        y = np.array([r["y"] for r in rows])
        lp = np.array([r["logprob"] for r in rows])
        order = np.argsort(-np.abs(y - np.median(y)))
        top = [rows[k] for k in order[:15]]
        dev2 = (y - y.mean()) ** 2
        share = float(np.sort(dev2)[::-1][: max(1, len(y) // 100)].sum() / dev2.sum())
        tgts = np.array([r["tgt"] for r in rows])
        out[spec] = dict(n=len(y), y_quantiles={q: float(np.quantile(y, q)) for q in (0, 0.01, 0.25, 0.5, 0.75, 0.99, 1)},
                         y_sd=float(y.std()), var_share_top1pct=share,
                         logprob_quantiles={q: float(np.quantile(lp, q)) for q in (0, 0.01, 0.5, 0.99, 1)},
                         wu_norm_vocab_quantiles={q: float(np.quantile(norms, q)) for q in (0, 0.01, 0.5, 0.99, 1)},
                         wu_norm_targets_quantiles={q: float(np.quantile(norms[tgts], q)) for q in (0, 0.5, 1)},
                         top_outliers=top)
        print(spec, "n", len(y), "sd %.2f" % y.std(), "top1%% var share %.3f" % share)
        print("  y quantiles", {k: round(v, 2) for k, v in out[spec]["y_quantiles"].items()})
        print("  logprob quantiles", {k: round(v, 3) for k, v in out[spec]["logprob_quantiles"].items()})
        print("  |W_U| vocab", {k: round(v, 2) for k, v in out[spec]["wu_norm_vocab_quantiles"].items()},
              "targets", {k: round(v, 2) for k, v in out[spec]["wu_norm_targets_quantiles"].items()})
        for r in top[:8]:
            print("  outlier seq %d pos %d tgt %d %r y %.1f logit %.1f mean %.1f logprob %.3f |W_U| %.2f |resid| %.1f"
                  % (r["seq"], r["pos"], r["tgt"], r["tok"], r["y"], r["logit"], r["mean"], r["logprob"], r["wu_norm"], r["resid_norm"]))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "round17_diag_induction.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
