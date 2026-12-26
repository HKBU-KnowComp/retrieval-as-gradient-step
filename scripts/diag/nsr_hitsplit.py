"""Split each reader's test gain over the plain GPT into tokens where some retrieved neighbour holds
the target (gain attributable to retrieval) and tokens where none does (calibration of the GPT), per
slice. Uses the first 128 windows of each slice; writes runs/nsr_hitsplit.json."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from npscale.realtext import _autocast, load_corpus, load_rt_model
from npscale.rt_evidence import store_windows
from npscale.rt_nsr import NSR, ROOT, RT, NeighborStore, nsr_logprob
from npscale.rt_reader import STORE_PATHS, eval_slices

dev = "cuda"
names = sys.argv[1:] or ["nsr_r20M", "nsr_r20M_noprior", "nsr_r20M_topic", "nsr_r20M_topicredund"]
lm = None
readers = {}
for n in names:
    ck = torch.load(f"{ROOT}/runs/{n}/reader.pt", map_location=dev)
    lm = lm or load_rt_model(ck["run"], dev).half().eval()
    r = NSR(ck["d_lm"], ablate=ck.get("ablate", ()), hist=ck.get("hist", False)).to(dev).eval()
    r.load_state_dict(ck["reader"])
    readers[n] = r
res = {}
for lps, slices in (("knn_bma_dense_lps", ("wikipedia_val__fineweb", "fineweb_val__fineweb", "wikipedia_val__wikipedia")),
                    ("knn_bma_dense_code_lps", ("code_val__code", "code_val__fineweb", "fineweb_val__code"))):
    z = np.load(f"{ROOT}/runs/rt2B_r20M_s0/{lps}.npz")
    xs = eval_slices(z.files, 2e7, 512, 257)
    for sname in sorted({sl.split("__")[1] for sl in slices}):
        ns = NeighborStore(lm, store_windows(load_corpus(os.path.join(RT, STORE_PATHS[sname])), 2e7), dev)
        for sl in slices:
            if sl.split("__")[1] != sname:
                continue
            x = xs[sl][:128]
            lp = {n: [] for n in names}
            base, hits = [], []
            for s in range(0, len(x), 4):
                xb = torch.as_tensor(x[s:s + 4], device=dev)
                with torch.no_grad():
                    with _autocast(dev):
                        logits, h = lm(xb[:, :-1], return_hidden=True)
                    hf, lg, y = h.reshape(-1, h.shape[-1]), logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1)
                    q = hf.half() @ ns.store.proj
                    _, idx = ns.store.search_projected(q, 32)
                    feat, koff, vals = ns.features(q, idx, xb)
                    pos = torch.arange(xb.shape[1] - 1, device=dev).repeat(len(xb)) >= 63
                    base.append(torch.log_softmax(lg.float(), -1).gather(1, y[:, None]).squeeze(1)[pos].cpu())
                    hits.append((vals == y[:, None]).any(1)[pos].cpu())
                    for n, r in readers.items():
                        lp[n].append(nsr_logprob(r, lm, hf, lg, y, feat, koff, vals)[0][pos].cpu())
            b, hit = torch.cat(base).double(), torch.cat(hits)
            out = {"hit_share": float(hit.double().mean()), "base": float(-b.mean())}
            for n in names:
                g = torch.cat(lp[n]).double() - b
                out[n] = {"gain": float(-g.mean()), "gain_from_hits": float(-g[hit].sum() / len(g)),
                          "gain_from_misses": float(-g[~hit].sum() / len(g))}
            res[sl] = out
            print(sl, json.dumps(out), flush=True)
        del ns
        torch.cuda.empty_cache()
json.dump(res, open(f"{ROOT}/runs/nsr_hitsplit.json", "w"), indent=1)
