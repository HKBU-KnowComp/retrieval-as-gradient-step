import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from npscale.rt_nsr import NSR, NeighborStore, ROOT, RT
from npscale.realtext import load_corpus, load_rt_model, _autocast
from npscale.rt_evidence import store_windows
from npscale.rt_reader import STORE_PATHS, eval_slices

dev = "cuda"
z = np.load(f"{ROOT}/runs/rt2B_r20M_s0/knn_bma_dense_lps.npz")
xs = eval_slices(z.files, 2e7, 512, 257)
names = ["nsr_r20M", "nsr_r20M_topicredund"]
readers = {}
for n in names:
    ck = torch.load(f"{ROOT}/runs/{n}/reader.pt", map_location=dev)
    lm = load_rt_model(ck["run"], dev).half().eval()
    r = NSR(ck["d_lm"], ablate=ck.get("ablate", ()), hist=ck.get("hist", False)).to(dev).eval()
    r.load_state_dict(ck["reader"])
    readers[n] = r
res = {}
for sname in ("fineweb",):
    ns = NeighborStore(lm, store_windows(load_corpus(os.path.join(RT, STORE_PATHS[sname])), 2e7), dev)
    for sl in ("wikipedia_val__" + sname,):
        x = xs[sl][:64]
        acc = {n: [] for n in names}
        for s in range(0, len(x), 4):
            xb = torch.as_tensor(x[s:s + 4], device=dev)
            with torch.no_grad(), _autocast(dev):
                logits, h = lm(xb[:, :-1], return_hidden=True)
            with torch.no_grad():
                hf = h.reshape(-1, h.shape[-1])
                q = hf.half() @ ns.store.proj
                _, idx = ns.store.search_projected(q, 32)
                feat, koff, vals = ns.features(q, idx, xb)
                lg = logits.reshape(-1, logits.shape[-1]).float()
                y = xb[:, 1:].reshape(-1)
                ls = F.log_softmax(lg, -1)
                stats = torch.stack([-(ls.exp() * ls).sum(-1), ls.max(-1).values], -1)
                vemb = lm.wte.weight[vals].float()
                for n, r in readers.items():
                    a, g, u = r(hf.float(), stats, feat, koff, vemb)
                    lp_lm = ls.gather(1, y[:, None]).squeeze(1)
                    lp_copy = torch.logsumexp(torch.where(vals == y[:, None], a, -1e4), -1)
                    gen = lg + u @ lm.wte.weight.float().T
                    lp_gen = F.log_softmax(gen, -1).gather(1, y[:, None]).squeeze(1)
                    lp = torch.logsumexp(torch.stack([g[:, 0] + lp_lm, g[:, 1] + lp_copy, g[:, 2] + lp_gen], -1), -1)
                    pos = torch.arange(256, device=dev).repeat(len(xb)) >= 63
                    acc[n].append(torch.stack([lp, lp_lm, lp_copy.clamp(min=-30), lp_gen, g.exp()[:, 0], g.exp()[:, 1],
                                               g.exp()[:, 2], feat[:, :, 2].max(1).values * 16,
                                               feat[:, 0, 0], (vals == y[:, None]).any(1).float(),
                                               g[:, 0] + lp_lm, g[:, 1] + lp_copy, g[:, 2] + lp_gen], -1)[pos].cpu())
        out = {}
        for n in names:
            m = torch.cat(acc[n]).double()
            out[n] = dict(zip(["lp", "lp_lm", "lp_copy", "lp_gen", "g_lm", "g_copy", "g_gen", "maxmatch",
                               "feat0_top1"], m.mean(0).tolist()))
            out[n]["nll_gen_only"] = float(-m[:, 3].mean())
        A, B = (torch.cat(acc[n]).double() for n in names)
        d = A[:, 0] - B[:, 0]
        hit = A[:, 9] > 0
        out["gain_full_minus_tr"] = {"all": float(d.mean()), "hit_share": float(hit.double().mean()),
                                     "on_hit": float(d[hit].mean()), "on_miss": float(d[~hit].mean())}
        for n, M in zip(names, (A, B)):
            out[n]["argmax_component_share"] = torch.bincount(M[:, 10:13].argmax(1), minlength=3).double().div(len(M)).tolist()
            out[n]["lp_on_miss"] = float(M[~hit, 0].mean()); out[n]["lp_lm_on_miss"] = float(M[~hit, 1].mean())
            out[n]["lp_on_hit"] = float(M[hit, 0].mean()); out[n]["lp_lm_on_hit"] = float(M[hit, 1].mean())
            out[n]["max_lp_minus_lm"] = float((M[:, 0] - M[:, 1]).max())
            out[n]["share_lp_gt_lm_on_miss"] = float((M[~hit, 0] > M[~hit, 1]).double().mean())
        res[sl] = out
        print(sl, json.dumps(out, indent=0), flush=True)
    del ns
json.dump(res, open(os.path.join(ROOT, "runs", "nsr_diag2.json"), "w"), indent=1)
