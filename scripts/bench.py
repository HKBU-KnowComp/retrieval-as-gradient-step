"""Seconds per training step for every size and arm (batch 96 cfg3f documents)."""
import argparse
import time

import numpy as np
import torch

from npscale.cfg import Grammar
from npscale.datastore import Corpus
from npscale.data import make_batch
from npscale.train import SIZES, build_model

c = Corpus.build([Grammar.from_physics_json("cfg3f")], np.zeros(400, int), np.random.default_rng(0))
for size in SIZES:
    for arm in ["param", "cca"]:
        a = argparse.Namespace(size=size, pos="rope", arm=arm, n_enc_layer=1, chunk=32, set_mode="set")
        m = build_model(a, c.sp["n_tokens"], c.sp["pad"]).cuda()
        opt = torch.optim.AdamW(m.parameters(), 1e-4)
        sc = torch.amp.GradScaler("cuda")
        x, _, _ = make_batch(c, np.arange(96), "cuda")
        nb = (x.shape[1] - 1 + 31) // 32
        neigh = torch.randint(1, 4, (96, nb, 4, 64), device="cuda") if arm == "cca" else None
        for i in range(13):
            if i == 3:
                torch.cuda.synchronize()
                t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                l = torch.nn.functional.cross_entropy(m(x[:, :-1], neighbors=neigh).float().reshape(-1, 7),
                                                      x[:, 1:].reshape(-1), ignore_index=6)
            opt.zero_grad()
            sc.scale(l).backward()
            sc.step(opt)
            sc.update()
        torch.cuda.synchronize()
        print(size, arm, m.n_params(), "%.3f s/step" % ((time.time() - t) / 10),
              "mem %.1fGB" % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
        del m, opt
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
