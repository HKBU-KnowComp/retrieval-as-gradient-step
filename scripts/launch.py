"""Submit experiment groups to Slurm (one GPU per job), skipping finished or queued runs.

usage: python scripts/launch.py GROUP [--dry] [--max_jobs N]
Groups are defined in scripts/experiments.py as name -> list of (run_name, argv) pairs.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.experiments import GROUPS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def queued_names():
    out = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%j"], capture_output=True, text=True).stdout
    return set(out.split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--max_jobs", type=int, default=12)
    p.add_argument("--exclude", default="", help="nodes to avoid (replaces job.sbatch's --exclude)")
    a = p.parse_args()
    os.makedirs(os.path.join(ROOT, "runs", "slurm"), exist_ok=True)
    q = queued_names()
    n_active = len(q)
    capped = False
    cost = {"r1B": 12, "r300M": 11, "r150M": 10, "r85M": 9, "r40M": 8, "r20M": 7, "86M": 6, "18M": 5, "6M": 4, "1.3M": 3, "0.4M": 2, "0.1M": 1}
    todo = [e for g in a.groups for e in GROUPS[g]()]
    todo.sort(key=lambda e: -cost.get(e[1][e[1].index("--size") + 1], 0) if "--size" in e[1] else 0)
    if True:
        for e in todo:
            name, argv = e[0], e[1]
            done = e[2] if len(e) > 2 else f"runs/{name}/results.json"
            if os.path.exists(os.path.join(ROOT, done)) or name in q:
                continue
            if len(e) > 3:
                req = [e[3]] if isinstance(e[3], str) else e[3]
                if not all(os.path.exists(os.path.join(ROOT, r)) for r in req):
                    continue
            # CPU jobs are cheap and should not wait behind queued GPU jobs, so they bypass the cap
            if n_active >= a.max_jobs and argv[0] != "cpu":
                if not capped:
                    print("max_jobs reached; rerun later")
                capped = True
                continue
            # an optional leading "mem=<N>G" overrides the memory request derived below
            mem_override = None
            if argv[0].startswith("mem="):
                mem_override, argv = argv[0][4:], argv[1:]
            size = argv[argv.index("--size") + 1] if "--size" in argv else ""
            nice = ["--nice=100000"] if name.startswith("ev_") and size not in ("0.1M", "0.4M", "1.3M") else []
            mem = []
            ivfpq = "--ivfpq_lists" in argv
            if "--host_store" in argv:
                # 128-d fp16 kNN keys in CPU memory: 256 bytes per store token, plus the corpus;
                # IVF-PQ adds 40 bytes per key (codes + ids) and float32 add batches
                tokens = float(argv[argv.index("--knn_store_tokens") + 1])
                mem = [f"--mem={int(tokens * (256 * 1.3 + 40 * ivfpq) / 2 ** 30) + 40 + 8 * ivfpq}G"]
            elif "--streaming" in argv:
                # PQ codes + ids (m + 8 bytes, reserved lists ~1.08x) and 16-bit values per key, the
                # model and add batches; corpora above 1 GiB are memory-mapped
                tokens = float(argv[argv.index("--knn_store_tokens") + 1])
                m = int(argv[argv.index("--pq_m") + 1]) if "--pq_m" in argv else 32
                mem = [f"--mem={min(int(tokens * ((m + 8) * 1.08 + 2) / 2 ** 30) + 10, 215)}G"]
            elif "--ivf_lists" in argv or ivfpq:
                mem = ["--mem=96G"]
            if mem_override:
                mem = [f"--mem={mem_override}"]
            if ivfpq and argv[0] != "node":
                mem.append("--cpus-per-task=16")
            exclude = [f"--exclude={a.exclude}"] if a.exclude else []
            # argv may start with a job type: "gpu4" (4 GPUs under torchrun), "cpu" (no GPU) or "node"
            # (a whole 4-GPU node, for timing)
            script = {"gpu4": "job4.sbatch", "cpu": "cpu.sbatch", "node": "node.sbatch"}.get(argv[0], "job.sbatch")
            if script != "job.sbatch":
                argv = argv[1:]
            cmd = (["sbatch", "-J", name] + nice + mem + exclude
                   + [os.path.join(ROOT, "slurm", script)] + argv)
            # small models fit next to the foreign process that holds ~18GB on one scigpu10 GPU
            env = dict(os.environ, MIN_FREE_MB="12000" if size in ("0.1M", "0.4M", "1.3M") else "20000")
            print(" ".join(cmd[3:]) if a.dry else subprocess.run(cmd, capture_output=True, text=True, env=env).stdout.strip())
            n_active += script != "cpu.sbatch"


if __name__ == "__main__":
    main()
