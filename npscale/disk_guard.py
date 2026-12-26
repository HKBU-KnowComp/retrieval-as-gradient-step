"""Abort large writes when the home quota is nearly exhausted (500GB quota, keep >= 20GB free)."""
import os
import re
import shutil
import subprocess

MIN_FREE_GB = 20.0
PROJECT_CAP_GB = float(os.environ.get("NPSCALE_PROJECT_CAP_GB", 50.0))


def quota_free_gb():
    try:
        out = subprocess.run(["quota", "-w"], capture_output=True, text=True, timeout=30).stdout
        nums = [l for l in out.splitlines() if re.match(r"\s*\d", l)]
        used, quota = [int(x.rstrip("*")) for x in nums[-1].split()[:2]]
        return (quota - used) / 1024 ** 2
    except Exception:
        return shutil.disk_usage(os.path.expanduser("~")).free / 1024 ** 3


def project_gb(root=None):
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    total = 0
    for d in ("data", "runs"):
        p = os.path.join(root, d)
        for dp, _, fs in os.walk(p):
            for f in fs:
                try:
                    total += os.path.getsize(os.path.join(dp, f))
                except OSError:
                    pass
    return total / 1024 ** 3


def check_disk(bytes_needed=0):
    free = quota_free_gb()
    need = bytes_needed / 1024 ** 3
    if free - need < MIN_FREE_GB:
        raise RuntimeError(f"disk_guard: only {free:.1f}GB quota free, refusing to write {need:.2f}GB")
    used = project_gb()
    if used + need > PROJECT_CAP_GB:
        raise RuntimeError(f"disk_guard: project uses {used:.1f}GB, cap is {PROJECT_CAP_GB}GB")


if __name__ == "__main__":
    print(f"quota free {quota_free_gb():.1f}GB, project {project_gb():.2f}GB")
