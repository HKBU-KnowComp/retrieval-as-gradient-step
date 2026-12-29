"""Write unpublished release manifests with relative paths, sizes, and SHA-256.

Does not copy or upload any files. Run from the repository root:

    python scripts/make_release_manifests.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "manifests"
SKIP_DIR_NAMES = {".git", ".venv", ".venv-faissgpu", ".hf_cache", "__pycache__", ".pytest_cache"}

GITHUB_PREFIXES = (
    "npscale/",
    "scripts/",
    "configs/",
    "analysis/",
    "tests/",
    "slurm/",
    "runs/",
)
GITHUB_ROOT_FILES = {
    ".gitignore",
    "LICENSE",
    "README.md",
    "requirements.txt",
    "docs/lab-notebook.md",
    "docs/RELEASE.md",
    "docs/hf/dataset-README.md",
    "docs/hf/ckpts-README.md",
}
GITHUB_EXCLUDE_PREFIXES = (
    "paper/",
)

DATASET_PRIVATE_NAMES = {"bench.json"}
CKPT_PRIVATE_SUFFIXES = (".log",)
CKPT_PRIVATE_NAME_PREFIXES = ("gsm8k", "ifeval")
CKPT_PRIVATE_NAMES = {"math_store_qa.jsonl"}


def sha256_file(path: Path, buf: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(buf)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_tracked() -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [p.decode() for p in out.split(b"\0") if p]


def github_files() -> list[Path]:
    files = []
    for rel in git_tracked():
        if rel in GITHUB_ROOT_FILES or rel.startswith(GITHUB_PREFIXES):
            if rel.startswith(GITHUB_EXCLUDE_PREFIXES) or rel in {
                "docs/RELEASE.md",
            }:
                continue
            if rel.startswith("docs/") and rel not in GITHUB_ROOT_FILES and not rel.startswith("docs/manifests/"):
                continue
            if rel.startswith("docs/manifests/"):
                continue
            files.append(ROOT / rel)
    return sorted(files)


def dataset_files() -> tuple[list[tuple[str, Path]], list[tuple[str, Path, str]]]:
    include: list[tuple[str, Path]] = []
    private: list[tuple[str, Path, str]] = []
    data = ROOT / "data"
    if not data.exists():
        return include, private
    for dirpath, dirnames, filenames in os.walk(data):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        for name in filenames:
            path = Path(dirpath) / name
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("data/post/"):
                private.append((rel, path, "raw post-training / QA JSONL or download log"))
                continue
            if rel.startswith("data/tasks/") and name.endswith(".json"):
                private.append((rel, path, "raw zero-shot / QA JSON text"))
                continue
            if name in DATASET_PRIVATE_NAMES:
                private.append((rel, path, "raw LAMBADA / HellaSwag / ARC-Easy text"))
                continue
            if name.endswith(".log"):
                private.append((rel, path, "local download or build log"))
                continue
            if name.endswith((".npz", ".npy", ".json")):
                include.append((rel, path))
            else:
                private.append((rel, path, "unclassified data file"))
    include.sort()
    private.sort()
    return include, private


def ckpt_files() -> tuple[list[tuple[str, Path]], list[tuple[str, Path, str]]]:
    include: list[tuple[str, Path]] = []
    private: list[tuple[str, Path, str]] = []
    runs = ROOT / "runs"
    for dirpath, dirnames, filenames in os.walk(runs):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        rel_dir = Path(dirpath).relative_to(ROOT).as_posix()
        if rel_dir == "runs/slurm" or rel_dir.startswith("runs/slurm/"):
            for name in filenames:
                path = Path(dirpath) / name
                rel = path.relative_to(ROOT).as_posix()
                private.append((rel, path, "Slurm log with local host paths"))
            dirnames[:] = []
            continue
        for name in filenames:
            path = Path(dirpath) / name
            rel = path.relative_to(ROOT).as_posix()
            if name.endswith(CKPT_PRIVATE_SUFFIXES):
                private.append((rel, path, "local run log"))
                continue
            if name in CKPT_PRIVATE_NAMES or name.startswith(CKPT_PRIVATE_NAME_PREFIXES):
                private.append((rel, path, "generation dump containing QA text or model responses"))
                continue
            include.append((rel, path))
    sibling = ROOT.parent / "npscale-paper" / "runs" / "gpt2_large"
    if sibling.exists():
        for path in sorted(sibling.rglob("*")):
            if path.is_file():
                rel = "sibling/npscale-paper/runs/gpt2_large/" + path.relative_to(sibling).as_posix()
                include.append((rel, path))
    include.sort()
    private.sort()
    return include, private


def hash_rows(items: list[tuple[str, Path]], workers: int = 8) -> list[dict]:
    rows = []

    def one(item: tuple[str, Path]) -> dict:
        rel, path = item
        st = path.stat()
        return {"path": rel, "bytes": st.st_size, "sha256": sha256_file(path)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, item) for item in items]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: r["path"])
    return rows


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("sha256\tbytes\tpath\n")
        for r in rows:
            f.write(f"{r['sha256']}\t{r['bytes']}\t{r['path']}\n")


def write_private(path: Path, rows: list[tuple[str, Path, str]]) -> list[dict]:
    out = []
    with path.open("w") as f:
        f.write("bytes\treason\tpath\n")
        for rel, p, reason in rows:
            sz = p.stat().st_size if p.exists() else 0
            f.write(f"{sz}\t{reason}\t{rel}\n")
            out.append({"path": rel, "bytes": sz, "reason": reason})
    return out


def summarize(rows: list[dict]) -> dict:
    return {"files": len(rows), "bytes": sum(r["bytes"] for r in rows)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    gh_paths = github_files()
    gh_rows = hash_rows([(p.relative_to(ROOT).as_posix(), p) for p in gh_paths], workers=4)
    write_tsv(OUT / "github-code.tsv", gh_rows)

    ds_inc, ds_priv = dataset_files()
    ds_rows = hash_rows(ds_inc, workers=8)
    write_tsv(OUT / "hf-dataset.tsv", ds_rows)
    ds_priv_rows = write_private(OUT / "private-dataset.tsv", ds_priv)

    ck_inc, ck_priv = ckpt_files()
    ck_rows = hash_rows(ck_inc, workers=8)
    write_tsv(OUT / "hf-ckpts.tsv", ck_rows)
    ck_priv_rows = write_private(OUT / "private-ckpts.tsv", ck_priv)

    gpt2 = [r for r in ck_rows if r["path"].startswith("sibling/npscale-paper/")]
    summary = {
        "note": "Release manifests for Retrieval as a Local Gradient Step for Language Models.",
        "github": {
            "repo": "HKBU-KnowComp/retrieval-as-gradient-step",
            **summarize(gh_rows),
        },
        "hf_dataset": {
            "repo": "HKBU-KnowComp/retrieval-as-gradient-step-data",
            **summarize(ds_rows),
        },
        "hf_ckpts": {
            "repo": "HKBU-KnowComp/retrieval-as-gradient-step-ckpts",
            **summarize(ck_rows),
            "gpt2_large_sibling": summarize(gpt2),
        },
        "private_dataset": summarize(ds_priv_rows),
        "private_ckpts": summarize(ck_priv_rows),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
