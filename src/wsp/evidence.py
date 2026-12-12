"""Evidence package for an accepted edit: one directory holding everything a reader needs to audit the claim, with a
sha256 manifest. The package lives under the work root (synced to the local results mirror), never in git: it
contains the edited checkpoint and the agent transcript.

    python -m wsp.evidence --name E05 --session runs/g1/<session> --checkpoint models/edited/<ckpt> \
        --extra runs/taskspace/item5.json runs/taskspace/replan.json --videos runs/videos/E05 --out runs/evidence/E05
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _copy(src, dst):
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)


def _commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def manifest(out, meta):
    """sha256, size and relative path of every file in the package (the manifest itself excluded)."""
    files = []
    for root, _, names in os.walk(out):
        for n in sorted(names):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, out)
            if rel != "MANIFEST.json":
                files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha256(p)})
    m = {**meta, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "code_commit": _commit(),
         "files": sorted(files, key=lambda f: f["path"])}
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(m, f, indent=1)
    return m


def pack(name, out, session=None, checkpoint=None, extra=(), videos=None, configs=("configs",)):
    """Copy the parts into `out` (session/, checkpoint/, results/, videos/, configs/) and write MANIFEST.json.
    Missing parts are listed, not invented."""
    os.makedirs(out, exist_ok=True)
    parts, missing = {}, []
    for key, src in (("session", session), ("checkpoint", checkpoint), ("videos", videos)):
        if src and os.path.exists(src):
            _copy(src, os.path.join(out, key))
            parts[key] = src
        elif src:
            missing.append(src)
    for pat in extra:
        hits = glob.glob(pat)
        missing += [] if hits else [pat]
        for h in hits:
            _copy(h, os.path.join(out, "results", os.path.basename(h)))
            parts.setdefault("results", []).append(h)
    for c in configs:
        src = os.path.join(REPO, c)
        if os.path.exists(src):
            _copy(src, os.path.join(out, "configs"))
    return manifest(out, {"name": name, "sources": parts, "missing": missing})


def verify(out):
    """Re-hash every file against MANIFEST.json; returns the list of mismatched or absent paths."""
    m = json.load(open(os.path.join(out, "MANIFEST.json")))
    bad = []
    for f in m["files"]:
        p = os.path.join(out, f["path"])
        if not os.path.exists(p) or sha256(p) != f["sha256"]:
            bad.append(f["path"])
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="package name (required unless --verify)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--session")
    ap.add_argument("--checkpoint")
    ap.add_argument("--videos")
    ap.add_argument("--extra", nargs="*", default=[], help="result files or globs (ablations, task-space, sweeps)")
    ap.add_argument("--verify", action="store_true", help="only re-hash an existing package")
    a = ap.parse_args()
    if a.verify:
        bad = verify(a.out)
        print(json.dumps({"ok": not bad, "bad": bad}))
        raise SystemExit(1 if bad else 0)
    if not a.name:
        ap.error("--name is required to pack")
    m = pack(a.name, a.out, a.session, a.checkpoint, a.extra, a.videos)
    print(json.dumps({"files": len(m["files"]), "bytes": sum(f["bytes"] for f in m["files"]), "missing": m["missing"]}))


if __name__ == "__main__":
    main()
