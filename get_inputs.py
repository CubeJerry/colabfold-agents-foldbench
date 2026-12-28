#!/usr/bin/env python3
"""Download the 150 frozen inputs from this repository's release, check them, and put them in data/. Standard library only.

    python3 get_inputs.py [--data=data] [--archive=<foldbench-inputs-v1.tar.xz already downloaded>]

data/inputs/<pdb_id>.json, one a target (656 MB in all), and data/manifest.csv. Every file is checked against SHA256SUMS."""
import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://github.com/sokrypton/colabfold-agents-foldbench/releases/download/v1/foldbench-inputs-v1.tar.xz"
SHA256 = "d31dc42c35ef82ccb2dcff81c134f042cda77a299a7e597fcefcaaca9c912487"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--archive", default="")
    args = ap.parse_args()
    with open(os.path.join(HERE, "SHA256SUMS")) as f:
        want = {name: digest for digest, name in (line.split() for line in f)}
    out = os.path.join(args.data, "inputs")
    os.makedirs(out, exist_ok=True)

    def wrong():
        return [n for n, d in want.items() if not os.path.isfile(os.path.join(out, n)) or sha256(os.path.join(out, n)) != d]

    if wrong():
        with tempfile.TemporaryDirectory(dir=args.data) as tmp:
            archive = args.archive
            if not archive:
                archive = os.path.join(tmp, "inputs.tar.xz")
                print(f"downloading {URL} (101 MB)", flush=True)
                with urllib.request.urlopen(URL) as r, open(archive, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if sha256(archive) != SHA256:
                sys.exit(f"{archive}: not the archive of release v1 (its sha256 differs)")
            with tarfile.open(archive, "r:xz") as t:
                for m in t:
                    name = os.path.basename(m.name)
                    if m.isfile() and name in want:      # (only the names we expect, only into data/inputs)
                        with t.extractfile(m) as src, open(os.path.join(out, name), "wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
    bad = wrong()
    if bad:
        sys.exit(f"{len(bad)} inputs missing or changed: {bad[:5]}")
    shutil.copyfile(os.path.join(HERE, "manifest.csv"), os.path.join(args.data, "manifest.csv"))
    print(f"{len(want)} inputs checked, in {out}")


if __name__ == "__main__":
    main()
