"""Filter duplicates from BD3 and build a leak-safe train/val/test split.

Usage:  python clean_bd3.py <path to BD3_original_dataset/train> <output dir> [--threshold 4] [--copy]
Needs:  pip install pillow numpy
Rules:
  1. Exact duplicate files (same MD5): keep one.
  2. Near-duplicates (16x16 difference hash, Hamming distance <= threshold of 256 bits): keep one.
  3. Any duplicate group whose members carry different class labels is dropped completely.
  4. Remaining images are split 70/15/15 per class (seeded, reproducible).
Writes clean_manifest.csv and removed_report.csv; with --copy also builds train/val/test/<class>/ folders.
"""

import argparse
import collections
import csv
import hashlib
import os
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--threshold", type=int, default=4)
ap.add_argument("--copy", action="store_true")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

rows = []
for c in sorted(os.listdir(a.root)):
    d = os.path.join(a.root, c)
    if not os.path.isdir(d):
        continue
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        g = Image.open(p).convert("L")
        sm = np.asarray(g.resize((17, 16), Image.LANCZOS), dtype=np.int16)
        bits = (sm[:, 1:] > sm[:, :-1]).flatten()
        flat = float(np.asarray(g.resize((64, 64)), dtype=float).std()) < 10
        rows.append(
            dict(
                rel=os.path.join(c, f),
                cls=c,
                md5=hashlib.md5(Path(p).read_bytes(), usedforsecurity=False).hexdigest(),
                bits=bits,
                flat=flat,
            )
        )
n = len(rows)
B = np.array([r["bits"] for r in rows])
par = list(range(n))


def find(x):
    """The group that photo x belongs to."""
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


def union(i, j):
    """Put photos i and j in one group."""
    ri, rj = find(i), find(j)
    if ri != rj:
        par[ri] = rj


seen = {}
for i, r in enumerate(rows):  # rule 1
    if r["md5"] in seen:
        union(i, seen[r["md5"]])
    else:
        seen[r["md5"]] = i
for i in range(n):  # rule 2 (featureless walls hash alike, so exact-match only)
    if rows[i]["flat"]:
        continue
    dist = (B[i + 1 :] != B[i]).sum(1)
    for j in np.nonzero(dist <= a.threshold)[0]:
        if not rows[i + 1 + j]["flat"]:
            union(i, i + 1 + j)
groups = collections.defaultdict(list)
for i in range(n):
    groups[find(i)].append(i)

keep, removed = [], []
for g in groups.values():
    classes = {rows[i]["cls"] for i in g}
    if len(g) == 1:
        keep.append(g[0])
        continue
    if len(classes) > 1:  # rule 3
        removed += [(i, "conflicting labels across duplicate group") for i in g]
    else:  # rule 1/2
        g = sorted(g, key=lambda i: rows[i]["rel"])
        keep.append(g[0])
        removed += [(i, "duplicate of " + rows[g[0]]["rel"]) for i in g[1:]]

random.seed(a.seed)
split = {}  # rule 4
for c in sorted({rows[i]["cls"] for i in keep}):
    idx = sorted([i for i in keep if rows[i]["cls"] == c], key=lambda i: rows[i]["rel"])
    random.shuffle(idx)
    for k, i in enumerate(idx):
        f = k / len(idx)
        split[i] = "train" if f < 0.70 else ("val" if f < 0.85 else "test")

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "clean_manifest.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["path", "class", "split"])
    for i in sorted(keep, key=lambda i: rows[i]["rel"]):
        w.writerow([rows[i]["rel"], rows[i]["cls"], split[i]])
with open(os.path.join(a.out, "removed_report.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["path", "class", "reason"])
    for i, why in sorted(removed, key=lambda t: rows[t[0]]["rel"]):
        w.writerow([rows[i]["rel"], rows[i]["cls"], why])
if a.copy:
    for i in keep:
        dst = os.path.join(a.out, split[i], rows[i]["cls"])
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(a.root, rows[i]["rel"]), dst)
print(f"threshold={a.threshold}: input {n} -> kept {len(keep)}, removed {len(removed)}")
rm = collections.Counter(rows[i]["cls"] for i, _ in removed)
kp = collections.Counter(rows[i]["cls"] for i in keep)
for c in sorted(kp):
    print(f"  {c:12s} kept {kp[c]:4d}  removed {rm.get(c, 0):3d}")
print(
    "  split:", dict(collections.Counter(split.values())), " largest dup group:", max(len(g) for g in groups.values())
)
print("  conflicting-label drops:", sum(1 for _, w in removed if w.startswith("conflicting")))
