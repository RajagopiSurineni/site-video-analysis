"""Build the v3 training data: BD3 + crack set + SDNET2018 walls, with one single "crack" class.

    python scripts/add_sdnet.py --sdnet ~/Downloads/DATA_Maguire_20180517_ALL/SDNET2018.zip
Needs data/combined and data/crack_holdout (made by add_crack_set.py).
Writes:
  data/v3/train, val, test   training data in 6 classes; test = the unchanged BD3 test photos
  data/sdnet_test/crack|plain   SDNET pieces from photos never used in training
major_crack + minor_crack become "crack" (SDNET does not separate them). SDNET uncracked pieces become "plain".
SDNET cuts each wall photo into about 250 pieces, so the split is done by source photo, in blocks of 4
neighbouring photos, to keep pieces of one stretch of wall out of both training and testing.
"""

import argparse
import csv
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LIMITS = {"train": 1500, "val": 200, "test": 400}  # pieces per class (cracked / uncracked)


def main():
    """Build data/v3 and data/sdnet_test."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdnet", required=True, help="path to SDNET2018.zip")
    a = ap.parse_args()
    src, out, sd_test = DATA / "combined", DATA / "v3", DATA / "sdnet_test"
    if not (src / "train").is_dir() or not (DATA / "crack_holdout").is_dir():
        raise SystemExit("Run scripts/add_crack_set.py first.")
    z = zipfile.ZipFile(Path(a.sdnet).expanduser())
    for d in (out, sd_test):  # generated folders only
        if d.exists():
            shutil.rmtree(d)

    for split in ("train", "val", "test"):
        for cls in sorted(p for p in (src / split).iterdir() if p.is_dir()):
            dst = out / split / ("crack" if cls.name in ("major_crack", "minor_crack") else cls.name)
            dst.mkdir(parents=True, exist_ok=True)
            for f in cls.iterdir():
                if f.name.startswith("."):
                    continue
                target = dst / f"{cls.name}_{f.name}"
                shutil.copyfile(f, target)

    pieces = defaultdict(list)  # (source photo, class) -> zip names
    for n in z.namelist():
        parts = n.split("/")
        if len(parts) == 3 and parts[0] == "W" and n.lower().endswith(".jpg"):
            pieces[parts[2].split("-")[0], "crack" if parts[1] == "CW" else "plain"].append(n)
    photos = sorted({p for p, _ in pieces})
    blocks = [photos[i : i + 4] for i in range(0, len(photos), 4)]
    rng = random.Random(7)
    rng.shuffle(blocks)
    n = max(1, round(len(blocks) * 0.17))
    groups = {"test": sum(blocks[:n], []), "val": sum(blocks[n : 2 * n], []), "train": sum(blocks[2 * n :], [])}

    rows = []
    for split, ids in groups.items():
        for cls in ("crack", "plain"):
            names = sorted(x for p in ids for x in pieces[p, cls])
            rng.shuffle(names)
            dst = (sd_test if split == "test" else out / split) / cls
            dst.mkdir(parents=True, exist_ok=True)
            for name in names[: LIMITS[split]]:
                (dst / f"sdnet_{name.rsplit('/', 1)[1]}").write_bytes(z.read(name))
                rows.append([name, cls, split])
    with open(out / "sdnet_manifest.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["file", "class", "used_for"]] + rows)
    for name, d in [
        ("train", out / "train"),
        ("val", out / "val"),
        ("BD3 test", out / "test"),
        ("SDNET test", sd_test),
    ]:
        c = Counter(p.parent.name for p in d.rglob("*") if p.is_file())
        print(f"{name:11s}{sum(c.values()):6d}  {dict(sorted(c.items()))}")
    print("SDNET source photos:", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
