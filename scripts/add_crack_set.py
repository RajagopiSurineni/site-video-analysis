"""Combine the cleaned BD3 split with the small crack set (Hairline / Irregular / Wide).

    python scripts/add_crack_set.py
Writes:
  data/combined/train  = BD3 train + about 70% of the crack set
  data/combined/val    = BD3 val  (unchanged)
  data/combined/test   = BD3 test (unchanged, so scores stay comparable with the first model)
  data/crack_holdout   = the other 30% of the crack set, never trained on
  data/combined/crack_set_manifest.csv = where each crack photo went
Label mapping (our decision, not from the dataset): Hairline -> minor_crack, Wide and Irregular -> major_crack.
Exact duplicate photos are used once. data/combined and data/crack_holdout are rebuilt on every run.
"""

import csv
import hashlib
import random
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SRC, BD3, OUT, HOLD = DATA / "ziya_test_set", DATA / "bd3_clean", DATA / "combined", DATA / "crack_holdout"
MAP = {"Hairline": "minor_crack", "Irregular Cracks": "major_crack", "Wide Cracks": "major_crack"}
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def count(folder):
    """Number of photos in a folder and its sub-folders."""
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in EXT)


def main():
    """Build data/combined and data/crack_holdout."""
    for need in [BD3 / "train", BD3 / "val", BD3 / "test"] + [SRC / f for f in MAP]:
        if not need.is_dir():
            raise SystemExit(f"Missing folder: {need}")
    for d in (OUT, HOLD):  # generated folders only
        if d.exists():
            shutil.rmtree(d)
    for split in ("train", "val", "test"):
        shutil.copytree(BD3 / split, OUT / split)

    rng, seen, rows = random.Random(7), set(), []
    for folder, label in MAP.items():
        unique = []
        for f in sorted(p for p in (SRC / folder).iterdir() if p.suffix.lower() in EXT):
            digest = hashlib.md5(f.read_bytes(), usedforsecurity=False).hexdigest()
            if digest in seen:
                rows.append([f"{folder}/{f.name}", label, "skipped: duplicate"])
            else:
                seen.add(digest)
                unique.append(f)
        rng.shuffle(unique)
        n_hold = round(len(unique) * 0.3)
        for i, f in enumerate(unique):
            held = i < n_hold
            dst = (HOLD if held else OUT / "train") / label
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / f"crackset_{f.name.replace(' ', '_')}")
            rows.append([f"{folder}/{f.name}", label, "holdout" if held else "train"])
    with open(OUT / "crack_set_manifest.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["file", "label", "used_for"]] + rows)
    train, held, skipped = (sum(r[2].startswith(use) for r in rows) for use in ("train", "holdout", "skipped"))
    print(f"Crack set: {train} for training, {held} held out, {skipped} duplicates skipped")
    print(f"Combined: train {count(OUT / 'train')}, val {count(OUT / 'val')}, test {count(OUT / 'test')}")


if __name__ == "__main__":
    main()
