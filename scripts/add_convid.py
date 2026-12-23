"""Build the v6 training data: v5 + ConViD, which brings the new class "honeycombing" (exposed stones in concrete).

    python scripts/add_convid.py                           # looks for the ConViD folder in Downloads
    python scripts/add_convid.py --convid path/to/ConViD
Dataset: ConViD, Concrete Visual Defect Dataset, https://data.mendeley.com/datasets/fx3rthfjhy, CC BY 4.0.
Needs data/v5 (add_tiles.py). Writes:
  data/v6/train, val, test                      test = the unchanged BD3 test photos
  data/convid_test/honeycombing|spalling|crack  photos of places that are never used in training

convid_photos.csv says how each photo is used. ConViD has 1,672 photos but shows only about 107 places, most of them
some 27 times. So photos were matched by their surface details, and everything from one structure is kept on one side
of the split. At most 14 photos of a place are used. Photos with a doubtful label are skipped, and so is the VOID
folder, because many of its pictures are stock photos with watermarks.
"""

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from common import ROOT

DATA = ROOT / "data"
BASE, OUT, TEST = DATA / "v5", DATA / "v6", DATA / "convid_test"
LIST = Path(__file__).with_name("convid_photos.csv")


def find_convid(given):
    """The folder with Honeycomb, Spalling and crack in it."""
    places = [Path(given).expanduser()] if given else sorted((Path.home() / "Downloads").glob("ConViD*"))
    for place in places:
        if (place / "Honeycomb").is_dir():
            return place
    raise SystemExit("ConViD folder not found. Give its place: --convid path/to/folder")


def save(source, target, side=512):
    """Save a smaller copy the right way up."""
    im = Image.open(source)
    im.draft("RGB", (side * 2, side * 2))  # reads large photos much faster
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((side, side), Image.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    im.save(target, quality=92)


def main():
    """Build data/v6 and data/convid_test."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--convid", help="the unpacked dataset (default: a folder in Downloads that starts with ConViD)")
    source = find_convid(ap.parse_args().convid)
    if not (BASE / "train").is_dir():
        raise SystemExit("Needs data/v5. Run add_tiles.py first.")
    for folder in (OUT, TEST):  # generated folders only
        if folder.exists():
            shutil.rmtree(folder)
    print("Copying the v5 data ...", flush=True)
    for split in ("train", "val", "test"):
        shutil.copytree(BASE / split, OUT / split, ignore=shutil.ignore_patterns(".*"))

    print("Adding ConViD photos ...", flush=True)
    with open(LIST, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["use"] != "skip"]
    missing = 0
    for r in rows:
        photo = source / r["file"]
        if not photo.is_file():
            missing += 1
            continue
        folder = TEST if r["use"] == "test" else OUT / r["use"]
        save(photo, folder / r["label"] / f"convid_{r['place']}_{photo.stem}.jpg")

    for name, folder in (("train", OUT / "train"), ("val", OUT / "val"), ("ConViD test", TEST)):
        count = Counter(p.parent.name for p in folder.rglob("*") if p.is_file())
        print(f"{name:12s}{count.total():6d}  {dict(sorted(count.items()))}")
    if missing:
        print(f"WARNING: {missing} photos in convid_photos.csv were not found in {source}")


if __name__ == "__main__":
    main()
