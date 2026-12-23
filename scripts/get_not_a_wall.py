"""Download pictures of things that are not walls (windows, fans, cupboards, ...) from Google Open Images.

    python scripts/get_not_a_wall.py                 # up to 150 pictures of each object
Only the pictures needed are downloaded, not the whole dataset. Each one is cropped to the object and saved in
data/not_a_wall_web/<object>/. Safe to stop and run again: pictures already saved are kept.
Open Images lists its pictures as CC BY 2.0; sources.csv records every picture used, so its author can be looked up.
"""

import argparse
import csv
import io
import shutil
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT, CACHE = ROOT / "data/not_a_wall_web", ROOT / "data/external/openimages"
G = "https://storage.googleapis.com/openimages/"
NAMES = G + "v7/oidv7-class-descriptions-boxable.csv"
BOXES = {
    "validation": G + "v5/validation-annotations-bbox.csv",
    "test": G + "v5/test-annotations-bbox.csv",
    "train": G + "v6/oidv6-train-annotations-bbox.csv",
}
IMAGE = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
WANTED = [
    "Window",
    "Window blind",
    "Curtain",
    "Ceiling fan",
    "Mechanical fan",
    "Cupboard",
    "Cabinetry",
    "Bathroom cabinet",
    "Wardrobe",
    "Closet",
    "Chest of drawers",
    "Door",
    "Door handle",
    "Light switch",
    "Power plugs and sockets",
    "Lamp",
    "Light bulb",
    "Mirror",
    "Shelf",
    "Countertop",
    "Sink",
    "Tap",
    "Toilet",
    "Bathtub",
    "Shower",
    "Refrigerator",
    "Oven",
    "Heater",
    "Stairs",
    "Bed",
    "Couch",
    "Chair",
    "Table",
]


def open_url(url):
    """Open a web address."""
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "site-video-analysis"}), timeout=60
    )


def cached(url):
    """Download a list once and keep it."""
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"Downloading {path.name} ...", flush=True)
        part = path.with_suffix(".part")
        with open_url(url) as r, open(part, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
        part.rename(path)
    return path


def collect(lines, split, names, picks, used, limit):
    """Pick large, single, real objects; at most one crop per picture."""
    for row in csv.DictReader(lines):
        name = names.get(row["LabelName"])
        if name is None or len(picks[name]) >= limit or (split, row["ImageID"]) in used:
            continue
        if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
            continue
        x0, x1, y0, y1 = (float(row[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
        if min(x1 - x0, y1 - y0) < 0.2:
            continue
        used.add((split, row["ImageID"]))
        picks[name].append((split, row["ImageID"], x0, y0, x1, y1))
        if all(len(picks[n]) >= limit for n in names.values()):
            return


def fetch(job):
    """Download one picture and cut out the object."""
    name, (split, iid, x0, y0, x1, y1) = job
    dst = OUT / name.replace(" ", "_").lower() / f"{split}_{iid}.jpg"
    if not dst.exists():
        try:
            with open_url(IMAGE.format(split=split, id=iid)) as r:
                im = Image.open(io.BytesIO(r.read())).convert("RGB")
            W, H = im.size
            im = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
            if min(im.size) < 150:
                return None
            im.thumbnail((640, 640))
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, quality=92)
        except Exception as ex:
            return f"error: {ex}"
    return [str(dst.relative_to(OUT)), name, split, iid]


def main():
    """Choose the pictures, download them and list their sources."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--no-train", action="store_true", help="skip the large train list (fewer fans, switches, ...)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    with open(cached(NAMES), encoding="utf-8") as fh:
        ids = {r[1]: r[0] for r in csv.reader(fh) if len(r) >= 2}
    missing = [n for n in WANTED if n not in ids]
    if missing:
        print("Not in Open Images, skipped:", missing)
    names = {ids[n]: n for n in WANTED if n in ids}
    picks, used = defaultdict(list), set()
    for split in ("validation", "test"):
        with open(cached(BOXES[split]), encoding="utf-8") as fh:
            collect(fh, split, names, picks, used, a.per_class)
    short = {i: n for i, n in names.items() if len(picks[n]) < a.per_class}
    if short and not a.no_train:
        print(
            "Looking for more in the large train list (read online, not saved; can take several minutes):",
            ", ".join(short.values()),
            flush=True,
        )
        with open_url(BOXES["train"]) as r:
            collect(io.TextIOWrapper(r, encoding="utf-8"), "train", short, picks, used, a.per_class)

    jobs = [(n, p) for n in names.values() for p in picks[n]]
    print(f"Downloading {len(jobs)} pictures ...", flush=True)
    rows, errors = [], []
    with ThreadPoolExecutor(12) as pool:
        for i, res in enumerate(pool.map(fetch, jobs), 1):
            (errors if isinstance(res, str) else rows).append(res)
            if i % 250 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    rows = [r for r in rows if r]
    with open(OUT / "sources.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["file", "object", "split", "open_images_id"]] + rows)
    count = defaultdict(int)
    for r in rows:
        count[r[1]] += 1
    for n in names.values():
        print(f"  {n:26s}{count[n]:5d}")
    print(f"Saved {len(rows)} pictures in {OUT}" + (f"; {len(errors)} failed, e.g. {errors[0]}" if errors else ""))


if __name__ == "__main__":
    main()
