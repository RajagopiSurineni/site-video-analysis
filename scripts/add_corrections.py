"""Build the next training data from YOUR corrections: data/v5 + every photo you corrected or confirmed in the app.

    python scripts/add_corrections.py
Uses:
  data/corrections/           answers to "Is this right?" on the app's pages
  data/clean_tiles/           your photos of clean tiles, marble, walls (all of the photo is fine)  -> no defect
  data/not_a_wall/            your photos of doors, windows, fans ...                               -> not a wall
Writes:
  data/v6/train, val, test    v5 data plus your photos
  data/own_test/<answer>/     every 5th photo of an answer that has 5 or more, kept out of training for a fair test
A clean photo is cut into many close-ups, the way the app looks at large photos. Areas the current model already
sees as "not a wall" (a switch or lift button on the wall) are not used as examples of a clean wall.
"""

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from common import ROOT
from predictor import Predictor

DATA = ROOT / "data"
BASE, OUT, TEST, COR = DATA / "v5", DATA / "v6", DATA / "own_test", DATA / "corrections"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ANSWERS = ["plain", "crack", "peeling", "stain", "spalling", "algae", "not_a_wall"]


def content_id(path):
    """The same for two copies of one photo, whatever their names."""
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def load(path):
    """Open a photo the right way up, at most 2048 pixels."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((2048, 2048))
    return im


def save(im, path, side=512):
    """Save a smaller copy as JPG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = im.copy()
    im.thumbnail((side, side))
    im.save(path, quality=92)


def collect():
    """-> {photo content: (answer, path)}; the same photo uploaded twice counts once, with the latest answer."""
    photos, bad = {}, []

    def add(path, answer):
        if path.name.startswith(".") or not path.is_file():
            return
        if path.suffix.lower() not in EXT:
            bad.append(path.name)
            return
        photos[content_id(path)] = (answer, path)

    for folder, answer in ((DATA / "clean_tiles", "plain"), (DATA / "not_a_wall", "not_a_wall")):
        for f in sorted(folder.rglob("*")) if folder.is_dir() else []:
            add(f, answer)
    log = COR / "corrections.json"
    entries = sorted(json.loads(log.read_text()).values(), key=lambda e: e["when"]) if log.is_file() else []
    for e in entries:
        answer = e["app_type"] if e["answer"] == "right" else e["answer"]
        photo = ROOT / "reports" / e["report"] / e["image"]
        if not photo.is_file():  # report deleted: use the copy kept with the corrections
            photo = COR / answer / f"{e['report']}__{Path(e['image']).name}"
        if answer in ANSWERS and e["app_said"] != "unsure" or e["answer"] in ANSWERS:
            add(photo, answer)
        elif photo.is_file():  # "can't tell" also cancels an earlier answer
            photos.pop(content_id(photo), None)
    return photos, entries, bad


def wall_close_ups(im, count, rng, model):
    """A clean photo: pieces the size the app looks at, without the parts that are not wall."""
    W, H = im.size
    tile = max(224, min(512, round(max(W, H) / 3)))
    pieces = []
    for _ in range(count):
        s = min(W, H, round(tile * rng.uniform(0.6, 1.4)))
        x, y = rng.randint(0, W - s), rng.randint(0, H - s)
        pieces.append(im.crop((x, y, x + s, y + s)))
    pieces.append(im)
    return [p for p, s in zip(pieces, model.scores(pieces), strict=True) if s["not_a_wall"] < 0.5]


def nearly_whole(im, count, rng):
    """A photo with a defect: the defect may be anywhere, so every piece shows (nearly) the whole photo."""
    W, H = im.size
    pieces = [im]
    for _ in range(min(count, 20) - 1):
        part = rng.uniform(0.75, 0.95)
        w, h = int(W * part), int(H * part)
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        pieces.append(im.crop((x, y, x + w, y + h)))
    return pieces


def add_photos(answer, files, rng, model):
    """Add the photos with one answer to the training data. Every 5th is kept for testing. Prints what was done."""
    kept = [f for i, f in enumerate(files) if len(files) >= 5 and i % 5 == 4]
    train = [f for f in files if f not in kept]
    for i, f in enumerate(files):
        if f in kept:
            save(load(f), TEST / answer / f"{i:03d}_{f.stem[:60]}.jpg", side=2048)
    each, made = max(12, min(60, 600 // len(train))), 0  # few photos: more close-ups from each
    for i, f in enumerate(train):
        im = load(f)
        pieces = wall_close_ups(im, each, rng, model) if answer == "plain" else nearly_whole(im, each, rng)
        for k, piece in enumerate(pieces):
            save(piece, OUT / "train" / answer / f"own_{i:03d}_{k:02d}.jpg")
        made += len(pieces)
    use = f"{len(train)} for training ({made} pictures), {len(kept)} kept for testing"
    print(f"  {answer:11s}{len(files):4d} photos: {use}")


def main():
    """Build data/v6 and data/own_test."""
    if not (BASE / "train").is_dir():
        raise SystemExit("Needs data/v5. Run add_tiles.py first.")
    photos, entries, bad = collect()
    if entries:
        judged = [e for e in entries if e["answer"] != "skip"]
        right = sum(e["answer"] == "right" for e in judged)
        print(f"Your answers so far: the app was right on {right} of {len(judged)} photos")
    if bad:
        print(f"Skipped {len(bad)} files that are not JPG or PNG, e.g. {bad[0]} (export iPhone HEIC photos as JPG)")
    if not photos:
        raise SystemExit("No photos to learn from yet. Correct some results in the app, or fill data/clean_tiles.")
    groups = defaultdict(list)
    for _, (answer, path) in sorted(photos.items()):  # sorted by content, so the split stays the same
        groups[answer].append(path)

    for d in (OUT, TEST):  # generated folders only
        if d.exists():
            shutil.rmtree(d)
    print("Copying the v5 data ...", flush=True)
    for split in ("train", "val", "test"):
        shutil.copytree(BASE / split, OUT / split, ignore=shutil.ignore_patterns(".*", "own_*"))
    rng, model = random.Random(7), Predictor()
    for answer, files in groups.items():
        add_photos(answer, files, rng, model)
    for split in ("train", "val"):
        c = Counter(p.parent.name for p in (OUT / split).rglob("*") if p.is_file())
        print(f"{split:6s}{sum(c.values()):6d}  {dict(sorted(c.items()))}")


if __name__ == "__main__":
    main()
