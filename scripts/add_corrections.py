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

from predictor import ROOT, Predictor

DATA = ROOT / "data"
BASE, OUT, TEST, COR = DATA / "v5", DATA / "v6", DATA / "own_test", DATA / "corrections"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ANSWERS = ["plain", "crack", "peeling", "stain", "spalling", "algae", "not_a_wall"]


def load(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((2048, 2048))
    return im


def save(im, path, side=512):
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
        photos[hashlib.md5(path.read_bytes()).hexdigest()] = (answer, path)

    for folder, answer in ((DATA / "clean_tiles", "plain"), (DATA / "not_a_wall", "not_a_wall")):
        for f in sorted(folder.rglob("*")) if folder.is_dir() else []:
            add(f, answer)
    log = COR / "corrections.json"
    entries = sorted(json.loads(log.read_text()).values(), key=lambda e: e["when"]) if log.is_file() else []
    for e in entries:
        answer = e["app_type"] if e["answer"] == "right" else e["answer"]
        photo = ROOT / "reports" / e["report"] / e["image"]
        if not photo.is_file():                           # report deleted: use the copy kept with the corrections
            photo = COR / answer / f"{e['report']}__{Path(e['image']).name}"
        if answer in ANSWERS and e["app_said"] != "unsure" or e["answer"] in ANSWERS:
            add(photo, answer)
        elif photo.is_file():                             # "can't tell" also cancels an earlier answer
            photos.pop(hashlib.md5(photo.read_bytes()).hexdigest(), None)
    return photos, entries, bad


def main():
    if not (BASE / "train").is_dir():
        raise SystemExit("Needs data/v5. Run add_tiles.py first.")
    photos, entries, bad = collect()
    if entries:
        judged = [e for e in entries if e["answer"] != "skip"]
        print(f"Your answers so far: the app was right on {sum(e['answer'] == 'right' for e in judged)} of {len(judged)} photos")
    if bad:
        print(f"Skipped {len(bad)} files that are not JPG or PNG, e.g. {bad[0]} (export iPhone HEIC photos as JPG)")
    if not photos:
        raise SystemExit("No photos to learn from yet. Correct some results in the app, or fill data/clean_tiles.")
    groups = defaultdict(list)
    for key, (answer, path) in sorted(photos.items()):    # sorted by content, so the split stays the same
        groups[answer].append(path)

    for d in (OUT, TEST):                                 # generated folders only
        if d.exists():
            shutil.rmtree(d)
    print("Copying the v5 data ...", flush=True)
    for split in ("train", "val", "test"):
        shutil.copytree(BASE / split, OUT / split, ignore=shutil.ignore_patterns(".*", "own_*"))

    rng, model, made = random.Random(7), Predictor(), Counter()
    for answer, files in groups.items():
        train = [f for i, f in enumerate(files) if len(files) < 5 or i % 5 != 4]
        for i, f in enumerate(files):
            if f not in train:
                save(load(f), TEST / answer / f"{i:03d}_{f.stem[:60]}.jpg", side=2048)
        each = max(12, min(60, 600 // len(train)))        # few photos: more close-ups from each
        for i, f in enumerate(train):
            im, name = load(f), OUT / "train" / answer / f"own_{i:03d}"
            pieces = []
            if answer == "plain":
                W, H = im.size
                tile = max(224, min(512, round(max(W, H) / 3)))
                for _ in range(each):
                    s = min(W, H, round(tile * rng.uniform(0.6, 1.4)))
                    x, y = rng.randint(0, W - s), rng.randint(0, H - s)
                    pieces.append(im.crop((x, y, x + s, y + s)))
                pieces.append(im)
                keep = [g["not_a_wall"] < 0.5 for g in map(model._groups, model._probs(pieces))]
                pieces = [p for p, k in zip(pieces, keep) if k]
            else:                                         # the defect may be anywhere: use (nearly) the whole photo
                W, H = im.size
                pieces.append(im)
                for _ in range(min(each, 20) - 1):
                    part = rng.uniform(0.75, 0.95)
                    w, h = int(W * part), int(H * part)
                    x, y = rng.randint(0, W - w), rng.randint(0, H - h)
                    pieces.append(im.crop((x, y, x + w, y + h)))
            for k, p in enumerate(pieces):
                save(p, name.with_name(f"{name.name}_{k:02d}.jpg"))
            made[answer] += len(pieces)
        print(f"  {answer:11s}{len(files):4d} photos: {len(train)} for training ({made[answer]} pictures), {len(files) - len(train)} kept for testing")
    for split in ("train", "val"):
        c = Counter(p.parent.name for p in (OUT / split).rglob("*") if p.is_file())
        print(f"{split:6s}{sum(c.values()):6d}  {dict(sorted(c.items()))}")


if __name__ == "__main__":
    main()
