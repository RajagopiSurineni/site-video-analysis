"""Build the v4 training data: v3 + a "not_a_wall" class (windows, fans, cupboards, doors, ...).

    python scripts/add_not_a_wall.py
Needs data/v3 (add_sdnet.py) and data/not_a_wall_web (get_not_a_wall.py).
Your own photos in data/not_a_wall are added too.
Writes:
  data/v4/train, val, test             v3 data plus not_a_wall (test = the unchanged BD3 test photos)
  data/not_wall_test/open_images/...   web pictures never used in training
  data/not_wall_test/doordetect/...    crops from DoorDetect, a separate dataset used ONLY for testing
Training gets each object whole, plus a zoomed-in patch of large ones, because the app also looks at patches.
"""

import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

DATA = Path(__file__).resolve().parent.parent / "data"
WEB, OWN, V3, OUT, TEST = DATA / "not_a_wall_web", DATA / "not_a_wall", DATA / "v3", DATA / "v4", DATA / "not_wall_test"
SKIP = {"mirror", "bathtub"}  # mostly car mirrors; pictures of people bathing
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PER_OBJECT = {"test": 12, "val": 9, "train": 65}  # pictures of each object


def save(im, path):
    """Save a smaller copy as JPG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = im.convert("RGB")
    im.thumbnail((512, 512))
    im.save(path, quality=92)


def main():
    """Build data/v4 and data/not_wall_test."""
    if not (V3 / "train").is_dir() or not WEB.is_dir():
        raise SystemExit("Needs data/v3 and data/not_a_wall_web. Run add_sdnet.py and get_not_a_wall.py first.")
    for d in (OUT, TEST):  # generated folders only
        if d.exists():
            shutil.rmtree(d)
    for split in ("train", "val", "test"):
        for f in (V3 / split).rglob("*"):
            if f.is_file() and f.suffix.lower() in EXT:
                dst = OUT / split / f.parent.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)

    rng, used, bad = random.Random(7), set(), 0
    for folder in sorted(p for p in WEB.iterdir() if p.is_dir() and p.name not in SKIP):
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXT)
        rng.shuffle(files)
        start = 0
        for split, n in PER_OBJECT.items():
            for f in files[start : start + n]:
                used.add(f.stem.split("_", 1)[1])
                try:
                    im = Image.open(f).convert("RGB")
                except Exception:
                    bad += 1
                    continue
                base = TEST / "open_images" if split == "test" else OUT / split
                save(im, base / "not_a_wall" / f"{folder.name}_{f.stem}.jpg")
                if split == "train" and min(im.size) >= 380 and rng.random() < 0.5:
                    s = rng.randint(200, 280)
                    x, y = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
                    save(im.crop((x, y, x + s, y + s)), base / "not_a_wall" / f"{folder.name}_{f.stem}_zoom.jpg")
            start += n
    own = [p for p in sorted(OWN.rglob("*")) if p.suffix.lower() in EXT] if OWN.is_dir() else []
    for i, f in enumerate(own):
        try:
            save(ImageOps.exif_transpose(Image.open(f)), OUT / "train" / "not_a_wall" / f"own_{i:04d}.jpg")
        except Exception:
            bad += 1

    names, picks = ["door", "handle", "cabinet_door", "fridge_door"], {0: [], 1: [], 2: [], 3: []}
    root = next(iter((DATA / "external").glob("DoorDetect*/labels")), None)
    if root:
        for label in sorted(root.glob("*.txt")):
            img = next((p for p in (root.parent / "images").glob(label.stem + ".*")), None)
            if img is None or label.stem in used:  # DoorDetect also draws on Open Images: skip shared pictures
                continue
            W, H = Image.open(img).size
            best = {}
            for v in (line.split() for line in label.read_text().splitlines()):
                if len(v) == 5:
                    c, (x, y, w, h) = int(v[0]), map(float, v[1:])
                    b = (
                        max(0, int((x - w / 2) * W)),
                        max(0, int((y - h / 2) * H)),
                        min(W, int((x + w / 2) * W)),
                        min(H, int((y + h / 2) * H)),
                    )
                    if min(b[2] - b[0], b[3] - b[1]) >= 150:
                        best.setdefault(c, b)
            for c, b in best.items():
                picks[c].append((img, b))
        for c, items in picks.items():
            for img, b in rng.sample(items, min(100, len(items))):
                save(
                    Image.open(img).convert("RGB").crop(b),
                    TEST / "doordetect" / "not_a_wall" / f"{names[c]}_{img.stem}.jpg",
                )

    for name, d in [
        ("train", OUT / "train"),
        ("val", OUT / "val"),
        ("BD3 test", OUT / "test"),
        ("Web test", TEST / "open_images"),
        ("Door test", TEST / "doordetect"),
    ]:
        c = Counter(p.parent.name for p in d.rglob("*") if p.is_file())
        print(f"{name:10s}{sum(c.values()):6d}  {dict(sorted(c.items()))}")
    print(f"Own photos used: {len(own)}; unreadable: {bad}")


if __name__ == "__main__":
    main()
