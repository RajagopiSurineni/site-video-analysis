"""Build the v5 training data: v4 + clean tiles, marble, granite and patterns as "plain" (no defect).

    python scripts/add_tiles.py
Needs data/v4 (add_not_a_wall.py) and data/clean_tiles_web (get_tiles.py). Your own CLEAN photos in data/clean_tiles
are added too. So that the model does not learn to ignore cracked tiles, real crack lines from the wall photos are
also blended onto clean tiles and added to "crack" (made-up pictures, named madeup_*).
Writes:
  data/v5/train, val, test         test = the unchanged BD3 test photos
  data/tile_test/clean/plain       clean tiles never used in training
  data/tile_test/madeup_cracks/crack   cracks and tiles never used in training, blended together
"""
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

DATA = Path(__file__).resolve().parent.parent / "data"
WEB, OWN, V4, OUT, TEST = DATA / "clean_tiles_web", DATA / "clean_tiles", DATA / "v4", DATA / "v5", DATA / "tile_test"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
USE = {"ambientcg_granite", "ambientcg_marble", "ambientcg_terrazzo", "ambientcg_tiles", "dtd_marbled", "dtd_chequered",
       "dtd_interlaced", "dtd_paisley", "dtd_zigzagged", "minc_tile", "minc_polishedstone", "minc_wallpaper"}
MADE_UP = {"train": 500, "val": 60, "test": 150}
PAD = np.array([124, 117, 104])                           # grey border that MINC adds at photo edges


def crops(path, rng):
    """Close-ups of the surface itself."""
    im, source = Image.open(path).convert("RGB"), path.parent.name.split("_")[0]
    W, H = im.size
    if source == "minc":                                  # only the middle is sure to show the labelled material
        s = 170
        c = im.crop(((W - s) // 2, (H - s) // 2, (W + s) // 2, (H + s) // 2))
        near_pad = (np.abs(np.asarray(c, dtype=int) - PAD).max(2) <= 4).mean()
        return [] if near_pad > 0.05 else [c]
    if source == "ambientcg":                             # flat scans: several zoom levels
        out = []
        for part in (1.0, 0.5, 0.3):
            s = int(min(W, H) * part)
            x, y = rng.randint(0, W - s), rng.randint(0, H - s)
            out.append(im.crop((x, y, x + s, y + s)))
        return out
    return [im]


def add_crack(tile, crack_path, rng):
    """Multiply the dark crack lines of a wall photo onto a tile. None unless the crack is clearly visible."""
    t = np.asarray(tile.resize((320, 320), Image.LANCZOS), dtype=float)
    grey = t.mean(2)
    if grey.mean() < 95 or grey.std() > 38:               # too dark or too busy for a crack to stand out
        return None
    g = Image.open(crack_path).convert("L")
    W, H = g.size
    g = g.crop((int(W * .04), int(H * .04), int(W * .96), int(H * .96))).resize((320, 320), Image.LANCZOS)
    g = g.rotate(rng.choice((0, 90, 180, 270)))
    a = np.asarray(g, dtype=float) + 1
    ratio = np.clip(a / (np.asarray(g.filter(ImageFilter.GaussianBlur(14)), dtype=float) + 1), 0, 1)
    depth = np.clip((0.84 - ratio) / 0.3, 0, 1)           # 0 = no crack, 1 = darkest part of the crack
    line = depth > 0.5
    # needs a real line: enough dark pixels, spread over a good part of the picture
    if not 0.008 < line.mean() < 0.08 or max(line.any(0).mean(), line.any(1).mean()) < 0.55:
        return None
    out = t * (1 - 0.8 * depth[..., None])
    if grey[line].mean() - out.mean(2)[line].mean() < max(45, 1.6 * grey.std()):
        return None
    return Image.fromarray(out.astype("uint8"))


def save(im, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = im.convert("RGB")
    im.thumbnail((512, 512))
    im.save(path, quality=92)


def main():
    if not (V4 / "train").is_dir() or not WEB.is_dir():
        raise SystemExit("Needs data/v4 and data/clean_tiles_web. Run add_not_a_wall.py and get_tiles.py first.")
    for d in (OUT, TEST):                                 # generated folders only
        if d.exists():
            shutil.rmtree(d)
    print("Copying the v4 data ...", flush=True)
    for split in ("train", "val", "test"):
        shutil.copytree(V4 / split, OUT / split, ignore=shutil.ignore_patterns(".*"))

    print("Adding clean tiles ...", flush=True)
    rng, clean, skipped = random.Random(7), {"train": [], "val": [], "test": []}, 0
    for folder in sorted(p for p in WEB.iterdir() if p.name in USE):
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXT)
        rng.shuffle(files)
        for i, f in enumerate(files):
            split = "test" if i < 0.15 * len(files) else "val" if i < 0.25 * len(files) else "train"
            cs = crops(f, rng)
            skipped += not cs
            for k, c in enumerate(cs):
                base = TEST / "clean" if split == "test" else OUT / split
                save(c, base / "plain" / f"{folder.name}_{f.stem}_{k}.jpg")
                if folder.name.startswith(("ambientcg", "dtd_marbled", "minc_tile")):
                    clean[split].append(c.copy())         # surfaces that can carry a made-up crack
    own = [p for p in sorted(OWN.rglob("*")) if p.suffix.lower() in EXT] if OWN.is_dir() else []
    for i, f in enumerate(own):                           # whole photo + 6 close-ups each
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        im.thumbnail((2048, 2048))
        save(im, OUT / "train" / "plain" / f"own_{i:03d}.jpg")
        s = min(im.size) // 3
        for k in range(6):
            x, y = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
            save(im.crop((x, y, x + s, y + s)), OUT / "train" / "plain" / f"own_{i:03d}_{k}.jpg")

    print("Making cracked tiles ...", flush=True)
    for split, n in MADE_UP.items():
        cracks = sorted(p for p in (V4 / split / "crack").iterdir() if p.name.startswith(("major", "minor")))
        made = tries = 0
        while made < n and tries < n * 80:
            tries += 1
            im = add_crack(rng.choice(clean[split]), rng.choice(cracks), rng)
            if im is not None:
                base = TEST / "madeup_cracks" if split == "test" else OUT / split
                save(im, base / "crack" / f"madeup_{made:04d}.jpg")
                made += 1

    for name, d in [("train", OUT / "train"), ("val", OUT / "val"), ("BD3 test", OUT / "test"), ("Tile test", TEST)]:
        c = Counter(p.parent.name for p in d.rglob("*") if p.is_file())
        print(f"{name:10s}{sum(c.values()):6d}  {dict(sorted(c.items()))}")
    print(f"Own tile photos used: {len(own)}; skipped (grey border): {skipped}")


if __name__ == "__main__":
    main()
