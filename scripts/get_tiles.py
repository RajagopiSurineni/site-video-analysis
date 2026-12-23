"""Download pictures of CLEAN tiles, marble, granite and patterned surfaces, so patterns are not mistaken for cracks.

    python scripts/get_tiles.py
Three sources, each independent (if one fails, the others still run; run again to retry):
  minc       photos of tile, polished stone and wallpaper in real homes (MINC-2500, Cornell). About 2.1 GB is read
             online, but only the pictures needed are saved. Photos keep their own licences: internal POC use only.
  ambientcg  marble, granite, terrazzo, travertine and tile textures, CC0 (free for commercial use)
  dtd        marbled, veined and decorative patterns (Oxford DTD). For research purposes: internal POC use only.
Saved in data/clean_tiles_web/<source>_<kind>/.
"""

import argparse
import csv
import io
import json
import tarfile
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "data/clean_tiles_web"
MINC = "https://opensurfaces.cs.cornell.edu/static/minc/minc-2500.tar.gz"
MINC_KINDS = {"tile": 900, "polishedstone": 900, "wallpaper": 300}
DTD = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
DTD_KINDS = {k: 120 for k in ("marbled", "veined", "chequered", "interlaced", "paisley", "zigzagged", "grid")}
ACG = "https://ambientcg.com/api/v2/full_json?"
ACG_KINDS = ["marble", "granite", "terrazzo", "travertine", "onyx", "tiles"]
DAMAGED = ("damage", "broken", "crack", "dirty", "worn", "moss", "rust", "roof")


def open_url(url):
    """Open a web address."""
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "site-video-analysis/1.0"}), timeout=90
    )


def save(data, path, side=640):
    """Save a downloaded picture as a smaller JPG. False when it is too small to use."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if min(im.size) < 150:
        return False
    im.thumbnail((side, side))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=92)
    return True


def from_tar(url, source, quota):
    """Read a .tar.gz online and keep up to quota[kind] pictures from each folder named <kind>."""
    have = {k: len(list((OUT / f"{source}_{k}").glob("*.jpg"))) for k in quota}
    if all(have[k] >= n for k, n in quota.items()):
        print("  already complete")
        return
    seen, read = Counter(), 0
    with open_url(url) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for m in tar:
            read += 1
            if read % 5000 == 0:
                print(f"  read {read} files, kept {sum(seen.values())}", flush=True)
            p = Path(m.name)
            kind = p.parent.name
            if (
                not m.isfile()
                or kind not in quota
                or p.name.startswith(".")
                or p.suffix.lower() not in (".jpg", ".jpeg", ".png")
            ):
                continue
            if seen[kind] >= quota[kind]:
                if all(seen[k] >= n for k, n in quota.items()):
                    break
                continue
            dst = OUT / f"{source}_{kind}" / f"{p.stem}.jpg"
            try:
                if dst.exists() or save(tar.extractfile(m).read(), dst):
                    seen[kind] += 1
            except OSError:
                continue


def ambientcg():
    """Fetch the ambientCG textures that show no damage."""
    found = {}
    for kind in ACG_KINDS:
        q = urllib.parse.urlencode({"type": "Material", "q": kind, "include": "tagData", "limit": 100})
        with open_url(ACG + q) as r:
            for a in json.load(r).get("foundAssets", []):
                words = (a["assetId"] + " " + " ".join(map(str, a.get("tags") or []))).lower()
                if not any(w in words for w in DAMAGED):
                    found.setdefault(a["assetId"], kind)

    def one(item):
        asset, kind = item
        dst = OUT / f"ambientcg_{kind}" / f"{asset}.jpg"
        if dst.exists():
            return None
        try:
            with open_url(f"https://ambientcg.com/get?file={asset}_1K-JPG.zip") as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            name = next(n for n in z.namelist() if n.lower().endswith("_color.jpg"))
            save(z.read(name), dst, side=1024)
        except Exception as ex:
            return f"{asset}: {ex!r}"

    print(f"  {len(found)} textures to fetch", flush=True)
    with ThreadPoolExecutor(4) as pool:
        errors = [e for e in pool.map(one, found.items()) if e]
    if errors:
        print(f"  {len(errors)} failed, e.g. {errors[0]}")


def main():
    """Run the three downloads and list the sources."""
    jobs = {
        "ambientcg": ambientcg,
        "dtd": lambda: from_tar(DTD, "dtd", DTD_KINDS),
        "minc": lambda: from_tar(MINC, "minc", MINC_KINDS),
    }
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(jobs))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, job in jobs.items():
        if a.only in (None, name):
            print(f"== {name}", flush=True)
            try:
                job()
            except Exception as ex:
                print(f"  PROBLEM with {name}: {ex!r}")
    total = 0
    with open(OUT / "sources.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "source"])
        for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
            files = sorted(d.glob("*.jpg"))
            total += len(files)
            print(f"  {d.name:28s}{len(files):5d}")
            w.writerows([[f"{d.name}/{f.name}", d.name.split("_")[0]] for f in files])
    print(f"Saved {total} pictures in {OUT}")


if __name__ == "__main__":
    main()
