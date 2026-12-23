"""Report folders: the marked-up photos, report.html, results.json and results.csv."""

import csv
import datetime as dt
import json
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from PIL import Image

from common import COLOURS, DISCLAIMER, ROOT, relative
from predictor import annotate

REPORTS = ROOT / "reports"
LOW_DETAIL_NOTE = (
    "Very little detail in this photo. If it is blurry, take it again: small defects would not be visible."
)
STATUS_TEXT = {
    "defect": "Defect found",
    "no_defect": "No defect detected",
    "unsure": "Unsure: review",
    "not_wall": "Not checked: not a wall",
    "error": "Could not read",
}


def render(template, **values):
    """Fill in an HTML page from scripts/templates. All values are escaped, so file names cannot break the page."""
    env = Environment(loader=FileSystemLoader(Path(__file__).parent / "templates"), autoescape=True, trim_blocks=True)
    env.filters["percent"] = lambda v: f"{v:.0%}"
    env.globals["colours"] = {g: "#{:02x}{:02x}{:02x}".format(*c) for g, c in COLOURS.items()}
    return env.get_template(template).render(**values)


def now():
    """Local time without a time zone: reports are read on the computer that made them."""
    return dt.datetime.now().isoformat(timespec="seconds")


def slug(text):
    """A short version of a title that is safe in a file name."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-")[:40] or "batch"


def new_report_dir(title=""):
    """Make an empty folder reports/<date-time>_<title>/ with a place for the pictures."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = REPORTS / (stamp + ("_" + slug(title) if title else ""))
    (folder / "images").mkdir(parents=True, exist_ok=True)
    return folder


def save_item(folder, number, name, img, result):
    """Save the photo and its marked-up copy. Returns the row for results.json."""
    base = f"images/{number:03d}_{slug(Path(name).stem)}"
    img.save(folder / f"{base}.jpg", quality=90)
    annotate(img, result).save(folder / f"{base}_marked.jpg", quality=90)
    return {"file": name, "image": f"{base}.jpg", "marked": f"{base}_marked.jpg", **result}


def write_csv(path, header, rows):
    """One table as a .csv file."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([header, *rows])


def _csv_row(it):
    if it["status"] == "error":
        return [it["file"], "error", it["error"], "", "", "", ""]
    found = "; ".join(f"{d['label']} {d['score']:.2f}" for d in it["defects"])
    return [it["file"], it["status"], it["primary_label"], it["confidence"], found, len(it["boxes"]), "pending review"]


def print_result(it):
    """One line per photo, for the command line."""
    label, confidence = it.get("primary_label", ""), it.get("confidence", 0)
    print(f"  {it['file'][:45]:45s} {it['status']:10s} {label:14s} {confidence:.2f}")


def photo_report(photos, predictor, folder, title="", progress=None):
    """Judge (name, file) pairs and write the report into `folder`. Returns (meta, items).

    `file` is a path, or a function that opens the file.
    A file that cannot be read becomes an "error" row, so one bad photo does not stop the rest.
    """
    (folder / "images").mkdir(parents=True, exist_ok=True)
    items = []
    for number, (name, file) in enumerate(photos, 1):
        try:
            img = predictor.prepare(Image.open(file() if callable(file) else file))
            item = save_item(folder, number, name, img, predictor.analyse(img))
        except (OSError, ValueError, Image.DecompressionBombError) as ex:
            item = {"file": name, "status": "error", "error": str(ex)}
        items.append(item)
        if progress:
            progress(item)
    counts = {status: sum(it["status"] == status for it in items) for status in STATUS_TEXT}
    meta = {
        "title": title or folder.name,
        "created": now(),
        "model": relative(predictor.model_path),
        "threshold": predictor.threshold,
        "device": str(predictor.device),
        "images": len(items),
        "counts": counts,
        "disclaimer": DISCLAIMER,
    }
    (folder / "results.json").write_text(json.dumps({"meta": meta, "items": items}, indent=2), encoding="utf-8")
    header = ["file", "status", "result", "confidence", "all_defects", "boxes", "review_status"]
    write_csv(folder / "results.csv", header, map(_csv_row, items))
    page = render("photos.html", meta=meta, items=items, status_text=STATUS_TEXT, low_detail_note=LOW_DETAIL_NOTE)
    (folder / "report.html").write_text(page, encoding="utf-8")
    return meta, items
