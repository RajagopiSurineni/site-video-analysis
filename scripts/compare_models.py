"""Compare trained models on photos none of them was trained on, using the same verdicts as the app.

    python scripts/compare_models.py                       # the current model against v5
    python scripts/compare_models.py --models a.pt b.pt
Major and minor crack count as one "crack" class, so 7-class and 6-class models compare fairly.
"""

import argparse
from collections import namedtuple
from pathlib import Path

from PIL import Image

from common import GROUP_OF, IMAGE_EXT, ROOT, load_settings
from predictor import Predictor

SETS = {
    "YOUR photos": "own_test",
    "BD3": "v3/test",
    "ConViD, new places": "convid_test",
    "Crack holdout": "crack_holdout",
    "SDNET": "sdnet_test",
    "Web objects": "not_wall_test/open_images",
    "Doors": "not_wall_test/doordetect",
    "Clean tiles": "tile_test/clean",
    "Made-up cracked tiles": "tile_test/madeup_cracks",
}
Row = namedtuple("Row", "true likely status crack")  # right class, most likely class, app verdict, crack reported?


def run(model, folder):
    """Judge every photo in a test folder. The name of its sub-folder is the right answer."""
    rows = []
    for f in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT):
        img = model.prepare(Image.open(f))
        result, scores = model.analyse(img), model.scores([img])[0]
        crack = any(d["group"] == "crack" for d in result["defects"])
        rows.append(
            Row(GROUP_OF.get(f.parent.name, f.parent.name), max(scores, key=scores.get), result["status"], crack)
        )
    return rows


def statistics(rows):
    """[(what, how many, out of how many)] for one test set."""
    if all(r.true == "not_a_wall" for r in rows):
        wanted = {"false defects": "defect", "unsure": "unsure", "reported as not a wall": "not_wall"}
        return [(label, sum(r.status == s for r in rows), len(rows)) for label, s in wanted.items()]
    crack, plain = [r for r in rows if r.true == "crack"], [r for r in rows if r.true == "plain"]
    other, damaged = [r for r in rows if r.true != "crack"], [r for r in rows if r.true != "plain"]
    stones = [r for r in rows if r.true == "honeycombing"]
    missed = sum(r.status in ("no_defect", "not_wall") for r in crack)
    stats = [
        ("most likely class correct", sum(r.true == r.likely for r in rows), len(rows)),
        ("damage reported, any type", sum(r.status == "defect" for r in damaged), len(damaged)),
        ("honeycombing named correctly", sum(r.likely == "honeycombing" for r in stones), len(stones)),
        ("honeycombing reported as damage", sum(r.status == "defect" for r in stones), len(stones)),
        ("cracks reported as crack", sum(r.crack for r in crack), len(crack)),
        ("cracks missed (no defect/not a wall)", missed, len(crack)),
        ("wrongly reported as crack", sum(r.crack for r in other), len(other)),
        ("clean ones with a false defect", sum(r.status == "defect" for r in plain), len(plain)),
        ("clean ones reported clean", sum(r.status == "no_defect" for r in plain), len(plain)),
    ]
    return [s for s in stats if s[2]]


def main():
    """Print the comparison and save it next to the last model."""
    current = load_settings("image_stage").get("model", "runs/dino/best_model.pt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["runs/v5/best_model.pt", current])
    a = ap.parse_args()
    table = {}
    for path in a.models:
        model = Predictor(model_path=path)
        print(f"Checking {path} on {model.device} ...", flush=True)
        for name, folder in SETS.items():
            rows = run(model, ROOT / "data" / folder)
            for label, k, n in statistics(rows) if rows else []:
                table.setdefault(f"{name}: {label}", []).append(f"{k}/{n} ({100 * k / n:.1f}%)")
    lines = [f"{'':58s}" + "".join(f"{Path(m).parent.name:>20s}" for m in a.models)]
    lines += [f"{label:58s}" + "".join(f"{v:>20s}" for v in values) for label, values in table.items()]
    text = "\n".join(lines)
    print("\n" + text)
    (ROOT / a.models[-1]).parent.joinpath("comparison.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
