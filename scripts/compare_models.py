"""Compare trained models on photos none of them was trained on, using the same verdicts as the app.

    python scripts/compare_models.py                       # current model against v6
    python scripts/compare_models.py --models a.pt b.pt
Major and minor crack count as one "crack" class, so 7-class and 6-class models compare fairly.
"""
import argparse
from pathlib import Path

from PIL import Image

from predictor import GROUP_OF, ROOT, Predictor

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def run(pr, folder):
    """-> list of (true class, most likely class, app status, crack reported?)"""
    out = []
    for f in sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXT):
        true = GROUP_OF.get(f.parent.name, f.parent.name)
        r = pr.analyse(pr.prepare(Image.open(f)))
        g = pr._groups(pr._probs([pr.prepare(Image.open(f))])[0])
        out.append((true, max(g, key=g.get), r["status"], any(d["group"] == "crack" for d in r["defects"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["runs/v5/best_model.pt", "runs/v6/best_model.pt"])
    a = ap.parse_args()
    sets = [("YOUR photos", ROOT / "data/own_test"), ("BD3", ROOT / "data/v3/test"), ("Crack holdout", ROOT / "data/crack_holdout"), ("SDNET", ROOT / "data/sdnet_test"),
            ("Web objects", ROOT / "data/not_wall_test/open_images"), ("Doors", ROOT / "data/not_wall_test/doordetect"),
            ("Clean tiles", ROOT / "data/tile_test/clean"), ("Made-up cracked tiles", ROOT / "data/tile_test/madeup_cracks")]
    sets = [(n, d) for n, d in sets if d.is_dir()]
    table, order = {}, []
    for m in a.models:
        pr = Predictor(model_path=m)
        print(f"Checking {m} on {pr.device} ...", flush=True)
        for name, folder in sets:
            rows = run(pr, folder)
            if not rows:
                continue
            if rows and all(r[0] == "not_a_wall" for r in rows):
                for label, st in (("false defects", "defect"), ("unsure", "unsure"), ("reported as not a wall", "not_wall")):
                    key, k = f"{name}: {label}", sum(r[2] == st for r in rows)
                    if key not in table:
                        table[key] = []
                        order.append(key)
                    table[key].append(f"{k}/{len(rows)} ({100 * k / len(rows):.1f}%)")
                continue
            crack, plain = [r for r in rows if r[0] == "crack"], [r for r in rows if r[0] == "plain"]
            other = [r for r in rows if r[0] != "crack"]
            stats = [("most likely class correct", sum(r[0] == r[1] for r in rows), len(rows)),
                     ("cracks reported as crack", sum(r[3] for r in crack), len(crack)),
                     ("cracks missed (no defect/not a wall)", sum(r[2] in ("no_defect", "not_wall") for r in crack), len(crack))]
            if other:
                stats.append(("wrongly reported as crack", sum(r[3] for r in other), len(other)))
            if plain:
                stats.append(("clean ones with a false defect", sum(r[2] == "defect" for r in plain), len(plain)))
                stats.append(("clean ones reported clean", sum(r[2] == "no_defect" for r in plain), len(plain)))
            for label, k, n in stats:
                key = f"{name}: {label}"
                if key not in table:
                    table[key] = []
                    order.append(key)
                table[key].append(f"{k}/{n} ({100 * k / max(n, 1):.1f}%)")
    names = [Path(m).parent.name for m in a.models]
    text = "\n".join([f"{'':58s}" + "".join(f"{n:>20s}" for n in names)] +
                     [f"{k:58s}" + "".join(f"{v:>20s}" for v in table[k]) for k in order])
    print("\n" + text)
    (ROOT / a.models[-1]).parent.joinpath("comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
