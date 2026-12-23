"""Run the trained wall-defect model on photos and write a report.

Used by app.py (the upload page). Also works from the command line:
    python scripts/predictor.py data/ziya_test_set            # a folder (sub-folders are read too)
    python scripts/predictor.py photo.jpg --out reports/test1  # a single image

How an image is judged
  - Images up to 640 px (the training scale) are classified whole, the way the model was trained.
  - Larger images are also cut into overlapping tiles (about 1/3 of the longest side, 224 to 512 px),
    so thin cracks are not lost when the photo is shrunk. Each tile that scores above the threshold gets a box on the marked-up image.
  - major_crack + minor_crack are added together into one "crack" score. Which of the two was more
    likely is shown only as a hint, because the boundary between them is not agreed with the client.
  - A defect found only on the whole photo has no tile to mark, so the model's class activation map
    (which parts of the photo drove that class) is used to shade its approximate position.
  - If an area is clearly not plain (all defect scores together >= threshold) but no single type reaches
    the threshold, it is still marked, as "Defect, type unclear" with the likely types listed.
    (BD3 often mixes up peeling and spalling, so the model can be sure of damage but not of its type.)
  - Verdict per image: "defect" (a defect type, or an unclear defect, >= threshold), "no defect detected"
    (whole image looks plain and nothing scores 0.5 or more), "not checked: not a wall" (a door, window,
    fan, cupboard ...; only for models trained with a not_a_wall class), otherwise "unsure: review".
"""
import argparse
import csv
import datetime as dt
import html
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from torchvision import transforms

import arch

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

GROUP_OF = {"crack": "crack", "major_crack": "crack", "minor_crack": "crack", "peeling": "peeling", "stain": "stain",
            "spalling": "spalling", "algae": "algae", "plain": "plain"}
DEFECT_GROUPS = ["crack", "peeling", "stain", "spalling", "algae"]
LOW_PRIORITY = {"spalling", "algae"}          # mostly aged or outdoor surfaces in BD3
LABELS = {"crack": "Crack", "peeling": "Peeling", "stain": "Stain / mark", "spalling": "Spalling",
          "algae": "Algae", "plain": "No defect", "not_a_wall": "Not a wall", "unclear": "Defect, type unclear",
          "check": "Please check"}
COLOURS = {"crack": (220, 38, 38), "peeling": (234, 88, 12), "stain": (147, 51, 234),
           "spalling": (37, 99, 235), "algae": (22, 163, 74), "unclear": (202, 138, 4),
           "check": (250, 204, 21)}
LOW_DETAIL = 2.5              # none of 571 crack test photos scored below 2.8; a very blurry phone photo scored 2.3
LOW_DETAIL_NOTE = "Very little detail in this photo. If it is blurry, take it again: small defects would not be visible."
DISCLAIMER = ("Automated visual screening of the supplied images only. It is not a structural assessment, "
              "cannot see behind surfaces, and does not measure crack width. Every finding must be confirmed "
              "by an inspector. \"No defect detected\" applies only to what is visible in the image reviewed.")


def load_config():
    try:
        return json.loads((ROOT / "config.json").read_text()).get("image_stage", {})
    except Exception:
        return {}


def _positions(length, tile, stride):
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


class Predictor:
    def __init__(self, model_path=None, threshold=None, tile=None, stride=None, max_side=None, device=None, helper=False):
        cfg = load_config()
        self.model_path = Path(model_path or cfg.get("model", "runs/bd3_resnet18/best_model.pt"))
        if not self.model_path.is_absolute():
            self.model_path = ROOT / self.model_path
        self.threshold = float(threshold or cfg.get("threshold", 0.7))
        # how sure the model must be before a photo is called clear; never lower than the defect threshold
        self.clear_threshold = float(cfg.get("clear_threshold", 0))
        self.max_tile = int(tile or cfg.get("max_tile_px", 512))      # tiles are about 1/3 of the longest side,
        self.min_tile = int(cfg.get("min_tile_px", 224))               # kept between these two sizes
        self.overlap = float(stride or cfg.get("tile_overlap", 0.25))
        self.tile_above = int(cfg.get("tile_above_px", 640))
        self.max_side = int(max_side or cfg.get("max_side_px", 2048))
        self.device = device or arch.pick_device()        # GPU only

        ckpt = torch.load(self.model_path, map_location="cpu")
        self.classes = list(ckpt["classes"])
        self.img_size = int(ckpt.get("img_size", 256))
        self.arch = ckpt.get("arch", "resnet18")          # models made before DINOv2 was added have no "arch"
        model = arch.build(self.arch, len(self.classes), self.img_size)
        model.load_state_dict(ckpt["model"])
        self.model = model.eval().to(self.device)
        self.tf = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        # Optional second model (config: helper_model). It never names a defect. It does two jobs: marks areas as
        # "Please check" when it sees damage the main model called clean, and shades small photos more accurately.
        self.helper, self.helper_threshold = None, float(cfg.get("helper_threshold", 0.8))
        path = cfg.get("helper_model") if helper else None
        if path:
            path = Path(path) if Path(path).is_absolute() else ROOT / path
            if not path.exists():
                print(f"Note: helper model {path} not found, so there is no second opinion.")
            elif path.resolve() != Path(self.model_path).resolve():
                self.helper = Predictor(model_path=path, threshold=self.threshold, device=self.device)

    @torch.no_grad()
    def _probs(self, crops):
        out = []
        for i in range(0, len(crops), 32):
            x = torch.stack([self.tf(c) for c in crops[i:i + 32]]).to(self.device)
            out.extend(torch.softmax(self.model(x), 1).cpu().tolist())
        return out

    def _groups(self, p):
        g = {k: 0.0 for k in DEFECT_GROUPS + ["plain", "not_a_wall"]}
        for c, v in zip(self.classes, p):
            g[GROUP_OF.get(c, c)] = g.get(GROUP_OF.get(c, c), 0.0) + v
        return g

    @torch.no_grad()
    def locate(self, img, group, grid=32, cut=0.5):
        """Cells of the photo that drove the score for `group` (class activation map), as pixel boxes."""
        def pick(scores):
            return max((i for i, c in enumerate(self.classes) if GROUP_OF.get(c, c) == group), key=lambda i: scores[i].item())
        if self.arch == "resnet18":
            cam = arch.activation_map(self.model, self.tf(img).unsqueeze(0).to(self.device), pick)
        else:                                             # DINOv2: every patch "knows" the whole photo, so its map is
            cam, cut = self._window_map(img, group), 0.6  # no use for this. Score small overlapping windows instead.
        cam = nn.functional.interpolate(cam[None, None], size=(grid, grid), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        W, H = img.size
        return [[round(c * W / grid), round(r * H / grid), round((c + 1) * W / grid), round((r + 1) * H / grid)]
                for r, c in (cam >= cut).nonzero().tolist()]

    def _window_map(self, img, group, part=0.36, n=6, res=64):
        """Average score of `group` over n x n overlapping windows, as a res x res map."""
        W, H = img.size
        w, h = max(1, int(W * part)), max(1, int(H * part))
        boxes = [(round(i * (W - w) / (n - 1)), round(j * (H - h) / (n - 1))) for j in range(n) for i in range(n)]
        scores = [self._groups(p)[group] for p in self._probs([img.crop((x, y, x + w, y + h)) for x, y in boxes])]
        total, count = torch.zeros(res, res), torch.zeros(res, res)
        for (x, y), s in zip(boxes, scores):
            rows, cols = slice(y * res // H, (y + h) * res // H + 1), slice(x * res // W, (x + w) * res // W + 1)
            total[rows, cols] += s
            count[rows, cols] += 1
        return total / count.clamp(min=1)

    @staticmethod
    def detail(img):
        """How much fine detail a photo has. Blurry photos score very low, but so do perfectly smooth walls."""
        g = img.convert("L")
        g.thumbnail((640, 640))
        a = np.asarray(g, dtype=float)
        if min(a.shape) < 3:
            return 0.0
        lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
        return float(lap.var())

    def prepare(self, img):
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max(img.size) > self.max_side:
            img.thumbnail((self.max_side, self.max_side), Image.LANCZOS)
        return img

    def analyse(self, img):
        """img: a PIL image (already passed through prepare). Returns a dict describing the result."""
        W, H = img.size
        regions = [("whole", (0, 0, W, H))]
        if max(W, H) > self.tile_above:          # photos at or below training scale are judged whole
            tile = max(self.min_tile, min(self.max_tile, round(max(W, H) / 3)))
            stride = max(1, round(tile * (1 - self.overlap)))
            for y in _positions(H, tile, stride):
                for x in _positions(W, tile, stride):
                    regions.append(("tile", (x, y, min(x + tile, W), min(y + tile, H))))
        probs = self._probs([img.crop(b) for _, b in regions])
        groups = [self._groups(p) for p in probs]

        # Second opinion: areas the main model does not mark (and does not call "not a wall") but the helper is sure about
        second = [0.0] * len(regions)
        if self.helper:
            hp = [self.helper._groups(p) for p in self.helper._probs([img.crop(b) for _, b in regions])]
            second = [1.0 - h["plain"] - h["not_a_wall"] if gs["not_a_wall"] < 0.5 else 0.0 for h, gs in zip(hp, groups)]

        best = {}
        for g in DEFECT_GROUPS:
            i = max(range(len(regions)), key=lambda k: groups[k][g])
            best[g] = (groups[i][g], i)
        boxes, unclear = [], []
        for (kind, box), gs, other in zip(regions, groups, second):
            if kind != "tile":
                continue
            ranked = sorted(DEFECT_GROUPS, key=lambda g: -gs[g])
            top, any_defect = ranked[0], 1.0 - gs["plain"] - gs["not_a_wall"]
            if gs[top] >= self.threshold:
                boxes.append({"group": top, "score": round(gs[top], 3), "box": list(box)})
            elif any_defect >= self.threshold:
                cands = [g for g in ranked[:3] if gs[g] >= 0.15]
                boxes.append({"group": "unclear", "score": round(any_defect, 3), "box": list(box),
                              "candidates": [LABELS[g] for g in cands]})
                unclear.append((any_defect, cands))
            elif other >= self.helper_threshold:
                boxes.append({"group": "check", "score": round(other, 3), "box": list(box)})

        defects = []
        for g, (score, i) in sorted(best.items(), key=lambda kv: -kv[1][0]):
            if score >= self.threshold:
                d = {"group": g, "label": LABELS[g], "score": round(score, 3), "low_priority": g in LOW_PRIORITY}
                if g == "crack" and "major_crack" in self.classes:   # models with one crack class give no hint
                    p = dict(zip(self.classes, probs[0] if groups[0]["crack"] >= 0.5 else probs[i]))
                    d["hint"] = "looks major" if p.get("major_crack", 0) > p.get("minor_crack", 0) else "looks minor"
                defects.append(d)
        # Main result = the reported defect that explains the photo best: half its score on the whole photo,
        # half its average over all tiles. One small high-scoring patch can no longer take over the headline.
        tiles = [gs for (kind, _), gs in zip(regions, groups) if kind == "tile"] or [groups[0]]
        share = {g: 0.5 * groups[0][g] + 0.5 * sum(gs[g] for gs in tiles) / len(tiles) for g in DEFECT_GROUPS}
        for d in defects:
            d["share"] = round(share[d["group"]], 3)
        defects.sort(key=lambda d: -d["share"])
        if unclear:
            cands = []
            for _, cs in sorted(unclear, key=lambda t: -t[0]):
                cands += [LABELS[g] for g in cs if LABELS[g] not in cands]
            defects.append({"group": "unclear", "label": LABELS["unclear"], "score": round(max(u for u, _ in unclear), 3),
                            "low_priority": False, "hint": "likely " + " / ".join(cands[:3]).lower()})
            # a named defect type always heads the list; "type unclear" comes after it
        whole = groups[0]
        max_defect = max(1.0 - gs["plain"] - gs["not_a_wall"] for gs in groups)
        clear = min(whole["plain"] + whole["not_a_wall"], 1.0)
        not_wall = 0.5 * whole["not_a_wall"] + 0.5 * sum(gs["not_a_wall"] for gs in tiles) / len(tiles)
        clear_at = max(self.clear_threshold, self.threshold)
        skipped = sum(k == "tile" and gs["not_a_wall"] >= 0.5 for (k, _), gs in zip(regions, groups))
        checks = [b["score"] for b in boxes if b["group"] == "check"]
        if not defects and second[0] >= self.helper_threshold:     # nothing named, but the helper objects to the whole photo
            checks.append(round(second[0], 3))
        if defects:
            status, primary, conf = "defect", defects[0]["group"], defects[0]["score"]
        elif checks:
            status, primary, conf = "unsure", "check", max(checks)
        elif clear >= clear_at and max_defect < 0.5 and not_wall >= 0.5:
            status, primary, conf = "not_wall", "not_a_wall", round(not_wall, 3)
        elif clear >= clear_at and max_defect < 0.5:
            status, primary, conf = "no_defect", "plain", round(clear, 3)
        else:
            status, primary, conf = "unsure", max(best, key=lambda g: best[g][0]), round(max_defect, 3)

        marked = {b["group"] for b in boxes}
        heat = {}
        for g in [d["group"] for d in defects if d["group"] != "unclear" and d["group"] not in marked]:
            # the helper shades better, but only ask it when it agrees that this defect is there
            agrees = self.helper and self.helper._groups(self.helper._probs([img])[0])[g] >= 0.5
            heat[g] = self.helper.locate(img, g, cut=0.5 if g == "crack" else 0.4) if agrees else self.locate(img, g)
        if checks:
            defects.append({"group": "check", "label": LABELS["check"], "score": max(checks), "low_priority": False,
                            "hint": "the second model sees possible damage here"})

        top3 = sorted(zip(self.classes, probs[0]), key=lambda t: -t[1])[:3]
        return {"width": W, "height": H, "tiles": len(regions) - 1, "status": status, "primary": primary,
                "primary_label": LABELS.get(primary, primary), "confidence": conf, "defects": defects,
                "low_detail": self.detail(img) < LOW_DETAIL, "boxes": boxes, "heat": heat, "skipped_tiles": skipped, "top3_whole_image": [{"class": c, "p": round(v, 3)} for c, v in top3],
                "device": str(self.device)}

    @staticmethod
    def annotate(img, result):
        """Shade the flagged areas of the image, one colour per defect type, with an outline and a legend."""
        out = img.convert("RGBA")
        W, H = out.size
        w = max(2, round(max(W, H) / 400))
        legend = []
        for g in ["check"] + DEFECT_GROUPS + ["unclear"]:
            boxes = [b for b in result["boxes"] if b["group"] == g]
            cells = result.get("heat", {}).get(g, [])
            if not boxes and not cells:
                continue
            mask = Image.new("L", (W, H), 0)
            md = ImageDraw.Draw(mask)
            for b in boxes:
                md.rectangle(b["box"], fill=255)
            for c in cells:
                md.rectangle(c, fill=255)
            col = COLOURS[g]
            out = Image.alpha_composite(out, Image.composite(Image.new("RGBA", (W, H), col + (70,)),
                                                              Image.new("RGBA", (W, H), (0, 0, 0, 0)), mask))
            edge = mask.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(2 * w + 1))
            out = Image.alpha_composite(out, Image.composite(Image.new("RGBA", (W, H), col + (255,)),
                                                              Image.new("RGBA", (W, H), (0, 0, 0, 0)), edge))
            score = max([b["score"] for b in boxes] + [d["score"] for d in result["defects"] if d["group"] == g])
            legend.append((LABELS[g] if g == "check" else f"{LABELS[g]} {score:.2f}", col))
        d = ImageDraw.Draw(out)
        size = max(12, round(max(W, H) / 45))
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:                                  # older Pillow
            font = ImageFont.load_default()
        y = pad = max(6, size // 2)
        for text, col in legend:
            tw = d.textlength(text, font=font)
            d.rectangle([pad, y, pad + tw + size, y + size * 1.5], fill=col + (255,))
            ink = (31, 41, 51, 255) if col == COLOURS["check"] else (255, 255, 255, 255)
            d.text((pad + size / 2, y + size * 0.22), text, fill=ink, font=font)
            y += round(size * 1.8)
        return out.convert("RGB")


# ---------------------------------------------------------------- reports
def slug(text):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-")[:40] or "batch"


def new_report_dir(title=""):
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = ROOT / "reports" / (stamp + ("_" + slug(title) if title else ""))
    (d / "images").mkdir(parents=True, exist_ok=True)
    return d


def save_item(report_dir, idx, name, img, result, predictor):
    """Save original + marked-up copy for one image and return the row stored in the report."""
    base = f"{idx:03d}_{slug(Path(name).stem)}"
    img.save(report_dir / "images" / f"{base}.jpg", quality=90)
    predictor.annotate(img, result).save(report_dir / "images" / f"{base}_marked.jpg", quality=90)
    return {"file": name, "image": f"images/{base}.jpg", "marked": f"images/{base}_marked.jpg", **result}


def write_report(report_dir, items, title, predictor):
    counts = {"defect": 0, "no_defect": 0, "unsure": 0, "not_wall": 0, "error": 0}
    for it in items:
        counts[it.get("status", "error")] = counts.get(it.get("status", "error"), 0) + 1
    meta = {"title": title or report_dir.name, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "model": str(predictor.model_path.relative_to(ROOT)) if predictor.model_path.is_relative_to(ROOT)
            else str(predictor.model_path), "threshold": predictor.threshold, "device": str(predictor.device),
            "images": len(items), "counts": counts, "disclaimer": DISCLAIMER}
    (report_dir / "results.json").write_text(json.dumps({"meta": meta, "items": items}, indent=2))
    with open(report_dir / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "status", "result", "confidence", "all_defects", "crack_hint", "boxes", "review_status"])
        for it in items:
            if it.get("status") == "error":
                w.writerow([it["file"], "error", it.get("error", ""), "", "", "", "", ""])
                continue
            hint = next((d.get("hint", "") for d in it["defects"] if d["group"] == "crack"), "")
            w.writerow([it["file"], it["status"], it["primary_label"], it["confidence"],
                        "; ".join(f"{d['label']} {d['score']:.2f}" for d in it["defects"]), hint,
                        len(it["boxes"]), "pending review"])
    (report_dir / "report.html").write_text(render_html(meta, items), encoding="utf-8")
    return meta


def render_html(meta, items):
    e = html.escape
    status_txt = {"defect": "Defect found", "no_defect": "No defect detected", "unsure": "Unsure: review", "not_wall": "Not checked: not a wall",
                  "error": "Could not read"}
    cards = []
    for it in items:
        st = it.get("status", "error")
        if st == "error":
            cards.append(f'<article class="card"><h3>{e(it["file"])}</h3><p class="badge error">Could not read</p>'
                         f'<p>{e(it.get("error", ""))}</p></article>')
            continue
        dl = "".join(f'<li><b>{e(d["label"])}</b> {d["score"]:.0%}'
                     f'{" · " + e(d["hint"]) if d.get("hint") else ""}'
                     f'{" · low priority for new interiors" if d["low_priority"] else ""}</li>' for d in it["defects"])
        dl = dl or "<li>No defect class above the threshold</li>"
        top = ", ".join(f'{e(t["class"])} {t["p"]:.0%}' for t in it["top3_whole_image"])
        cards.append(f'''<article class="card">
  <a href="{e(it["marked"])}" target="_blank"><img src="{e(it["marked"])}" alt="{e(it["file"])}"></a>
  <div class="body"><h3>{e(it["file"])}</h3>
  <p class="badge {st}">{status_txt[st]}{": " + e(it["primary_label"]) if st not in ("no_defect", "not_wall") else ""} · {it["confidence"]:.0%}</p>
  <ul>{dl}</ul>
  {f'<p class="note">{e(LOW_DETAIL_NOTE)}</p>' if it.get("low_detail") else ""}
  <p class="small">Whole image, top 3: {top}<br>{it["width"]}×{it["height"]} px, {f'{it["tiles"]} tiles checked, {len(it["boxes"])} marked, {it.get("skipped_tiles", 0)} skipped as not a wall' if it["tiles"] else "judged as a whole photo"}{"; shaded position is approximate" if it.get("heat") else ""} · <a href="{e(it["image"])}" target="_blank">original</a></p>
  <p class="small">Inspector review: ☐ confirmed ☐ rejected ☐ edited</p></div></article>''')
    c = meta["counts"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{e(meta["title"])}</title>
<style>
body{{font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1f2933}}
header{{background:#1f2933;color:#fff;padding:24px 32px}}header h1{{margin:0 0 4px;font-size:22px}}
header p{{margin:0;opacity:.8}}main{{padding:24px 32px;max-width:1200px;margin:auto}}
.summary{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}}
.summary div{{background:#fff;border-radius:8px;padding:12px 18px;box-shadow:0 1px 2px #0001}}
.summary b{{font-size:22px;display:block}}.note{{background:#fff8e6;border-left:4px solid #e3a008;padding:10px 14px;border-radius:4px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px;margin-top:20px}}
.card{{background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px #0002;break-inside:avoid}}
.card img{{width:100%;height:240px;object-fit:contain;background:#111;display:block}}.body{{padding:12px 16px}}
.card h3{{margin:0 0 6px;font-size:15px;word-break:break-all}}ul{{margin:6px 0;padding-left:18px}}
.badge{{display:inline-block;padding:3px 10px;border-radius:99px;font-weight:600;font-size:13px;margin:0}}
.defect{{background:#fde8e8;color:#9b1c1c}}.no_defect{{background:#def7ec;color:#03543f}}.not_wall{{background:#e5e7eb;color:#374151}}
.unsure{{background:#fdf6b2;color:#723b13}}.error{{background:#e5e7eb;color:#374151}}.small{{font-size:12.5px;color:#52606d}}
@media print{{header{{background:none;color:#000}}.card img{{height:200px}}}}
</style></head><body>
<header><h1>{e(meta["title"])}</h1><p>Image defect screening · {e(meta["created"])} · {meta["images"]} image(s)</p></header>
<main>
<div class="summary"><div><b>{c.get("defect",0)}</b>defect found</div><div><b>{c.get("unsure",0)}</b>unsure: review</div>
<div><b>{c.get("no_defect",0)}</b>no defect detected</div><div><b>{c.get("not_wall",0)}</b>not checked: not a wall</div>
<div><b>{c.get("error",0)}</b>could not read</div></div>
<p class="note">{e(meta["disclaimer"])}</p>
<div class="grid">{"".join(cards)}</div>
<p class="small">Model: {e(meta["model"])} · threshold {meta["threshold"]} · device {e(meta["device"])}.
Crack width is not measured, so cracks are not graded as major or minor.</p>
</main></body></html>"""


# ---------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description="Analyse images with the trained wall-defect model.")
    ap.add_argument("input", help="an image or a folder of images")
    ap.add_argument("--out", help="report folder (default: reports/<date-time>_<name>)")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--model")
    a = ap.parse_args()

    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise SystemExit(f"No images found in {src}")
    pr = Predictor(model_path=a.model, threshold=a.threshold, helper=True)
    out = Path(a.out) if a.out else new_report_dir(src.stem)
    (out / "images").mkdir(parents=True, exist_ok=True)
    print(f"Device: {pr.device}  model: {pr.model_path}  threshold: {pr.threshold}  images: {len(files)}")

    items, by_folder = [], {}
    for i, f in enumerate(files, 1):
        name = str(f.relative_to(src)) if src.is_dir() else f.name
        try:
            img = pr.prepare(Image.open(f))
            item = save_item(out, i, name, img, pr.analyse(img), pr)
        except Exception as ex:                       # unreadable file: record it and carry on
            item = {"file": name, "status": "error", "error": str(ex)}
        items.append(item)
        folder = f.parent.name if src.is_dir() else ""
        by_folder.setdefault(folder, []).append(item)
        print(f"  {name:45s} {item['status']:10s} {item.get('primary_label', ''):14s} {item.get('confidence', 0):.2f}")

    meta = write_report(out, items, src.stem, pr)
    print("\nSummary:", meta["counts"])
    if len(by_folder) > 1:
        for folder, its in sorted(by_folder.items()):
            n = len(its)
            k = sum(1 for it in its if it.get("primary") == "crack" and it["status"] == "defect")
            print(f"  {folder:20s} {n:3d} images, crack found in {k}")
    print(f"\nReport: {out / 'report.html'}")


if __name__ == "__main__":
    main()
