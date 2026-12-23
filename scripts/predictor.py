"""Run the trained wall-defect model on photos and write a report.

Used by app.py (the upload page). Also works from the command line:
    python scripts/predictor.py data/ziya_test_set             # a folder (sub-folders are read too)
    python scripts/predictor.py photo.jpg --out reports/test1  # a single photo

How a photo is judged
  - Photos up to 640 px are judged whole. Larger ones are also cut into overlapping areas (about 1/3 of the longest
    side, 224 to 512 px), so thin cracks are not lost when the photo is shrunk.
  - An area where one defect type reaches the threshold is marked with that type. If all defect scores together reach
    it but no single type does, the area is marked "Defect, type unclear".
  - An area the main model does not mark, but the second model (config: helper_model) is sure about, is marked
    "Please check". This can be switched off (config: second_opinion).
  - A defect found only on the whole photo has no area to mark, so its approximate position is shaded.
  - Verdict per photo: "defect", "no_defect" (looks plain and nothing scores 0.5 or more), "not_wall" (a door, window,
    fan ...), otherwise "unsure".
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

import arch
from common import COLOURS, DEFECT_GROUPS, GROUP_OF, IMAGE_EXT, LABELS, LOW_PRIORITY, ROOT, load_settings

LOW_DETAIL = 2.5  # none of 571 crack test photos scored below 2.8; a very blurry phone photo scored 2.3


def positions(length, tile, stride):
    """Start points of overlapping tiles that together cover `length`."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def damage(scores):
    """All defect scores of one area together."""
    return 1.0 - scores["plain"] - scores["not_a_wall"]


def full_path(path):
    """A model path from config.json or the command line, seen from the project folder."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


class Predictor:
    """The trained model, ready to judge photos. helper=True also loads the second model."""

    def __init__(self, model_path=None, threshold=None, device=None, helper=False):
        cfg = load_settings("image_stage")
        self.model_path = full_path(model_path or cfg.get("model", "runs/bd3_resnet18/best_model.pt"))
        if not self.model_path.exists():
            raise SystemExit(f"Model not found: {self.model_path}")
        self.threshold = float(threshold or cfg.get("threshold", 0.7))
        self.clear_threshold = float(cfg.get("clear_threshold", 0))  # how sure it must be to call a photo clear
        self.max_tile = int(cfg.get("max_tile_px", 512))
        self.min_tile = int(cfg.get("min_tile_px", 224))
        self.overlap = float(cfg.get("tile_overlap", 0.25))
        self.tile_above = int(cfg.get("tile_above_px", 640))
        self.max_side = int(cfg.get("max_side_px", 2048))
        self.device = device or arch.pick_device()  # GPU only
        self._load_model()
        self.helper = None
        self.helper_threshold = float(cfg.get("helper_threshold", 0.8))
        self.second_opinion = bool(cfg.get("second_opinion", True))  # False: the helper only shades small photos
        if helper and cfg.get("helper_model"):
            self._load_helper(full_path(cfg["helper_model"]))

    def _load_model(self):
        saved = torch.load(self.model_path, map_location="cpu", weights_only=True)
        self.classes = list(saved["classes"])
        self.img_size = int(saved.get("img_size", 256))
        self.arch = saved.get("arch", "resnet18")  # models made before DINOv2 was added have no "arch"
        model = arch.build(self.arch, len(self.classes), self.img_size)
        model.load_state_dict(saved["model"])
        self.model = model.eval().to(self.device)
        self.tf = arch.eval_transform(self.img_size)

    def _load_helper(self, path):
        """The second model never names a defect. It marks "Please check" areas and shades small photos."""
        if not path.exists():
            print(f"Note: helper model {path} not found, so there is no second opinion.")
        elif path.resolve() != self.model_path.resolve():
            self.helper = Predictor(model_path=path, threshold=self.threshold, device=self.device)

    def with_threshold(self, threshold):
        """The same models with another threshold, for one request. Changes nothing for anyone else."""
        other = copy.copy(self)
        other.threshold = threshold
        return other

    @property
    def second_opinion_name(self):
        """The model that marks "Please check", or None."""
        return self.helper.model_path.parent.name if self.helper and self.second_opinion else None

    # ------------------------------------------------------------ scores
    @torch.no_grad()
    def class_scores(self, crops):
        """Probability of every model class, for each picture."""
        out = []
        for i in range(0, len(crops), 32):
            x = torch.stack([self.tf(c) for c in crops[i : i + 32]]).to(self.device)
            out.extend(torch.softmax(self.model(x), 1).cpu().tolist())
        return out

    def group_scores(self, class_scores):
        """Class probabilities of one picture -> {defect type, "plain" or "not_a_wall": probability}."""
        scores = dict.fromkeys([*DEFECT_GROUPS, "plain", "not_a_wall"], 0.0)
        for name, p in zip(self.classes, class_scores, strict=True):
            scores[GROUP_OF.get(name, name)] += p
        return scores

    def scores(self, crops):
        """group_scores for each picture."""
        return [self.group_scores(p) for p in self.class_scores(crops)]

    # ------------------------------------------------------------ where on the photo
    def locate(self, img, group, grid=32, cut=None):
        """Cells of the photo that drove the score for `group`, as pixel boxes. The position is approximate."""

        def pick(scores):
            of_group = (i for i, c in enumerate(self.classes) if GROUP_OF.get(c, c) == group)
            return max(of_group, key=lambda i: scores[i].item())

        if self.arch == "resnet18":
            heat = arch.activation_map(self.model, self.tf(img).unsqueeze(0).to(self.device), pick)
        else:  # every DINOv2 patch "knows" the whole photo, so its own map is no use: score small windows instead
            heat = self._window_map(img, group)
        cut = cut or (0.5 if self.arch == "resnet18" else 0.6)
        heat = nn.functional.interpolate(heat[None, None], size=(grid, grid), mode="bilinear", align_corners=False)
        heat = heat[0, 0]
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-6)
        W, H = img.size
        return [
            [round(c * W / grid), round(r * H / grid), round((c + 1) * W / grid), round((r + 1) * H / grid)]
            for r, c in (heat >= cut).nonzero().tolist()
        ]

    def _window_map(self, img, group, part=0.36, n=6, res=64):
        """Average score of `group` over n x n overlapping windows, as a res x res map."""
        W, H = img.size
        w, h = max(1, int(W * part)), max(1, int(H * part))
        corners = [(round(i * (W - w) / (n - 1)), round(j * (H - h) / (n - 1))) for j in range(n) for i in range(n)]
        scores = [s[group] for s in self.scores([img.crop((x, y, x + w, y + h)) for x, y in corners])]
        total, count = torch.zeros(res, res), torch.zeros(res, res)
        for (x, y), s in zip(corners, scores, strict=True):
            rows = slice(y * res // H, (y + h) * res // H + 1)
            cols = slice(x * res // W, (x + w) * res // W + 1)
            total[rows, cols] += s
            count[rows, cols] += 1
        return total / count.clamp(min=1)

    def _shade(self, img, group):
        """Position of a defect that was seen on the whole photo only."""
        if self.helper and self.helper.scores([img])[0][group] >= 0.5:  # the helper shades better, if it agrees
            return self.helper.locate(img, group, cut=0.5 if group == "crack" else 0.4)
        return self.locate(img, group)

    # ------------------------------------------------------------ judging a photo
    @staticmethod
    def detail(img):
        """How much fine detail a photo has. Blurry photos score very low, but so do perfectly smooth walls."""
        grey = img.convert("L")
        grey.thumbnail((640, 640))
        a = np.asarray(grey, dtype=float)
        if min(a.shape) < 3:
            return 0.0
        edges = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
        return float(edges.var())

    def prepare(self, img):
        """Turn the photo the right way up and limit its size. Do this before analyse."""
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max(img.size) > self.max_side:
            img.thumbnail((self.max_side, self.max_side), Image.LANCZOS)
        return img

    def tiles(self, size):
        """The overlapping areas a photo of this size is cut into. None for small photos."""
        W, H = size
        if max(W, H) <= self.tile_above:
            return []
        tile = max(self.min_tile, min(self.max_tile, round(max(W, H) / 3)))
        stride = max(1, round(tile * (1 - self.overlap)))
        return [
            (x, y, min(x + tile, W), min(y + tile, H))
            for y in positions(H, tile, stride)
            for x in positions(W, tile, stride)
        ]

    def analyse(self, img):
        """Judge one photo (already passed through prepare). Returns a dict that describes the result."""
        W, H = img.size
        tiles = self.tiles(img.size)
        crops = [img] + [img.crop(t) for t in tiles]
        class_scores = self.class_scores(crops)
        scores = [self.group_scores(p) for p in class_scores]  # scores[0] is the whole photo, the rest are the tiles
        second = self._second_opinion(crops, scores)

        boxes = self._mark_areas(tiles, scores[1:], second[1:])
        defects = self._name_defects(scores, class_scores)
        sure = {t: damage(s) for t, s in zip(tiles, scores[1:], strict=True)}
        unclear = [b for b in boxes if b["group"] == "unclear"]
        unclear.sort(key=lambda b: -sure[tuple(b["box"])])  # surest first
        checks = [b["score"] for b in boxes if b["group"] == "check"]
        if not defects and not unclear and second[0] >= self.helper_threshold:
            checks.append(round(second[0], 3))  # nothing named, but the helper objects to the whole photo
        marked = {b["group"] for b in boxes}
        heat = {d["group"]: self._shade(img, d["group"]) for d in defects if d["group"] not in marked}
        defects += self._unnamed(unclear, checks)

        status, primary, confidence = self._verdict(scores, defects)
        top3 = sorted(zip(self.classes, class_scores[0], strict=True), key=lambda t: -t[1])[:3]
        return {
            "width": W,
            "height": H,
            "tiles": len(tiles),
            "status": status,
            "primary": primary,
            "primary_label": LABELS.get(primary, primary),
            "confidence": confidence,
            "defects": defects,
            "low_detail": self.detail(img) < LOW_DETAIL,
            "boxes": boxes,
            "heat": heat,
            "skipped_tiles": sum(s["not_a_wall"] >= 0.5 for s in scores[1:]),
            "top3_whole_image": [{"class": c, "p": round(p, 3)} for c, p in top3],
            "device": str(self.device),
        }

    def _second_opinion(self, crops, scores):
        """How sure the helper is of damage in each picture; 0 where the main model says "not a wall"."""
        if not self.helper or not self.second_opinion:
            return [0.0] * len(crops)
        return [
            damage(h) if s["not_a_wall"] < 0.5 else 0.0 for h, s in zip(self.helper.scores(crops), scores, strict=True)
        ]

    def _mark_areas(self, tiles, scores, second):
        """The tiles that get a colour: a named defect, "unclear", or "check" (second opinion)."""
        boxes = []
        for box, s, other in zip(tiles, scores, second, strict=True):
            ranked = sorted(DEFECT_GROUPS, key=lambda g, s=s: -s[g])
            if s[ranked[0]] >= self.threshold:
                boxes.append({"group": ranked[0], "score": round(s[ranked[0]], 3), "box": list(box)})
            elif damage(s) >= self.threshold:
                likely = [LABELS[g] for g in ranked[:3] if s[g] >= 0.15]
                boxes.append({"group": "unclear", "score": round(damage(s), 3), "box": list(box), "candidates": likely})
            elif other >= self.helper_threshold:
                boxes.append({"group": "check", "score": round(other, 3), "box": list(box)})
        return boxes

    def _name_defects(self, scores, class_scores):
        """Defect types that reach the threshold anywhere. The one that explains the photo best comes first."""
        tiles = scores[1:] or scores[:1]
        defects = []
        for g in DEFECT_GROUPS:
            at = max(range(len(scores)), key=lambda i, g=g: scores[i][g])
            if scores[at][g] < self.threshold:
                continue
            # half its score on the whole photo, half its average over the tiles: one small patch cannot take over
            share = 0.5 * scores[0][g] + 0.5 * sum(s[g] for s in tiles) / len(tiles)
            defect = {
                "group": g,
                "label": LABELS[g],
                "score": round(scores[at][g], 3),
                "low_priority": g in LOW_PRIORITY,
                "share": round(share, 3),
            }
            if g == "crack" and "major_crack" in self.classes:  # only the first two models told these apart
                p = dict(zip(self.classes, class_scores[0 if scores[0]["crack"] >= 0.5 else at], strict=True))
                defect["hint"] = "looks major" if p["major_crack"] > p["minor_crack"] else "looks minor"
            defects.append(defect)
        return sorted(defects, key=lambda d: (-d["share"], -d["score"]))

    @staticmethod
    def _unnamed(unclear, checks):
        """List entries for areas without a defect type. They always come after the named defects."""
        out = []
        if unclear:
            likely = []
            for b in unclear:
                likely += [name for name in b["candidates"] if name not in likely]
            hint = "likely " + " / ".join(likely[:3]).lower()
            out.append({"group": "unclear", "score": unclear[0]["score"], "hint": hint})
        if checks:
            out.append({"group": "check", "score": max(checks), "hint": "the second model sees possible damage here"})
        return [{**d, "label": LABELS[d["group"]], "low_priority": False} for d in out]

    def _verdict(self, scores, defects):
        """-> (status, main result, confidence)"""
        if defects and defects[0]["group"] != "check":
            return "defect", defects[0]["group"], defects[0]["score"]
        if defects:
            return "unsure", "check", defects[0]["score"]
        whole, tiles = scores[0], scores[1:] or scores[:1]
        most_damage = max(damage(s) for s in scores)
        clear = min(whole["plain"] + whole["not_a_wall"], 1.0)
        if clear >= max(self.clear_threshold, self.threshold) and most_damage < 0.5:
            not_wall = 0.5 * whole["not_a_wall"] + 0.5 * sum(s["not_a_wall"] for s in tiles) / len(tiles)
            if not_wall >= 0.5:
                return "not_wall", "not_a_wall", round(not_wall, 3)
            return "no_defect", "plain", round(clear, 3)
        likeliest = max(DEFECT_GROUPS, key=lambda g: max(s[g] for s in scores))
        return "unsure", likeliest, round(most_damage, 3)


# ---------------------------------------------------------------- marked-up picture
def _legend(draw, entries, size):
    """Coloured labels in the top left corner."""
    font = ImageFont.load_default(size=size)
    y = pad = max(6, size // 2)
    for text, colour in entries:
        width = draw.textlength(text, font=font)
        draw.rectangle([pad, y, pad + width + size, y + size * 1.5], fill=(*colour, 255))
        ink = (31, 41, 51, 255) if colour == COLOURS["check"] else (255, 255, 255, 255)
        draw.text((pad + size / 2, y + size * 0.22), text, fill=ink, font=font)
        y += round(size * 1.8)


def annotate(img, result):
    """Shade the marked areas of the photo, one colour per defect type, with an outline and a legend."""
    out = img.convert("RGBA")
    W, H = out.size
    line = max(2, round(max(W, H) / 400))
    empty = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    entries = []
    for g in ["check", *DEFECT_GROUPS, "unclear"]:
        boxes = [b for b in result["boxes"] if b["group"] == g]
        cells = result.get("heat", {}).get(g, [])
        if not boxes and not cells:
            continue
        mask = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(mask)
        for box in [b["box"] for b in boxes] + cells:
            draw.rectangle(box, fill=255)
        edge = mask.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(2 * line + 1))
        for area, strength in ((mask, 70), (edge, 255)):
            tint = Image.new("RGBA", (W, H), (*COLOURS[g], strength))
            out = Image.alpha_composite(out, Image.composite(tint, empty, area))
        score = max([b["score"] for b in boxes] + [d["score"] for d in result["defects"] if d["group"] == g])
        entries.append((LABELS[g] if g == "check" else f"{LABELS[g]} {score:.2f}", COLOURS[g]))
    _legend(ImageDraw.Draw(out), entries, max(12, round(max(W, H) / 45)))
    return out.convert("RGB")


# ---------------------------------------------------------------- command line
def main():
    """Judge a photo or a folder of photos and write a report."""
    import report  # only the command line writes reports from here

    ap = argparse.ArgumentParser(description="Analyse photos with the trained wall-defect model.")
    ap.add_argument("input", help="a photo or a folder of photos")
    ap.add_argument("--out", help="report folder (default: reports/<date-time>_<name>)")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--model")
    a = ap.parse_args()

    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise SystemExit(f"No photos found in {src}")
    predictor = Predictor(model_path=a.model, threshold=a.threshold, helper=True)
    print(f"Device: {predictor.device}  model: {predictor.model_path}  threshold: {predictor.threshold}")
    out = Path(a.out) if a.out else report.new_report_dir(src.stem)
    photos = ((str(f.relative_to(src)) if src.is_dir() else f.name, f) for f in files)
    meta, _ = report.photo_report(photos, predictor, out, src.stem, progress=report.print_result)
    print("\nSummary:", meta["counts"])
    print(f"Report: {out / 'report.html'}")


if __name__ == "__main__":
    main()
