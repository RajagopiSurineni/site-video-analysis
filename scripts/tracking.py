"""Follows defects through a video, so that one defect seen in many frames becomes one finding."""

import io
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from common import NOT_NAMED, load_cv2

SMALL = 960  # camera movement is measured on frames of this size


# ---------------------------------------------------------------- boxes: [left, top, right, bottom]
def move_box(M, box):
    """The box after the camera movement M."""
    x0, y0, x1, y1 = box
    p = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], float) @ M.T
    return [*p.min(0), *p.max(0)]


def overlap(a, b):
    """Shared area as a part of the smaller box."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def around(boxes):
    """The smallest box that holds all boxes."""
    left, top, right, bottom = zip(*boxes, strict=True)
    return [min(left), min(top), max(right), max(bottom)]


# ---------------------------------------------------------------- camera movement
class View:
    """A small grey copy of a frame with its recognisable points."""

    def __init__(self, img):
        cv2 = load_cv2()
        self.k = min(1.0, SMALL / max(img.size))
        size = (round(img.width * self.k), round(img.height * self.k))
        self.grey = np.asarray(img.convert("L").resize(size, Image.BILINEAR))
        clear = cv2.createCLAHE(3.0, (8, 8)).apply(self.grey)  # brings out the faint texture of painted walls
        self.points, self.marks = cv2.ORB_create(nfeatures=1500, fastThreshold=7).detectAndCompute(clear, None)


def _movement_from_points(a, b, need):
    """Match recognisable points of two views. None when fewer than `need` of them agree."""
    cv2 = load_cv2()
    if a.marks is None or b.marks is None or min(len(a.points), len(b.points)) < need:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a.marks, b.marks, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.78 * p[1].distance]
    if len(good) < need:
        return None
    src = np.float32([a.points[m.queryIdx].pt for m in good])
    dst = np.float32([b.points[m.trainIdx].pt for m in good])
    M, agree = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5)
    if M is None or int(agree.sum()) < max(need, 0.25 * len(good)):
        return None
    if not 0.4 < float(np.hypot(M[0, 0], M[1, 0])) < 2.5:  # an unlikely zoom means a wrong match
        return None
    M = M.astype(float)
    M[:, :2] *= a.k / b.k
    M[:, 2] /= b.k
    return M


def _movement_from_whole(a, b):
    """For smooth walls without recognisable points: slide one whole frame over the other."""
    cv2 = load_cv2()
    if a.grey.shape != b.grey.shape:
        return None
    fa, fb = (cv2.GaussianBlur(v.grey, (0, 0), 1.5).astype(np.float32) for v in (a, b))
    (dx, dy), sure = cv2.phaseCorrelate(fa, fb, cv2.createHanningWindow(fa.shape[::-1], cv2.CV_32F))
    return None if sure < 0.12 else np.array([[1, 0, dx / b.k], [0, 1, dy / b.k]], float)


def movement(a, b, strict=False):
    """2x3 matrix taking places in view a to view b (full-size pixels), or None when they cannot be matched.

    strict: for scenes filmed at different times, where a wrong match would hide a second defect.
    """
    if strict:
        return _movement_from_points(a, b, 40)
    M = _movement_from_points(a, b, 14)
    return M if M is not None else _movement_from_whole(a, b)


# ---------------------------------------------------------------- one frame
def _touching(areas):
    """Split areas into lists of areas that touch each other."""
    areas, places = list(areas), []
    while areas:
        place, near = [areas.pop()], True
        while near:
            near = [b for b in areas if any(overlap(b["box"], c["box"]) > 0 for c in place)]
            place += near
            areas = [b for b in areas if b not in near]
        places.append(place)
    return places


def _describe(areas):
    """One damaged place: its box, the votes for each type and the best score of each type."""
    votes = Counter()
    for a in areas:
        votes[a["group"]] += a["score"] * (0.3 if a["group"] in NOT_NAMED else 1.0)
    group = votes.most_common(1)[0][0]
    top = {g: max(a["score"] for a in areas if a["group"] == g) for g in votes}
    box = around([a["box"] for a in areas])
    return {"areas": areas, "box": box, "votes": dict(votes), "group": group, "top": top, "score": top[group]}


def sightings(result):
    """The marked areas of one frame, joined into damaged places.

    Areas that touch are one place, except that cracks are always kept apart, so that a crack is never hidden in a
    finding named after the stain or peeling around it.
    """
    areas = [dict(b) for b in result["boxes"]]
    scores = {d["group"]: d["score"] for d in result["defects"]}
    for g, cells in result["heat"].items():  # seen on the whole frame but in no single area
        if cells:
            areas.append({"group": g, "box": around(cells), "score": scores[g]})
    cracks = _touching([a for a in areas if a["group"] == "crack"])
    others = _touching([a for a in areas if a["group"] != "crack"])
    # damage without a name next to a crack is taken as part of the crack
    for place in [p for p in others if all(a["group"] in NOT_NAMED for a in p)]:
        host = next((c for c in cracks if len(_touching(c + place)) == 1), None)
        if host:
            host += place
            others.remove(place)
    return [_describe(place) for place in cracks + others]


# ---------------------------------------------------------------- all frames
def may_be_same(a, b):
    """A crack is only joined with cracks, or with damage that has no name."""
    return a == b or "crack" not in (a, b) or bool({a, b} & NOT_NAMED)


class Finding:
    """One damaged place and all the times it was seen."""

    def __init__(self):
        self.votes = defaultdict(float)
        self.top = {}  # best score of each type
        self.times = []
        self.now = None  # where it is in the current frame; None = not known
        self.missed = 0  # frames since it was last seen
        self.pics = {}  # the best picture for each type

    def add(self, t, place, img, view, detail):
        """It was seen again, at time t."""
        total = sum(place["votes"].values())
        for g, v in place["votes"].items():
            self.votes[g] += v / total  # every frame counts the same, however much it shows
            self.top[g] = max(self.top.get(g, 0), place["top"][g])
        self.times.append(t)
        self.now, self.missed = place["box"], 0
        W, H = img.size
        x0, y0, x1, y1 = place["box"]
        cut_off = (x0 <= 2) + (y0 <= 2) + (x1 >= W - 2) + (y1 >= H - 2)  # prefer frames that show all of it
        g = place["group"]
        rank = (g not in NOT_NAMED, round(place["score"], 1), -cut_off, detail)
        if g not in self.pics or rank > self.pics[g]["rank"]:
            jpg = io.BytesIO()
            img.save(jpg, "JPEG", quality=92)
            self.pics[g] = {"rank": rank, "t": t, "jpg": jpg.getvalue(), "view": view, **place}

    def absorb(self, other):
        """`other` turned out to be the same place."""
        for g, v in other.votes.items():
            self.votes[g] += v
            self.top[g] = max(self.top.get(g, 0), other.top[g])
        self.times = sorted(self.times + other.times)
        for g, p in other.pics.items():
            if g not in self.pics or p["rank"] > self.pics[g]["rank"]:
                self.pics[g] = p

    @property
    def group(self):
        """The defect type with the most votes."""
        return max(self.votes, key=self.votes.get)

    @property
    def best(self):
        """The best picture of it."""
        return self.pics.get(self.group) or max(self.pics.values(), key=lambda p: p["rank"])

    def visits(self, gap=6):
        """[(from, to)]: filmed again after more than `gap` seconds counts as another visit."""
        out = [[self.times[0], self.times[0]]]
        for t in self.times[1:]:
            if t - out[-1][1] > gap:
                out.append([t, t])
            out[-1][1] = t
        return out


class Tracker:
    """Joins the sightings of the same defect in different frames."""

    def __init__(self, keep=4):
        self.keep = keep  # frames a defect may be out of sight before it is closed
        self.live, self.done, self.last = [], [], None

    def __len__(self):
        return len(self.live) + len(self.done)

    @staticmethod
    def _match(finding, place):
        """How well a place in this frame fits a finding; 0 = not the same."""
        same = finding.group == place["group"]
        if not may_be_same(finding.group, place["group"]):
            return 0.0
        if finding.now is None:  # movement unknown: only the frame just before counts
            return 0.31 if finding.missed == 1 and same else 0.0
        shared = overlap(finding.now, place["box"])
        return shared + 0.2 * same if shared >= 0.3 else 0.0

    def step(self, t, img, places, detail):
        """Take in the next frame."""
        view = View(img)
        M = movement(self.last, view) if self.last is not None else None
        for f in self.live:
            f.now = move_box(M, f.now) if M is not None and f.now is not None else None
            f.missed += 1
        free = list(self.live)
        for place in sorted(places, key=lambda p: -p["score"]):
            fits = [(self._match(f, place), f) for f in free]
            score, f = max(fits, key=lambda x: x[0], default=(0, None))
            if score > 0:
                free.remove(f)
            else:
                f = Finding()
                self.live.append(f)
            f.add(t, place, img, view, detail)
        self.done += [f for f in self.live if f.missed > self.keep]
        self.live = [f for f in self.live if f.missed <= self.keep]
        self.last = view

    @staticmethod
    def _filmed_again(earlier, later):
        """Do both findings show the same place?"""
        if later.times[0] <= earlier.times[-1] or not may_be_same(earlier.group, later.group):
            return False
        M = movement(earlier.best["view"], later.best["view"], strict=True)
        return M is not None and overlap(move_box(M, earlier.best["box"]), later.best["box"]) >= 0.3

    def finish(self):
        """All findings. One that was filmed again later is joined to the first."""
        out = []
        for f in sorted(self.done + self.live, key=lambda f: f.times[0]):
            first = next((g for g in out if self._filmed_again(g, f)), None)
            if first:
                first.absorb(f)
            else:
                out.append(f)
        return out
