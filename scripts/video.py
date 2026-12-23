"""Stage 2: check a walkthrough video and write a report of possible defects.

    python scripts/video.py path/to/walkthrough.mp4
    python scripts/video.py walkthrough.mp4 --rooms "0:00 Living room; 1:20 Kitchen" --title "Flat 302"

How a video is processed
  1. The video is cut into short steps (config: video_stage.frames_per_second). From each step the sharpest frame is used.
  2. Each frame is checked exactly like a photo (predictor.py: DINOv2, with v5 as the second opinion).
  3. The camera movement between frames is measured, so one defect seen in many frames becomes ONE finding.
     A defect that is filmed again later is matched to the earlier finding by its picture.
  4. Seen in 2 or more frames = a finding. Seen in one frame only, or only by the second model = "please check".
  5. The report lists each finding with time, room, marked frame and close-up, and says what could not be checked.

The model runs on the GPU only. The video stays on this computer.
"""
import argparse
import csv
import datetime as dt
import html
import io
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from predictor import COLOURS, DISCLAIMER, LABELS, LOW_PRIORITY, ROOT, Predictor, new_report_dir

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}
SMALL = 960                     # camera movement is measured on frames of this size
NOT_NAMED = {"unclear", "check"}


class VideoError(Exception):
    """A problem to show to the user as it is."""


class Cancelled(Exception):
    pass


def settings():
    try:
        cfg = json.loads((ROOT / "config.json").read_text()).get("video_stage", {})
    except (OSError, ValueError):
        cfg = {}
    return {"fps": float(cfg.get("frames_per_second", 1)), "max_minutes": float(cfg.get("max_minutes", 20)),
            "min_frames": int(cfg.get("min_frames", 2)), "max_speed": float(cfg.get("max_speed", 0.5))}


def clock(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def parse_rooms(text):
    """'0:00 Living room' per line (or separated by ;) -> [(0.0, 'Living room'), ...] in time order."""
    rooms = []
    for line in re.split(r"[\n;]+", text or ""):
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)\s*[-–:,]?\s*(\S.*)$", line)
        if not m:
            raise VideoError(f'Could not read the room line "{line}". Write the start time, then the room: 1:20 Kitchen')
        h, mi, s, name = m.groups()
        rooms.append((int(h or 0) * 3600 + int(mi) * 60 + int(s), name.strip()[:60]))
    return sorted(rooms)


def room_at(rooms, t):
    name = ""
    for start, r in rooms:
        if start <= t:
            name = r
    return name


# ---------------------------------------------------------------- reading the video
def _cv2():
    try:
        import cv2
    except ImportError:
        raise VideoError("Video needs OpenCV. In Terminal run:  venv/bin/uv pip install -p venv315 -r requirements.txt")
    return cv2


def probe(path):
    """-> (frames per second, length in seconds)"""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not cap.grab():
            raise VideoError("This video could not be opened. Use an MP4 or MOV file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 30.0
        return fps, max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 1) / fps
    finally:
        cap.release()


def sharp_frames(path, per_second):
    """Yields (time, frame, speed) with the sharpest of about 6 frames from every step of 1/per_second seconds.
    speed: how fast the picture moves, in frame widths per second."""
    cv2 = _cv2()
    src_fps, _ = probe(path)
    cap = cv2.VideoCapture(str(path))
    every, i, last_t, step, best = max(1, int(src_fps / (per_second * 6))), -1, 0.0, 0, None
    old, window, speed = None, None, 0.0
    try:
        while cap.grab():
            i += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000          # real time: phones do not record at a constant speed
            t = t if t > last_t else (i / src_fps if i and t <= 0 else last_t)
            last_t = t
            if best and int(t * per_second) != step:
                yield best[1:]
                best = None
            step = int(t * per_second)
            if i % every:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            k = 640 / max(frame.shape[:2])
            g = cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame,
                             cv2.COLOR_BGR2GRAY)
            s = cv2.Laplacian(g, cv2.CV_64F).var()
            tiny = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
            if old is not None and old[1].shape == tiny.shape and t > old[0]:
                window = cv2.createHanningWindow(tiny.shape[::-1], cv2.CV_32F) if window is None else window
                (dx, dy), sure = cv2.phaseCorrelate(old[1], tiny, window)
                speed = float(np.hypot(dx, dy)) / max(tiny.shape) / (t - old[0]) if sure > 0.08 else speed
            old = (t, tiny)
            if best is None or s > best[0]:
                best = (s, t, frame, speed)
        if best:
            yield best[1:]
    finally:
        cap.release()


# ---------------------------------------------------------------- camera movement
class View:
    """A small grey copy of a frame with its recognisable points."""

    def __init__(self, img):
        cv2 = _cv2()
        self.k = min(1.0, SMALL / max(img.size))
        g = np.asarray(img.convert("L").resize((round(img.width * self.k), round(img.height * self.k)), Image.BILINEAR))
        self.grey = g
        g = cv2.createCLAHE(3.0, (8, 8)).apply(g)               # brings out the faint texture of painted walls
        self.pts, self.des = cv2.ORB_create(nfeatures=1500, fastThreshold=7).detectAndCompute(g, None)


def movement(a, b, strict=False):
    """2x3 matrix taking points of view a to view b (full-size pixels), or None when they cannot be matched.
    strict: for scenes filmed at different times, where a wrong match would hide a second defect."""
    cv2 = _cv2()
    need = 40 if strict else 14
    if a.des is not None and b.des is not None and len(a.pts) >= need and len(b.pts) >= need:
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a.des, b.des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.78 * p[1].distance]
        if len(good) >= need:
            src = np.float32([a.pts[m.queryIdx].pt for m in good])
            dst = np.float32([b.pts[m.trainIdx].pt for m in good])
            M, inside = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5)
            if M is not None and int(inside.sum()) >= max(need, 0.25 * len(good)):
                scale = float(np.hypot(M[0, 0], M[1, 0]))
                if 0.4 < scale < 2.5:
                    M = M.astype(float)
                    M[:, :2] *= a.k / b.k
                    M[:, 2] /= b.k
                    return M
    if strict or a.grey.shape != b.grey.shape:
        return None
    fa, fb = (cv2.GaussianBlur(v.grey, (0, 0), 1.5).astype(np.float32) for v in (a, b))    # smooth wall: compare whole frames
    (dx, dy), sure = cv2.phaseCorrelate(fa, fb, cv2.createHanningWindow(fa.shape[::-1], cv2.CV_32F))
    if sure < 0.12:
        return None
    return np.array([[1, 0, dx / b.k], [0, 1, dy / b.k]], float)


def move_box(M, box):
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
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


# ---------------------------------------------------------------- findings
def sightings(result):
    """The marked areas of one frame, joined into damaged places: [{group, score, box, areas, votes, top}]."""
    areas = [dict(b) for b in result["boxes"]]
    for g, cells in result.get("heat", {}).items():             # seen on the whole frame but in no single area
        if cells:
            areas.append({"group": g, "box": around(cells), "score": next(d["score"] for d in result["defects"] if d["group"] == g)})
    out = []
    while areas:                                                # areas that touch are one damaged place, whatever the types
        part, grown = [areas.pop()], True
        while grown:
            near = [b for b in areas if any(overlap(b["box"], c["box"]) > 0 for c in part)]
            grown = bool(near)
            part += near
            areas = [b for b in areas if b not in near]
        out.append({"areas": part, "box": around([b["box"] for b in part])})
    for r in out:
        votes = Counter()
        for a in r["areas"]:
            votes[a["group"]] += a["score"] * (0.3 if a["group"] in NOT_NAMED else 1.0)
        r["votes"], r["group"] = dict(votes), votes.most_common(1)[0][0]
        r["top"] = {g: max(a["score"] for a in r["areas"] if a["group"] == g) for g in votes}
        r["score"] = r["top"][r["group"]]
    return out


class Finding:
    def __init__(self):
        self.votes, self.top, self.times = defaultdict(float), {}, []
        self.now, self.pics = None, {}                          # pics: the best picture for each type

    def add(self, t, s, img, view, detail):
        g = s["group"]
        for k, v in s["votes"].items():
            self.votes[k] += v / sum(s["votes"].values())        # every frame counts the same, however much it shows
            self.top[k] = max(self.top.get(k, 0), s["top"][k])
        self.times.append(t)
        self.now = s["box"]
        W, H = img.size
        x0, y0, x1, y1 = s["box"]
        cut_off = (x0 <= 2) + (y0 <= 2) + (x1 >= W - 2) + (y1 >= H - 2)      # prefer frames that show all of it
        rank = (g not in NOT_NAMED, round(s["score"], 1), -cut_off, detail)
        if g not in self.pics or rank > self.pics[g]["rank"]:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=92)
            self.pics[g] = {"rank": rank, "t": t, "jpg": buf.getvalue(), "view": view, **s}

    def absorb(self, other):
        for g, v in other.votes.items():
            self.votes[g] += v
            self.top[g] = max(self.top.get(g, 0), other.top[g])
        self.times = sorted(self.times + other.times)
        for g, p in other.pics.items():
            if g not in self.pics or p["rank"] > self.pics[g]["rank"]:
                self.pics[g] = p

    @property
    def group(self):
        return max(self.votes, key=self.votes.get)

    @property
    def best(self):
        return self.pics.get(self.group) or max(self.pics.values(), key=lambda p: p["rank"])


class Tracker:
    """Joins the sightings of the same defect in different frames."""

    def __init__(self, keep=4):
        self.keep, self.live, self.done, self.last = keep, [], [], None

    def step(self, t, img, regions, detail):
        view = View(img)
        M = movement(self.last, view) if self.last is not None else None
        for f in self.live:
            f.now = move_box(M, f.now) if M is not None and f.now is not None else None
        free = list(self.live)
        for s in sorted(regions, key=lambda r: -r["score"]):
            def match(f):
                if f.now is None:                               # movement unknown: only the frame just before counts
                    return 0.31 if f.missed == 0 and f.group == s["group"] else 0.0
                o = overlap(f.now, s["box"])
                return o + 0.2 * (f.group == s["group"]) if o >= 0.3 else 0.0
            f = max(free, key=match, default=None)
            if f is None or match(f) <= 0:
                f = Finding()
                self.live.append(f)
            else:
                free.remove(f)
            f.add(t, s, img, view, detail)
            f.missed = -1
        for f in self.live:
            f.missed += 1
        self.done += [f for f in self.live if f.missed > self.keep]
        self.live = [f for f in self.live if f.missed <= self.keep]
        self.last = view

    def finish(self):
        """All findings; a defect that was filmed again later is joined to the first one."""
        found = sorted(self.done + self.live, key=lambda f: f.times[0])
        out = []
        for f in found:
            for g in out:
                if f.times[0] <= g.times[-1]:
                    continue
                M = movement(g.best["view"], f.best["view"], strict=True)
                if M is not None and overlap(move_box(M, g.best["box"]), f.best["box"]) >= 0.3:
                    g.absorb(f)
                    break
            else:
                out.append(f)
        return out


# ---------------------------------------------------------------- the whole job
def analyse_video(path, predictor, out, title="", rooms=(), name="", frame_lock=None, progress=None, threshold=None):
    """Checks the video, writes the report into folder `out`, and returns (meta, items)."""
    cfg, t0 = settings(), time.time()
    _, length = probe(path)
    if length > cfg["max_minutes"] * 60:
        raise VideoError(f"This video is {clock(length)} long. The limit is {cfg['max_minutes']:g} minutes: please split it.")
    tracker, frames = Tracker(), []
    for t, bgr, speed in sharp_frames(path, cfg["fps"]):
        img = predictor.prepare(Image.fromarray(bgr[:, :, ::-1]))
        if frame_lock:
            frame_lock.acquire()
        try:
            before = predictor.threshold
            predictor.threshold = threshold or before
            r = predictor.analyse(img)
        finally:
            predictor.threshold = before
            if frame_lock:
                frame_lock.release()
        tracker.step(t, img, sightings(r), predictor.detail(img))
        state = ("marked" if r["boxes"] or r["defects"] else "not_wall" if r["status"] == "not_wall" else
                 "too_fast" if speed > cfg["max_speed"] else "low_detail" if r["low_detail"] else "clear" if r["status"] == "no_defect" else "unsure")
        frames.append((t, state))
        if progress:
            progress(t, length, len(frames), len(tracker.done) + len(tracker.live))     # may raise Cancelled
    if not frames:
        raise VideoError("No frames could be read from this video.")
    read_to, warning = frames[-1][0], ""
    if length - read_to > max(3, 0.05 * length):                # damaged or half-copied file
        warning = f"Only the first {clock(read_to + 1)} of {clock(length)} could be read. The rest was NOT checked. The file may be damaged: copy it again."
    length = max(length, read_to)

    found = tracker.finish()
    for f in found:
        f.sure = len(f.times) >= cfg["min_frames"] and f.group not in NOT_NAMED
    items = []
    (out / "images").mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(sorted(found, key=lambda f: (not f.sure, f.times[0])), 1):
        items.append(save_finding(out, i, f, predictor, rooms))
    per_room, seen = [], lambda x, start, end: any(a < end and b >= start for a, b in x["visits"])
    for i, (start, room) in enumerate(rooms):
        end = rooms[i + 1][0] if i + 1 < len(rooms) else length
        states = Counter(s for t, s in frames if start <= t < end or (i + 1 == len(rooms) and t >= start))
        per_room.append({"room": room, "start": start, "end": max(start, end), "frames": sum(states.values()), "states": dict(states),
                         "findings": sum(x["sure"] and seen(x, start, end) for x in items),
                         "check": sum(not x["sure"] and seen(x, start, end) for x in items)})
    model = predictor.model_path
    meta = {"kind": "video", "title": title or out.name, "video": name or Path(path).name, "length": round(length, 1),
            "created": dt.datetime.now().isoformat(timespec="seconds"), "took_seconds": round(time.time() - t0, 1),
            "model": str(model.relative_to(ROOT)) if model.is_relative_to(ROOT) else str(model),
            "helper": predictor.helper.model_path.parent.name if predictor.helper else None,
            "threshold": threshold or predictor.threshold, "device": str(predictor.device), "frames_per_second": cfg["fps"],
            "images": len(frames), "frames": dict(Counter(s for _, s in frames)), "timeline": [[round(t, 2), s] for t, s in frames],
            "rooms": per_room, "warning": warning, "disclaimer": DISCLAIMER,
            "counts": {"defect": sum(x["sure"] for x in items), "unsure": sum(not x["sure"] for x in items),
                       "no_defect": 0, "not_wall": 0, "error": 0}}
    (out / "results.json").write_text(json.dumps({"meta": meta, "items": items}, indent=2))
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["no", "result", "defect", "confidence", "room", "from", "to", "best_frame_at", "frames_seen", "also_looks_like", "review_status"])
        for x in items:
            w.writerow([x["no"], "finding" if x["sure"] else "please check", x["primary_label"], x["confidence"], x["room"], clock(x["t_start"]),
                        clock(x["t_end"]), clock(x["t_best"]), x["frames"], "; ".join(k["label"] for k in x["also"]), "pending review"])
    (out / "report.html").write_text(render(meta, items), encoding="utf-8")
    return meta, items


def save_finding(out, i, f, predictor, rooms):
    b, g = f.best, f.group
    img = Image.open(io.BytesIO(b["jpg"])).convert("RGB")
    W, H = img.size

    def marked(pic, k):
        name = f"images/{i:03d}_{k}_{clock(pic['t']).replace(':', '-')}"
        frame = Image.open(io.BytesIO(pic["jpg"])).convert("RGB")
        predictor.annotate(frame, {"boxes": pic["areas"], "defects": [], "heat": {}}).save(out / f"{name}_marked.jpg", quality=88)
        return name
    base = marked(b, g)
    x0, y0, x1, y1 = b["box"]
    m = 0.06 * max(x1 - x0, y1 - y0)
    crop = [max(0, round(x0 - m)), max(0, round(y0 - m)), min(W, round(x1 + m)), min(H, round(y1 + m))]
    img.crop(crop).save(out / f"{base}.jpg", quality=92)          # clean close-up, also used for corrections
    also = []
    for k in sorted(f.votes, key=f.votes.get, reverse=True):
        if k != g and k not in NOT_NAMED:                       # other types seen here, with their own picture if there is one
            pic = f.pics.get(k) if f.pics.get(k) is not b else None
            also.append({"label": LABELS[k], "score": round(f.top[k], 3), "t": round(pic["t"], 2) if pic else None,
                         "marked": marked(pic, k) + "_marked.jpg" if pic else None})
    visits = [[f.times[0], f.times[0]]]
    for t in f.times[1:]:
        if t - visits[-1][1] > 6:
            visits.append([t, t])
        visits[-1][1] = t
    return {"no": i, "file": f"{LABELS[g]} at {clock(b['t'])}", "image": f"{base}.jpg", "marked": f"{base}_marked.jpg",
            "status": "defect" if f.sure else "unsure", "sure": f.sure, "primary": g, "primary_label": LABELS[g],
            "confidence": round(f.top[g], 3), "low_priority": g in LOW_PRIORITY, "also": also, "room": room_at(rooms, f.times[0]),
            "t_start": round(f.times[0], 2), "t_end": round(f.times[-1], 2), "t_best": round(b["t"], 2), "frames": len(f.times),
            "visits": [[round(a, 2), round(b, 2)] for a, b in visits], "width": W, "height": H, "box": [round(v) for v in b["box"]]}


# ---------------------------------------------------------------- report
def ranges(timeline, states, step):
    """Times when the frames were in one of `states`, joined: [(start, end)]"""
    out = []
    for t, s in timeline:
        if s in states:
            if out and t - out[-1][1] <= 1.7 * step:
                out[-1][1] = t
            else:
                out.append([t, t])
    return [(a, b + step) for a, b in out]


def render(meta, items):
    e, n, F = html.escape, meta["images"], meta["frames"]
    step, length = 1 / meta["frames_per_second"], max(meta["length"], 0.1)
    hexcol = {g: "#%02x%02x%02x" % c for g, c in COLOURS.items()}
    when = lambda x: " and again ".join(clock(a) if clock(a) == clock(b) else f"{clock(a)} to {clock(b)}" for a, b in x["visits"])

    def card(x):
        seen = f'seen in {x["frames"]} frames' if x["frames"] > 1 else "seen in one frame only"
        again = f', filmed {len(x["visits"])} times' if len(x["visits"]) > 1 else ""
        also = ", ".join(f'<a href="{e(k["marked"])}" target="_blank">{e(k["label"])} ({clock(k["t"])})</a>' if k["marked"] else e(k["label"]) for k in x["also"])
        also = f'<p class="small">Also seen here: {also}</p>' if also else ""
        why = ("" if x["sure"] else "<p class='small'>Marked mainly by the second model, so the type is not named.</p>" if x["primary"] == "check"
               else "<p class='small'>Damage was seen, but the type is not clear.</p>" if x["primary"] == "unclear" else "")
        room = f'<b>{e(x["room"])}</b> · ' if x["room"] else ""
        low = '<p class="small">Low priority for new interiors</p>' if x["low_priority"] else ""
        return f'''<article class="card" id="f{x["no"]}">
  <a class="pic" data-orig="{e(x["image"])}" href="{e(x["marked"])}" target="_blank"><img src="{e(x["marked"])}" alt="{e(x["file"])}"></a>
  <div class="body"><p class="badge {x["status"]}"><i style="background:{hexcol[x["primary"]]}"></i>{x["no"]}. {e(x["primary_label"])} · {x["confidence"]:.0%}</p>
  <p class="when">{room}{when(x)}</p><p class="small">{seen}{again} · picture at {clock(x["t_best"])} · <a href="{e(x["image"])}" target="_blank">close-up</a></p>{also}{why}{low}
  <p class="small review">Inspector review: ☐ confirmed ☐ rejected ☐ edited</p></div></article>'''

    sure, check = [x for x in items if x["sure"]], [x for x in items if not x["sure"]]
    bar = "".join(f'<rect x="{int(t / step) * step / length * 1000:.1f}" y="26" width="{max(2, step / length * 1000 + .6):.1f}" height="12" fill="{ {"clear": "#a7d7c5", "marked": "#f3c1c1"}.get(s, "#c9ced6") }"/>'
                  for t, s in meta["timeline"])
    pins = "".join(f'<a href="#f{x["no"]}"><rect x="{a / length * 1000:.1f}" y="6" width="{max(6, (b - a) / length * 1000):.1f}" height="14" rx="3" fill="{hexcol[x["primary"]]}"/>'
                   f'<title>{x["no"]}. {e(x["primary_label"])} {when(x)}</title></a>' for x in items for a, b in x["visits"])
    marks = "".join(f'<text x="{r["start"] / length * 1000:.1f}" y="54">{e(r["room"])}</text>' for r in meta["rooms"] if r["start"] < length)

    def times(states):
        rs = ranges(meta["timeline"], states, step)
        return ", ".join(f"{clock(a)} to {clock(b)}" if clock(a) != clock(b) else clock(a) for a, b in rs[:12]) + (" ..." if len(rs) > 12 else "")
    cover = [("Checked, nothing marked", F.get("clear", 0), ""), ("Checked, something marked", F.get("marked", 0), ""),
             ("Not confirmed: the camera moved too fast", F.get("too_fast", 0), times({"too_fast"})),
             ("Not confirmed: very little detail (blurry, too dark or a very smooth wall)", F.get("low_detail", 0), times({"low_detail"})),
             ("Not confirmed: the model was not sure", F.get("unsure", 0), times({"unsure"})),
             ("Not checked: not a wall (door, furniture, window ...)", F.get("not_wall", 0), times({"not_wall"}))]
    cover = "".join(f"<tr><td>{e(a)}</td><td>{k}</td><td>{k / n:.0%}</td><td>{e(ts)}</td></tr>" for a, k, ts in cover if k)
    rooms = "".join(f'<tr><td>{e(r["room"])}</td><td>{clock(r["start"])} to {clock(r["end"])}</td><td>{r["frames"]}</td><td>{r["findings"]}</td><td>{r["check"]}</td>'
                    f'<td>{r["frames"] - r["states"].get("clear", 0) - r["states"].get("marked", 0)}</td></tr>' for r in meta["rooms"])
    rooms = (f'<h2>Rooms</h2><table><tr><th>Room</th><th>Time in video</th><th>Frames</th><th>Findings</th><th>Please check</th><th>Frames not confirmed or not checked</th></tr>{rooms}</table>'
             if rooms else "")
    none = '<p class="note">Nothing was marked in this video. This covers only the walls that were filmed clearly: see "What was checked".</p>'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{e(meta["title"])}</title>
<style>
body{{font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1f2933}}
header{{background:#1f2933;color:#fff;padding:24px 32px}}header h1{{margin:0 0 4px;font-size:22px}}header p{{margin:0;opacity:.8}}
main{{padding:24px 32px;max-width:1200px;margin:auto}}h2{{font-size:18px;margin:30px 0 10px}}
.summary{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}}
.summary div,.panel,table{{background:#fff;border-radius:8px;box-shadow:0 1px 2px #0001}}.summary div{{padding:12px 18px}}.summary b{{font-size:22px;display:block}}
.note{{background:#fff8e6;border-left:4px solid #e3a008;padding:10px 14px;border-radius:4px}}.stop{{background:#fde8e8;border-color:#b91c1c}}.panel{{padding:12px 16px}}
.panel svg{{width:100%;height:auto;display:block}}.panel text{{font-size:12px;fill:#52606d}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}}
.card{{background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px #0002;break-inside:avoid;scroll-margin-top:16px}}
.card img{{width:100%;height:220px;object-fit:contain;background:#111;display:block}}.body{{padding:12px 16px}}.body p{{margin:4px 0}}
.badge{{display:inline-block;padding:3px 10px;border-radius:99px;font-weight:600;font-size:13px}}.badge i{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}}
.defect{{background:#fde8e8;color:#9b1c1c}}.unsure{{background:#fdf6b2;color:#723b13}}.small{{font-size:12.5px;color:#52606d}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}td,th{{text-align:left;padding:8px 12px;border-bottom:1px solid #e4e7eb;vertical-align:top}}th{{color:#52606d}}
@media print{{header{{background:none;color:#000;padding:0 0 8px}}main{{padding:0}}.card img{{height:180px}}.grid{{grid-template-columns:1fr 1fr}}}}
</style></head><body>
<header><h1>{e(meta["title"])}</h1><p>Video defect screening · {e(meta["video"])} · {clock(meta["length"])} long · {e(meta["created"].replace("T", " "))}</p></header>
<main>
<div class="summary"><div><b>{len(sure)}</b>possible defects</div><div><b>{len(check)}</b>please check</div><div><b>{n}</b>frames checked</div></div>
{f'<p class="note stop"><b>{e(meta["warning"])}</b></p>' if meta["warning"] else ""}
<p class="note">{e(meta["disclaimer"].replace("supplied images", "supplied video").replace("in the image", "in the frames"))}
Walls and rooms that were not filmed are <b>not covered</b> by this report.</p>
<h2>Timeline</h2><div class="panel"><svg viewBox="0 0 1000 60" role="img" aria-label="Findings along the video">{pins}{bar}{marks}</svg>
<p class="small">Top row: findings (click to open). Bottom row: green = checked, nothing marked; red = something marked; grey = not confirmed or not checked.</p></div>
<h2>Possible defects</h2>{'<div class="grid">' + "".join(map(card, sure)) + "</div>" if sure else none if not check else "<p>No defect was seen in two or more frames.</p>"}
{'<h2>Please check</h2><p class="small">Seen in one frame only, or the type is not clear. More likely to be a false alarm.</p><div class="grid">' + "".join(map(card, check)) + "</div>" if check else ""}
{rooms}
<h2>What was checked</h2><table><tr><th>Frames</th><th>Number</th><th>Share</th><th>Time in video</th></tr>{cover}</table>
<p class="small">Frames checked per second of video: {meta["frames_per_second"]:g}, always the sharpest of about 6. Model: {e(meta["model"])}{f', second opinion: {e(meta["helper"])}' if meta.get("helper") else ""}
 · threshold {meta["threshold"]} · device {e(meta["device"])} · took {meta["took_seconds"]:.0f} s. Crack width is not measured. The room of each finding comes from the times typed in before the check.</p>
</main></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Check a walkthrough video for possible wall defects.")
    ap.add_argument("video")
    ap.add_argument("--rooms", default="", help='start time and name, e.g. "0:00 Living room; 1:20 Kitchen"')
    ap.add_argument("--title", default="")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--out", help="report folder (default: reports/<date-time>_<title>)")
    a = ap.parse_args()
    path = Path(a.video).expanduser()
    if not path.is_file():
        raise SystemExit(f"No such file: {path}")
    try:
        rooms = parse_rooms(a.rooms)
        _, length = probe(path)
        pr = Predictor(helper=True)
        print(f"Device: {pr.device}   model: {pr.model_path.parent.name}   second opinion: {pr.helper.model_path.parent.name if pr.helper else 'none'}")
        print(f"Video: {path.name}, {clock(length)} long")

        def show(t, total, frames, found):
            print(f"\r  {clock(t)} of {clock(total)}   {frames} frames checked", end="", flush=True)
        out = Path(a.out) if a.out else new_report_dir(a.title or path.stem)
        meta, items = analyse_video(path, pr, out, a.title or path.stem, rooms, path.name, progress=show, threshold=a.threshold)
    except VideoError as ex:
        raise SystemExit(f"\nSTOPPED: {ex}")
    print(f"\n\n{meta['counts']['defect']} possible defects, {meta['counts']['unsure']} to check, in {meta['took_seconds']:.0f} s")
    for x in items:
        print(f"  {x['no']:2d}. {'finding     ' if x['sure'] else 'please check'}  {x['primary_label']:20s} {x['confidence']:.2f}  "
              f"{clock(x['t_start'])} to {clock(x['t_end'])}  {x['frames']} frames  {x['room']}")
    if meta["warning"]:
        print("WARNING:", meta["warning"])
    print("Frames:", meta["frames"])
    print(f"\nReport: {out / 'report.html'}")


if __name__ == "__main__":
    main()
