"""The report of a walkthrough video: findings with time, room and picture, and what could not be checked."""

import io
import json
from collections import Counter

from PIL import Image

from common import DISCLAIMER, LABELS, LOW_PRIORITY, NOT_NAMED, relative
from predictor import annotate
from report import now, render, write_csv

COVERAGE = {
    "clear": "Checked, nothing marked",
    "marked": "Checked, something marked",
    "too_fast": "Not confirmed: the camera moved too fast",
    "low_detail": "Not confirmed: very little detail (blurry, too dark or a very smooth wall)",
    "unsure": "Not confirmed: the model was not sure",
    "not_wall": "Not checked: not a wall (door, furniture, window ...)",
}


# ---------------------------------------------------------------- times
def clock(t):
    """Seconds as 1:05 or 1:02:05."""
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def span(start, end):
    """'0:04 to 0:09', or one time when both are the same."""
    return clock(start) if clock(start) == clock(end) else f"{clock(start)} to {clock(end)}"


def room_at(rooms, t):
    """The room that was being filmed at time t."""
    return next((name for start, name in reversed(rooms) if start <= t), "")


def times_of(timeline, state, step, most=12):
    """When the frames were in this state, as text."""
    out = []
    for t, s in timeline:
        if s != state:
            continue
        if out and t - out[-1][1] <= 1.7 * step:
            out[-1][1] = t
        else:
            out.append([t, t])
    return ", ".join(span(a, b + step) for a, b in out[:most]) + (" ..." if len(out) > most else "")


# ---------------------------------------------------------------- findings
def _save_marked(folder, number, group, pic):
    """Save the whole frame with the damage marked. Returns the file name without its ending."""
    name = f"images/{number:03d}_{group}_{clock(pic['t']).replace(':', '-')}"
    frame = Image.open(io.BytesIO(pic["jpg"])).convert("RGB")
    annotate(frame, {"boxes": pic["areas"], "defects": []}).save(folder / f"{name}_marked.jpg", quality=88)
    return name


def _save_close_up(folder, name, pic):
    """Save the damaged place without marks. "Is this right?" uses this picture for training."""
    frame = Image.open(io.BytesIO(pic["jpg"])).convert("RGB")
    x0, y0, x1, y1 = pic["box"]
    m = 0.06 * max(x1 - x0, y1 - y0)
    crop = (
        max(0, round(x0 - m)),
        max(0, round(y0 - m)),
        min(frame.width, round(x1 + m)),
        min(frame.height, round(y1 + m)),
    )
    frame.crop(crop).save(folder / f"{name}.jpg", quality=92)
    return frame.size


def _also_seen(folder, number, finding):
    """Other defect types seen in the same place, with their own picture if there is one."""
    out = []
    for g in sorted(finding.votes, key=finding.votes.get, reverse=True):
        if g == finding.group or g in NOT_NAMED:
            continue
        pic = finding.pics.get(g)
        entry = {"label": LABELS[g], "score": round(finding.top[g], 3), "t": None, "marked": None}
        if pic and pic is not finding.best:
            entry |= {"t": round(pic["t"], 2), "marked": _save_marked(folder, number, g, pic) + "_marked.jpg"}
        out.append(entry)
    return out


def save_finding(folder, number, finding, sure, rooms):
    """Save the pictures of one finding. Returns its row for results.json."""
    best, group = finding.best, finding.group
    name = _save_marked(folder, number, group, best)
    width, height = _save_close_up(folder, name, best)
    return {
        "no": number,
        "file": f"{LABELS[group]} at {clock(best['t'])}",
        "image": f"{name}.jpg",
        "marked": f"{name}_marked.jpg",
        "status": "defect" if sure else "unsure",
        "sure": sure,
        "primary": group,
        "primary_label": LABELS[group],
        "confidence": round(finding.top[group], 3),
        "low_priority": group in LOW_PRIORITY,
        "also": _also_seen(folder, number, finding),
        "room": room_at(rooms, finding.times[0]),
        "t_start": round(finding.times[0], 2),
        "t_end": round(finding.times[-1], 2),
        "t_best": round(best["t"], 2),
        "frames": len(finding.times),
        "visits": [[round(a, 2), round(b, 2)] for a, b in finding.visits()],
        "width": width,
        "height": height,
        "box": [round(v) for v in best["box"]],
    }


# ---------------------------------------------------------------- tables
def room_table(rooms, timeline, items, length):
    """One row per room: how much was checked and what was found."""
    if not rooms:
        return []
    table = []
    ends = [start for start, _ in rooms[1:]] + [max(length, timeline[-1][0]) + 1]
    for (start, name), end in zip(rooms, ends, strict=True):
        states = Counter(s for t, s in timeline if start <= t < end)
        here = [x for x in items if any(a < end and b >= start for a, b in x["visits"])]
        table.append(
            {
                "room": name,
                "start": start,
                "end": max(start, min(end, length)),
                "frames": states.total(),
                "states": dict(states),
                "findings": sum(x["sure"] for x in here),
                "check": sum(not x["sure"] for x in here),
            }
        )
    return table


def damaged_file_warning(read_to, length):
    """A warning when a good part of the video could not be read."""
    if length - read_to <= max(3, 0.05 * length):
        return ""
    return (
        f"Only the first {clock(read_to + 1)} of {clock(length)} could be read. The rest was NOT checked. "
        "The file may be damaged: copy it again."
    )


# ---------------------------------------------------------------- writing the report
def write(folder, findings, timeline, length, rooms, predictor, details, min_frames):
    """Save pictures, results.json, results.csv and report.html. Returns (meta, items)."""
    (folder / "images").mkdir(parents=True, exist_ok=True)
    judged = [(len(f.times) >= min_frames and f.group not in NOT_NAMED, f) for f in findings]
    judged.sort(key=lambda x: (not x[0], x[1].times[0]))
    items = [save_finding(folder, i, f, sure, rooms) for i, (sure, f) in enumerate(judged, 1)]
    read_to = timeline[-1][0]
    meta = {
        "kind": "video",
        **details,
        "length": round(max(length, read_to), 1),
        "created": now(),
        "model": relative(predictor.model_path),
        "helper": predictor.helper.model_path.parent.name if predictor.helper else None,
        "threshold": predictor.threshold,
        "device": str(predictor.device),
        "images": len(timeline),
        "frames": dict(Counter(s for _, s in timeline)),
        "timeline": [[round(t, 2), s] for t, s in timeline],
        "rooms": room_table(rooms, timeline, items, max(length, read_to)),
        "warning": damaged_file_warning(read_to, length),
        "disclaimer": DISCLAIMER.replace("supplied images", "supplied video").replace("in the image", "in the frames"),
        "counts": {"defect": sum(x["sure"] for x in items), "unsure": sum(not x["sure"] for x in items)},
    }
    (folder / "results.json").write_text(json.dumps({"meta": meta, "items": items}, indent=2), encoding="utf-8")
    _write_csv(folder / "results.csv", items)
    (folder / "report.html").write_text(_page(meta, items), encoding="utf-8")
    return meta, items


def _write_csv(path, items):
    header = "no result defect confidence room from to best_frame_at frames_seen also_looks_like review_status".split()
    rows = [
        [
            x["no"],
            "finding" if x["sure"] else "please check",
            x["primary_label"],
            x["confidence"],
            x["room"],
            clock(x["t_start"]),
            clock(x["t_end"]),
            clock(x["t_best"]),
            x["frames"],
            "; ".join(k["label"] for k in x["also"]),
            "pending review",
        ]
        for x in items
    ]
    write_csv(path, header, rows)


def _page(meta, items):
    """The report as a web page. The timeline is drawn 1000 units wide."""
    step, scale = 1 / meta["frames_per_second"], 1000 / max(meta["length"], 0.1)
    for x in items:
        x["when"] = " and again ".join(span(a, b) for a, b in x["visits"])
    page = render(
        "video.html",
        meta=meta,
        sure=[x for x in items if x["sure"]],
        check=[x for x in items if not x["sure"]],
        clock=clock,
        bars=[(int(t / step) * step * scale, max(2, step * scale + 0.6), s) for t, s in meta["timeline"]],
        pins=[(x, a * scale, max(6, (b - a) * scale)) for x in items for a, b in x["visits"]],
        room_marks=[(r["room"], r["start"] * scale) for r in meta["rooms"] if r["start"] < meta["length"]],
        coverage=[
            (text, n, n / meta["images"], "" if s in ("clear", "marked") else times_of(meta["timeline"], s, step))
            for s, text in COVERAGE.items()
            if (n := meta["frames"].get(s, 0))
        ],
    )
    for x in items:
        del x["when"]
    return page


def print_summary(meta, items):
    """The findings as text, for the command line."""
    counts = meta["counts"]
    print(f"\n\n{counts['defect']} possible defects, {counts['unsure']} to check, in {meta['took_seconds']:.0f} s")
    for x in items:
        kind = "finding     " if x["sure"] else "please check"
        when = " and ".join(span(a, b) for a, b in x["visits"])
        print(f"  {x['no']:2d}. {kind}  {x['primary_label']:20s} {x['confidence']:.2f}  {when}  {x['room']}")
    if meta["warning"]:
        print("WARNING:", meta["warning"])
    print("Frames:", meta["frames"])
