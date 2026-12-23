"""Stage 2: check a walkthrough video and write a report of possible defects.

    python scripts/video.py path/to/walkthrough.mp4
    python scripts/video.py walkthrough.mp4 --rooms "0:00 Living room; 1:20 Kitchen" --title "Flat 302"

How a video is processed
  1. The video is cut into short steps (config: video_stage.frames_per_second). The sharpest frame of each is used.
  2. Each frame is checked exactly like a photo (predictor.py: DINOv2, with v5 as the second opinion).
  3. The camera movement between frames is measured, so one defect seen in many frames becomes ONE finding.
     A defect that is filmed again later is matched to the earlier finding by its picture (tracking.py).
  4. Seen in 2 or more frames = a finding. Seen in one frame only, or only by the second model = "please check".
  5. The report lists each finding with time, room, marked frame and close-up, and says what could not be checked
     (video_report.py).

The model runs on the GPU only. The video stays on this computer.
"""

import argparse
import contextlib
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

import video_report
from common import VideoError, load_cv2, load_settings
from predictor import Predictor
from report import new_report_dir
from tracking import Tracker, sightings
from video_report import clock


@dataclass
class Settings:
    """config.json -> video_stage"""

    frames_per_second: float = 1
    min_frames: int = 2  # seen in fewer frames than this = "please check"
    max_speed: float = 0.5  # frame widths per second; faster pictures are too blurred to call clear
    max_minutes: float = 20


def parse_rooms(text):
    """'0:00 Living room' per line (or separated by ;) -> [(0, 'Living room'), ...] in time order."""
    rooms = []
    for line in filter(None, (part.strip() for part in re.split(r"[\n;]+", text or ""))):
        m = re.match(r"^(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)\s*[-–:,]?\s*(\S.*)$", line)
        if not m:
            raise VideoError(
                f'Could not read the room line "{line}". Write the start time, then the room: 1:20 Kitchen'
            )
        hours, minutes, seconds, name = m.groups()
        rooms.append((int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds), name.strip()[:60]))
    return sorted(rooms)


# ---------------------------------------------------------------- reading the video
def probe(path):
    """-> (frames per second, length in seconds)"""
    cv2 = load_cv2()
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not cap.grab():
            raise VideoError("This video could not be opened. Use an MP4 or MOV file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 30.0
        return fps, max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 1) / fps
    finally:
        cap.release()


class SpeedMeter:
    """How fast the picture moves, in frame widths per second."""

    def __init__(self):
        self.last, self.window, self.speed = None, None, 0.0

    def update(self, t, grey):
        """Take in the next frame (grey, small) and return the speed."""
        cv2 = load_cv2()
        tiny = cv2.resize(grey, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.last and self.last[1].shape == tiny.shape and t > self.last[0]:
            if self.window is None:
                self.window = cv2.createHanningWindow(tiny.shape[::-1], cv2.CV_32F)
            (dx, dy), sure = cv2.phaseCorrelate(self.last[1], tiny, self.window)
            if sure > 0.08:
                self.speed = float(np.hypot(dx, dy)) / max(tiny.shape) / (t - self.last[0])
        self.last = (t, tiny)
        return self.speed


def small_grey(frame, side=640):
    """A grey copy of a video frame, at most `side` pixels long."""
    cv2 = load_cv2()
    k = side / max(frame.shape[:2])
    if k < 1:
        frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def sampled_frames(path, per_second):
    """Yields (time, frame) for about 6 frames from every step of 1/per_second seconds."""
    cv2 = load_cv2()
    fps, _ = probe(path)
    every, number, last = max(1, int(fps / (per_second * 6))), -1, 0.0
    cap = cv2.VideoCapture(str(path))
    try:
        while cap.grab():
            number += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # real time: phones do not record at a constant speed
            if t <= last:
                t = number / fps if number and t <= 0 else last
            last = t
            ok, frame = cap.retrieve() if number % every == 0 else (False, None)
            if ok and frame is not None:
                yield t, frame
    finally:
        cap.release()


def sharp_frames(path, per_second):
    """Yields (time, frame, speed): the sharpest frame of every step of 1/per_second seconds."""
    cv2 = load_cv2()
    meter, step, best = SpeedMeter(), None, None
    for t, frame in sampled_frames(path, per_second):
        if best and int(t * per_second) != step:
            yield best[1:]
            best = None
        step = int(t * per_second)
        grey = small_grey(frame)
        sharpness = cv2.Laplacian(grey, cv2.CV_64F).var()
        speed = meter.update(t, grey)
        if best is None or sharpness > best[0]:
            best = (sharpness, t, frame, speed)
    if best:
        yield best[1:]


# ---------------------------------------------------------------- the whole job
def frame_state(result, speed, max_speed):
    """What a frame counts as in "What was checked"."""
    if result["boxes"] or result["defects"]:
        return "marked"
    if result["status"] == "not_wall":
        return "not_wall"
    if speed > max_speed:
        return "too_fast"
    if result["low_detail"]:
        return "low_detail"
    return "clear" if result["status"] == "no_defect" else "unsure"


def check_frames(path, predictor, cfg, length, lock, progress):
    """Judge the sharpest frames. Returns (findings, [(time, state)])."""
    tracker, timeline = Tracker(), []
    for t, bgr, speed in sharp_frames(path, cfg.frames_per_second):
        img = predictor.prepare(Image.fromarray(bgr[:, :, ::-1]))
        with lock:  # photos and videos take turns on the GPU
            result = predictor.analyse(img)
        tracker.step(t, img, sightings(result), predictor.detail(img))
        timeline.append((t, frame_state(result, speed, cfg.max_speed)))
        if progress:
            progress(t, length, len(timeline), len(tracker))  # may raise, to stop the check
    if not timeline:
        raise VideoError("No frames could be read from this video.")
    return tracker.finish(), timeline


def analyse_video(path, predictor, folder, title="", rooms=(), name="", lock=None, progress=None):
    """Check the video and write the report into `folder`. Returns (meta, items)."""
    cfg, started = Settings(**load_settings("video_stage")), time.time()
    _, length = probe(path)
    if length > cfg.max_minutes * 60:
        limit = f"{cfg.max_minutes:g} minutes"
        raise VideoError(f"This video is {clock(length)} long. The limit is {limit}: please split it.")
    findings, timeline = check_frames(path, predictor, cfg, length, lock or contextlib.nullcontext(), progress)
    details = {
        "title": title or folder.name,
        "video": name or Path(path).name,
        "took_seconds": round(time.time() - started, 1),
        "frames_per_second": cfg.frames_per_second,
    }
    return video_report.write(folder, findings, timeline, length, rooms, predictor, details, cfg.min_frames)


def main():
    """Check one video from the command line."""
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

    def show(t, total, frames, _found):
        print(f"\r  {clock(t)} of {clock(total)}   {frames} frames checked", end="", flush=True)

    try:
        rooms = parse_rooms(a.rooms)
        _, length = probe(path)
        predictor = Predictor(threshold=a.threshold, helper=True)
        helper = predictor.helper.model_path.parent.name if predictor.helper else "none"
        print(f"Device: {predictor.device}   model: {predictor.model_path.parent.name}   second opinion: {helper}")
        print(f"Video: {path.name}, {clock(length)} long")
        folder = Path(a.out) if a.out else new_report_dir(a.title or path.stem)
        meta, items = analyse_video(path, predictor, folder, a.title or path.stem, rooms, path.name, progress=show)
    except VideoError as ex:
        raise SystemExit(f"\nSTOPPED: {ex}") from ex
    video_report.print_summary(meta, items)
    print(f"\nReport: {folder / 'report.html'}")


if __name__ == "__main__":
    main()
