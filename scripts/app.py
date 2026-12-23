"""Local upload page for the wall-defect model: photos (stage 1) and walkthrough videos (stage 2).

Start it (from the site-video-analysis folder, with venv315 active):
    python scripts/app.py
then open http://127.0.0.1:8000 in a browser.

Everything runs on this computer. Uploaded photos go only to reports/<date-time>_<title>/. An uploaded video is deleted
after the check; only pictures of the findings are kept. Answers to "Is this right?" are kept in data/corrections/:
corrections.json lists them all, and each corrected photo is copied to data/corrections/<right answer>/ for the next
training. The server listens on 127.0.0.1, so other machines cannot reach it.
"""

import argparse
import json
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, current_app, jsonify, request, send_file, send_from_directory

import report
import video
from common import IMAGE_EXT, ROOT, VIDEO_EXT, VideoError, relative
from predictor import Predictor

WEB = Path(__file__).resolve().parent / "web"
CORRECTIONS = ROOT / "data" / "corrections"
ANSWERS = {"plain", "crack", "peeling", "stain", "spalling", "algae", "not_a_wall"}  # corrected photos to train on
MAX_FILES = 50
MAX_PHOTOS = 300 * 1024**2  # 300 MB per batch
MAX_VIDEO = 4 * 1024**3  # 4 GB
WRONG_TYPE = "Unsupported file type. Use JPG, PNG, WEBP, BMP or TIFF (iPhone HEIC photos: export as JPG first)."


class Stopped(Exception):
    """The user pressed Stop."""


class Photo:
    """An uploaded photo. Its type is checked when it is opened, so a wrong file becomes one row in the report."""

    def __init__(self, upload):
        self.name, self.stream = Path(upload.filename).name, upload.stream

    def open(self):
        """The file, if its type can be read."""
        if Path(self.name).suffix.lower() not in IMAGE_EXT:
            raise ValueError(WRONG_TYPE)
        return self.stream


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_PHOTOS
gpu_lock = threading.Lock()  # one picture at a time on the GPU
feedback_lock = threading.Lock()
jobs = {}  # video checks since the app was started


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    """The upload page."""
    return send_file(WEB / "index.html")


@app.get("/<name>.js")
def script(name):
    """The two scripts of the upload page. Reports use feedback.js too."""
    if name not in ("feedback", "video"):
        abort(404)
    return send_file(WEB / f"{name}.js", mimetype="text/javascript", max_age=0)


@app.get("/reports/<rid>/<path:name>")
def report_file(rid, name):
    """A file of one report. report.html also gets the "Is this right?" buttons."""
    folder = report_folder(rid)
    if name == "report.html" and (folder / name).is_file():
        page = (folder / name).read_text(encoding="utf-8")
        return page.replace("</body>", '<script src="/feedback.js"></script></body>')
    return send_from_directory(folder, name)


# ---------------------------------------------------------------- helpers
def predictor():
    """The models, loaded once when the app starts."""
    return current_app.config["PREDICTOR"]


def report_folder(rid):
    """The folder of a report. 404 for anything outside the reports folder."""
    folder = (report.REPORTS / rid).resolve()
    if folder.parent != report.REPORTS.resolve() or not folder.is_dir():
        abort(404)
    return folder


def asked_threshold():
    """The threshold set on the page, kept between 0.3 and 0.99."""
    default = predictor().threshold
    value = request.form.get("threshold", type=float)
    return min(max(value or default, 0.3), 0.99)


def asked_title():
    """The report title typed on the page."""
    return (request.form.get("title") or "").strip()[:80]


def answer_for(folder, meta, items):
    """What the page needs to show a finished report."""
    base = f"/reports/{folder.name}"
    for it in items:
        it |= {f"{k}_url": f"{base}/{it[k]}" for k in ("image", "marked") if it.get(k)}
    links = {"report_url": f"{base}/report.html", "csv_url": f"{base}/results.csv", "folder": str(folder)}
    return {"id": folder.name, "meta": meta, "items": items, **links}


# ---------------------------------------------------------------- photos
@app.get("/api/status")
def status():
    """Which model is loaded."""
    p = predictor()
    model = relative(p.model_path)
    return jsonify(device=str(p.device), model=model, classes=p.classes, threshold=p.threshold)


@app.post("/api/analyse")
def analyse():
    """Judge the uploaded photos and write a report."""
    files = [f for f in request.files.getlist("images") if f and f.filename]
    if not files:
        return jsonify(error="No images were uploaded."), 400
    if len(files) > MAX_FILES:
        return jsonify(error=f"Please upload at most {MAX_FILES} images at a time."), 400
    folder = report.new_report_dir(asked_title())
    photos = [(p.name, p.open) for p in map(Photo, files)]
    with gpu_lock:
        meta, items = report.photo_report(photos, predictor().with_threshold(asked_threshold()), folder, asked_title())
    return jsonify(answer_for(folder, meta, items))


@app.get("/api/reports")
def list_reports():
    """The 30 newest reports."""
    rows = []
    for file in sorted(report.REPORTS.glob("*/results.json"), reverse=True)[:30]:
        try:
            meta = json.loads(file.read_text(encoding="utf-8"))["meta"]
        except (OSError, ValueError, KeyError):
            app.logger.warning("Skipped a report that cannot be read: %s", file)
            continue
        row = {k: meta.get(k) for k in ("title", "created", "images", "length", "counts")}
        rid = file.parent.name
        rows.append({"id": rid, "kind": meta.get("kind", "photos"), "report_url": f"/reports/{rid}/report.html", **row})
    return jsonify(rows)


# ---------------------------------------------------------------- videos
def run_video(job, path, name, title, rooms, model):
    """Check one uploaded video in the background. The page asks for the progress."""

    def progress(t, length, frames, found):
        job.update(t=t, length=length, frames=frames, found=found)
        if job["stop"]:
            raise Stopped

    title = title or Path(name).stem
    folder = report.new_report_dir(title)
    try:
        meta, items = video.analyse_video(path, model, folder, title, rooms, name, lock=gpu_lock, progress=progress)
        job.update(result=answer_for(folder, meta, items), state="done")
    except Stopped:
        job["state"] = "cancelled"
    except VideoError as ex:
        job.update(state="error", error=str(ex))
    except Exception as ex:  # this runs outside the request, so the page must be told whatever went wrong
        app.logger.exception("Video check failed")
        job.update(state="error", error=f"{type(ex).__name__}: {ex}")
    finally:
        os.unlink(path)  # the uploaded copy; the original stays where it was
        if job["state"] != "done":
            shutil.rmtree(folder, ignore_errors=True)  # nothing was finished, so leave no empty report


@app.post("/api/video")
def start_video():
    """Take in a video and start checking it."""
    request.max_content_length = MAX_VIDEO
    upload = request.files.get("video")
    if not upload or not upload.filename:
        return jsonify(error="No video was uploaded."), 400
    name = Path(upload.filename).name
    ending = Path(name).suffix.lower()
    if ending not in VIDEO_EXT:
        return jsonify(error="Unsupported file type. Use MP4 or MOV."), 400
    if any(j["state"] == "running" for j in jobs.values()):
        return jsonify(error="Another video is being checked. Wait for it to finish, or stop it."), 409
    try:
        rooms = video.parse_rooms(request.form.get("rooms", ""))
    except VideoError as ex:
        return jsonify(error=str(ex)), 400
    handle, path = tempfile.mkstemp(suffix=ending, prefix="walkthrough_")
    os.close(handle)
    upload.save(path)
    jid = uuid.uuid4().hex[:12]
    job = jobs[jid] = {"state": "running", "stop": False, "t": 0, "length": 0, "frames": 0, "found": 0}
    model = predictor().with_threshold(asked_threshold())
    threading.Thread(target=run_video, args=(job, path, name, asked_title(), rooms, model), daemon=True).start()
    return jsonify(job=jid)


@app.get("/api/video/<jid>")
def video_state(jid):
    """How far a video check is. When it is done, this holds the result."""
    if jid not in jobs:
        return jsonify(error="This check is not known. Was the app restarted?"), 404
    return jsonify({k: v for k, v in jobs[jid].items() if k != "stop"})


@app.post("/api/video/<jid>/stop")
def stop_video(jid):
    """Stop a video check after the current frame."""
    if jid in jobs:
        jobs[jid]["stop"] = True
    return jsonify(ok=True)


# ---------------------------------------------------------------- "Is this right?"
def load_corrections():
    """All answers so far, by picture name."""
    file = CORRECTIONS / "corrections.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}


def save_corrections(log):
    """Write to a new file first, so a crash cannot leave a half-written list."""
    CORRECTIONS.mkdir(parents=True, exist_ok=True)
    new = CORRECTIONS / "corrections.json.tmp"
    new.write_text(json.dumps(log, indent=2), encoding="utf-8")
    new.replace(CORRECTIONS / "corrections.json")


@app.get("/api/feedback")
def get_feedback():
    """The answers given for one report."""
    rid = request.args.get("report", "")
    return jsonify({v["image"]: {"answer": v["answer"]} for v in load_corrections().values() if v["report"] == rid})


@app.post("/api/feedback")
def save_feedback():
    """Keep an answer to "Is this right?". A changed answer replaces the earlier one."""
    sent = request.get_json(silent=True) or {}
    rid, image, answer = (str(sent.get(k, "")) for k in ("report", "image", "answer"))
    if answer not in ANSWERS | {"right", "skip"}:
        return jsonify(error="Unknown answer."), 400
    rid = Path(rid).name
    try:
        items = json.loads((report.REPORTS / rid / "results.json").read_text(encoding="utf-8"))["items"]
        item = next(i for i in items if i.get("image") == image)
    except (OSError, ValueError, StopIteration):
        return jsonify(error="That photo is not in a saved report."), 404
    name = f"{rid}__{Path(image).name}"
    with feedback_lock:
        log = load_corrections()
        for folder in ANSWERS:
            (CORRECTIONS / folder / name).unlink(missing_ok=True)
        if answer in ANSWERS:
            (CORRECTIONS / answer).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(report.REPORTS / rid / image, CORRECTIONS / answer / name)
        log[name] = {
            "report": rid,
            "image": image,
            "file": item.get("file"),
            "answer": answer,
            "app_said": item.get("status"),
            "app_type": item.get("primary"),
            "model": predictor().model_path.parent.name,
            "when": report.now(),
        }
        save_corrections(log)
    return jsonify(ok=True, total=len(log))


def main():
    """Load the models and start the page."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", help="default: the model in config.json")
    a = ap.parse_args()
    report.REPORTS.mkdir(exist_ok=True)
    model = app.config["PREDICTOR"] = Predictor(model_path=a.model, helper=True)
    print(f"Model loaded on {model.device}: {model.model_path}")
    print(f"Open http://127.0.0.1:{a.port} in your browser. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
