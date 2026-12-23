"""Local upload page for the wall-defect model: photos (stage 1) and walkthrough videos (stage 2).

Start it (from the site-video-analysis folder, with the venv active):
    python scripts/app.py
then open http://127.0.0.1:8000 in a browser.

Everything runs on this computer: uploaded images go only to reports/<date-time>_<title>/ and
are never sent anywhere else. An uploaded video is deleted after the check; only pictures of the findings are kept. Answers to "Is this right?" are kept in data/corrections/: corrections.json lists
them all, and each corrected photo is copied to data/corrections/<right answer>/ for the next training. The server listens on 127.0.0.1, so other machines cannot reach it.
"""
import argparse
import datetime as dt
import io
import json
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from PIL import Image

import video
from predictor import IMAGE_EXT, ROOT, Predictor, new_report_dir, save_item, write_report

WEB = Path(__file__).resolve().parent / "web"
REPORTS = ROOT / "reports"
CORRECTIONS = ROOT / "data" / "corrections"
ANSWERS = {"plain", "crack", "peeling", "stain", "spalling", "algae", "not_a_wall"}     # corrected photos to train on
MAX_FILES = 50
MAX_VIDEO = 4 * 1024 ** 3                                 # 4 GB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024      # 300 MB per upload batch
predictor = None
lock = threading.Lock()                                    # one analysis at a time on the GPU
feedback_lock = threading.Lock()
jobs = {}                                                  # video checks since the app was started


@app.get("/")
def index():
    return send_file(WEB / "index.html")


@app.get("/api/status")
def status():
    return jsonify(device=str(predictor.device), model=str(predictor.model_path.relative_to(ROOT)),
                   classes=predictor.classes, threshold=predictor.threshold)


@app.post("/api/analyse")
def analyse():
    files = [f for f in request.files.getlist("images") if f and f.filename]
    if not files:
        return jsonify(error="No images were uploaded."), 400
    if len(files) > MAX_FILES:
        return jsonify(error=f"Please upload at most {MAX_FILES} images at a time."), 400
    title = (request.form.get("title") or "").strip()[:80]
    try:
        threshold = float(request.form.get("threshold") or predictor.threshold)
    except ValueError:
        threshold = predictor.threshold
    threshold = min(max(threshold, 0.3), 0.99)

    with lock:
        old = predictor.threshold
        predictor.threshold = threshold
        try:
            out = new_report_dir(title)
            items = []
            for i, f in enumerate(files, 1):
                name = Path(f.filename).name
                try:
                    if Path(name).suffix.lower() not in IMAGE_EXT:
                        raise ValueError("Unsupported file type. Use JPG, PNG, WEBP, BMP or TIFF "
                                         "(iPhone HEIC photos: export as JPG first).")
                    img = predictor.prepare(Image.open(io.BytesIO(f.read())))
                    items.append(save_item(out, i, name, img, predictor.analyse(img), predictor))
                except Exception as ex:
                    items.append({"file": name, "status": "error", "error": str(ex)})
            meta = write_report(out, items, title or out.name, predictor)
        finally:
            predictor.threshold = old

    rid = out.name
    return jsonify(id=rid, meta=meta, items=with_urls(rid, items), report_url=f"/reports/{rid}/report.html",
                   csv_url=f"/reports/{rid}/results.csv", folder=str(out))


def with_urls(rid, items):
    for it in items:                                       # turn file paths into URLs for the page
        for k in ("image", "marked"):
            if it.get(k):
                it[k + "_url"] = f"/reports/{rid}/{it[k]}"
    return items


def run_video(job, path, name, title, rooms, threshold):
    def progress(t, length, frames, found):
        job.update(t=t, length=length, frames=frames, found=found)
        if job["cancel"]:
            raise video.Cancelled()
    out = None
    try:
        out = new_report_dir(title or Path(name).stem)
        meta, items = video.analyse_video(path, predictor, out, title or Path(name).stem, rooms, name,
                                          frame_lock=lock, progress=progress, threshold=threshold)
        rid = out.name
        job["result"] = dict(id=rid, meta=meta, items=with_urls(rid, items), report_url=f"/reports/{rid}/report.html",
                             csv_url=f"/reports/{rid}/results.csv", folder=str(out))
        job["state"] = "done"
    except video.Cancelled:
        job["state"] = "cancelled"
    except video.VideoError as ex:
        job.update(state="error", error=str(ex))
    except Exception as ex:
        app.logger.exception("Video check failed")
        job.update(state="error", error=f"{type(ex).__name__}: {ex}")
    finally:
        os.unlink(path)                                    # the uploaded copy; the original stays where it was
        if out and job["state"] != "done":
            shutil.rmtree(out, ignore_errors=True)         # nothing was finished, so leave no empty report


@app.post("/api/video")
def start_video():
    request.max_content_length = MAX_VIDEO
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify(error="No video was uploaded."), 400
    name = Path(f.filename).name
    if Path(name).suffix.lower() not in video.VIDEO_EXT:
        return jsonify(error="Unsupported file type. Use MP4 or MOV."), 400
    if any(j["state"] == "running" for j in jobs.values()):
        return jsonify(error="Another video is being checked. Wait for it to finish, or stop it."), 409
    try:
        rooms = video.parse_rooms(request.form.get("rooms", ""))
        threshold = min(max(float(request.form.get("threshold") or predictor.threshold), 0.3), 0.99)
    except video.VideoError as ex:
        return jsonify(error=str(ex)), 400
    except ValueError:
        threshold = predictor.threshold
    fd, path = tempfile.mkstemp(suffix=Path(name).suffix.lower(), prefix="walkthrough_")
    os.close(fd)
    f.save(path)
    jid = uuid.uuid4().hex[:12]
    job = jobs[jid] = {"state": "running", "cancel": False, "t": 0, "length": 0, "frames": 0, "found": 0}
    title = (request.form.get("title") or "").strip()[:80]
    threading.Thread(target=run_video, args=(job, path, name, title, rooms, threshold), daemon=True).start()
    return jsonify(job=jid)


@app.get("/api/video/<jid>")
def video_state(jid):
    if jid not in jobs:
        return jsonify(error="This check is not known. Was the app restarted?"), 404
    return jsonify({k: v for k, v in jobs[jid].items() if k != "cancel"})


@app.post("/api/video/<jid>/stop")
def stop_video(jid):
    if jid in jobs:
        jobs[jid]["cancel"] = True
    return jsonify(ok=True)


@app.get("/video.js")
def video_js():
    return send_file(WEB / "video.js", mimetype="text/javascript", max_age=0)


@app.get("/api/reports")
def list_reports():
    rows = []
    for d in sorted(REPORTS.glob("*/results.json"), reverse=True)[:30]:
        try:
            meta = json.loads(d.read_text())["meta"]
        except Exception:
            continue
        rows.append({"id": d.parent.name, "title": meta.get("title"), "created": meta.get("created"),
                     "images": meta.get("images"), "kind": meta.get("kind", "photos"),
                     "length": meta.get("length"), "counts": meta.get("counts"),
                     "report_url": f"/reports/{d.parent.name}/report.html"})
    return jsonify(rows)


@app.get("/reports/<rid>/<path:name>")
def report_file(rid, name):
    folder = (REPORTS / rid).resolve()
    if folder.parent != REPORTS.resolve() or not folder.is_dir():
        abort(404)
    if name == "report.html" and (folder / name).is_file():     # add "Is this right?" to new and old reports
        page = (folder / name).read_text(encoding="utf-8")
        return page.replace("</body>", '<script src="/feedback.js"></script></body>')
    return send_from_directory(folder, name)


@app.get("/feedback.js")
def feedback_js():
    return send_file(WEB / "feedback.js", mimetype="text/javascript", max_age=0)


def load_corrections():
    f = CORRECTIONS / "corrections.json"
    return json.loads(f.read_text()) if f.is_file() else {}


@app.get("/api/feedback")
def get_feedback():
    rid = request.args.get("report", "")
    return jsonify({v["image"]: {"answer": v["answer"]} for v in load_corrections().values() if v["report"] == rid})


@app.post("/api/feedback")
def save_feedback():
    d = request.get_json(silent=True) or {}
    rid, image, answer = str(d.get("report", "")), str(d.get("image", "")), str(d.get("answer", ""))
    try:
        items = json.loads((REPORTS / Path(rid).name / "results.json").read_text())["items"]
        item = next(i for i in items if i.get("image") == image)
    except (OSError, ValueError, StopIteration):
        return jsonify(error="That photo is not in a saved report."), 404
    if answer not in ANSWERS | {"right", "skip"}:
        return jsonify(error="Unknown answer."), 400
    rid = Path(rid).name
    name = f"{rid}__{Path(image).name}"
    with feedback_lock:
        log = load_corrections()
        for folder in ANSWERS:                             # a changed answer replaces the earlier one
            (CORRECTIONS / folder / name).unlink(missing_ok=True)
        if answer in ANSWERS:
            (CORRECTIONS / answer).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPORTS / rid / image, CORRECTIONS / answer / name)
        CORRECTIONS.mkdir(parents=True, exist_ok=True)
        log[name] = {"report": rid, "image": image, "file": item.get("file"), "answer": answer,
                     "app_said": item.get("status"), "app_type": item.get("primary"),
                     "model": str(predictor.model_path.parent.name), "when": dt.datetime.now().isoformat(timespec="seconds")}
        tmp = CORRECTIONS / "corrections.json.tmp"
        tmp.write_text(json.dumps(log, indent=2))
        tmp.replace(CORRECTIONS / "corrections.json")
    return jsonify(ok=True, total=len(log))


def main():
    global predictor
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", help="default: runs/bd3_resnet18/best_model.pt")
    a = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    predictor = Predictor(model_path=a.model, helper=True)
    print(f"Model loaded on {predictor.device}: {predictor.model_path}")
    print(f"Open http://127.0.0.1:{a.port} in your browser. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
