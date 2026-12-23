"""The web page: uploads, reports, videos and "Is this right?"."""

import io
import json
import time

import pytest
from conftest import pan, wall, write_video

import app as app_module
from common import ANSWERS, COLOURS, DEFECT_GROUPS, LABELS


def photo(*patches):
    data = io.BytesIO()
    wall((800, 600), patches).save(data, "JPEG")
    data.seek(0)
    return data


def upload(client, *files, **form):
    return client.post("/api/analyse", data={"images": list(files), **form})


def wait(client, jid):
    for _ in range(300):
        state = client.get(f"/api/video/{jid}").json
        if state["state"] != "running":
            return state
        time.sleep(0.05)
    raise AssertionError("the video check did not finish")


@pytest.fixture
def walk(tmp_path):
    scene = wall((2000, 450), [("crack", (700, 150, 850, 300))])
    return write_video(tmp_path / "walk.mp4", pan(scene, 5, start=200, speed=80))


# ---------------------------------------------------------------- photos
def test_pages(client):
    for url in ("/", "/feedback.js", "/video.js", "/api/status", "/api/reports"):
        assert client.get(url).status_code == 200, url
    assert client.get("/app.js").status_code == 404


def test_upload_and_open_the_report(client):
    r = upload(client, (photo(("crack", (500, 300, 640, 440))), "wall.jpg"), title="Hall").json
    assert [i["status"] for i in r["items"]] == ["defect"]
    assert client.get(r["items"][0]["marked_url"]).status_code == 200
    page = client.get(r["report_url"])
    assert "wall.jpg" in page.text and "/feedback.js" in page.text
    assert [x["title"] for x in client.get("/api/reports").json] == ["Hall"]


def test_a_wrong_file_does_not_stop_the_others(client):
    items = upload(client, (io.BytesIO(b"x"), "IMG_1.HEIC"), (photo(), "wall.jpg")).json["items"]
    assert [i["status"] for i in items] == ["error", "no_defect"]
    assert "HEIC" in items[0]["error"]


def test_nothing_uploaded(client):
    assert upload(client).status_code == 400


def test_threshold_is_only_for_this_upload(client, model):
    assert upload(client, (photo(), "a.jpg"), threshold="0.9").json["meta"]["threshold"] == 0.9
    assert upload(client, (photo(), "a.jpg"), threshold="abc").json["meta"]["threshold"] == 0.7
    assert model.threshold == 0.7


def test_files_outside_the_reports_folder_are_refused(client, folders):
    (folders / "secret.txt").write_text("secret")
    for url in ("/reports/../secret.txt", "/reports/%2e%2e/secret.txt", "/reports/x/../../secret.txt"):
        assert client.get(url).status_code == 404, url


def test_page_knows_every_defect_type(client):
    page, choices = client.get("/").text, client.get("/feedback.js").text
    for g in DEFECT_GROUPS:
        assert g in LABELS and g in COLOURS
        assert f'{g}:"#{"{:02x}{:02x}{:02x}".format(*COLOURS[g])}"' in page
    for answer in ANSWERS:
        assert f'["{answer}", "' in choices


# ---------------------------------------------------------------- "Is this right?"
def test_changing_an_answer_moves_the_photo(client, folders):
    r = upload(client, (photo(("crack", (500, 300, 640, 440))), "wall.jpg")).json
    sent = {"report": r["id"], "image": r["items"][0]["image"]}
    for answer, copies in (("peeling", ["peeling"]), ("plain", ["plain"]), ("right", [])):
        assert client.post("/api/feedback", json={**sent, "answer": answer}).json["total"] == 1
        assert [p.parent.name for p in (folders / "corrections").rglob("*.jpg")] == copies
    assert client.get(f"/api/feedback?report={r['id']}").json == {sent["image"]: {"answer": "right"}}


def test_wrong_feedback_is_refused(client):
    r = upload(client, (photo(), "wall.jpg")).json
    good = {"report": r["id"], "image": r["items"][0]["image"], "answer": "plain"}
    assert client.post("/api/feedback", json={**good, "answer": "banana"}).status_code == 400
    assert client.post("/api/feedback", json={**good, "image": "../../x.jpg"}).status_code == 404
    assert client.post("/api/feedback", json={**good, "report": "nothing"}).status_code == 404


# ---------------------------------------------------------------- videos
def test_video_from_upload_to_report(client, walk):
    form = {"video": (io.BytesIO(walk.read_bytes()), "walk.mp4"), "rooms": "0:00 Hall", "title": "Flat 302"}
    done = wait(client, client.post("/api/video", data=form).json["job"])
    assert done["state"] == "done", done
    (x,) = done["result"]["items"]
    assert (x["primary"], x["room"]) == ("crack", "Hall")
    assert client.get(x["image_url"]).status_code == 200
    page = client.get(done["result"]["report_url"]).text
    assert "Hall" in page and "/feedback.js" in page
    assert client.get("/api/reports").json[0]["kind"] == "video"


def test_video_problems_are_explained(client):
    def send(name, data=b"x", **form):
        return client.post("/api/video", data={"video": (io.BytesIO(data), name), **form})

    assert send("notes.txt").status_code == 400
    assert "room line" in send("walk.mp4", rooms="Kitchen").json["error"]
    state = wait(client, send("walk.mp4").json["job"])
    assert state["state"] == "error" and "could not be opened" in state["error"]


def test_only_one_video_at_a_time_and_stop(client, walk, folders):
    app_module.gpu_lock.acquire()  # keeps the first check waiting
    try:
        first = client.post("/api/video", data={"video": (io.BytesIO(walk.read_bytes()), "walk.mp4")}).json["job"]
        second = client.post("/api/video", data={"video": (io.BytesIO(b"x"), "b.mp4")})
        assert second.status_code == 409
        client.post(f"/api/video/{first}/stop")
    finally:
        app_module.gpu_lock.release()
    assert wait(client, first)["state"] == "cancelled"
    time.sleep(0.2)
    assert list((folders / "reports").iterdir()) == []


def test_unknown_video(client):
    assert client.get("/api/video/nothing").status_code == 404


def test_a_damaged_report_does_not_hide_the_others(client, folders):
    upload(client, (photo(), "a.jpg"), title="Good")
    (folders / "reports" / "bad").mkdir()
    (folders / "reports" / "bad" / "results.json").write_text(json.dumps([]) + "{")
    assert [r["title"] for r in client.get("/api/reports").json] == ["Good"]
