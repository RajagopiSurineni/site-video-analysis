"""Reading a video, following defects through it, and its report."""

import numpy as np
import pytest
from conftest import pan, wall, write_video
from PIL import Image, ImageFilter

import video
import video_report
from common import VideoError
from tracking import Finding, overlap, sightings


def place(group, box, score=0.9):
    return {"group": group, "score": score, "box": list(box)}


def result(*boxes):
    return {"boxes": list(boxes), "defects": [], "heat": {}}


def found(regions):
    return sorted(r["group"] for r in regions)


# ---------------------------------------------------------------- rooms and times
def test_rooms_are_read_in_time_order():
    text = "1:20 - Kitchen\n0:00 Living room; 1:02:05 Terrace"
    assert video.parse_rooms(text) == [(0, "Living room"), (80, "Kitchen"), (3725, "Terrace")]
    assert video.parse_rooms("  \n ") == []


@pytest.mark.parametrize("line", ["Kitchen 0:26", "0:99 Kitchen", "26 Kitchen", "0:26"])
def test_a_wrong_room_line_is_explained(line):
    with pytest.raises(VideoError, match="Could not read the room line"):
        video.parse_rooms(line)


def test_clock():
    assert [video_report.clock(t) for t in (0, 65.9, 3725)] == ["0:00", "1:05", "1:02:05"]


def test_room_of_a_finding():
    rooms = [(0, "Living room"), (80, "Kitchen")]
    assert [video_report.room_at(rooms, t) for t in (0, 79.9, 80, 500)] == ["Living room"] * 2 + ["Kitchen"] * 2
    assert video_report.room_at([(10, "Hall")], 5) == ""


# ---------------------------------------------------------------- one frame
def test_touching_areas_are_one_place():
    r = sightings(result(place("stain", (0, 0, 300, 300)), place("peeling", (200, 0, 500, 300))))
    assert len(r) == 1
    assert r[0]["box"] == [0, 0, 500, 300]
    assert set(r[0]["top"]) == {"stain", "peeling"}


def test_areas_apart_are_two_places():
    assert len(sightings(result(place("stain", (0, 0, 200, 200)), place("stain", (400, 0, 600, 200))))) == 2


def test_a_crack_is_never_hidden_in_another_finding():
    boxes = [
        place("stain", (0, 0, 300, 300), 0.95),
        place("crack", (200, 0, 500, 300), 1.0),
        place("peeling", (200, 200, 500, 500)),
    ]
    assert found(sightings(result(*boxes))) == ["crack", "stain"]


def test_unnamed_damage_next_to_a_crack_belongs_to_it():
    boxes = [place("crack", (0, 0, 300, 300)), place("check", (200, 0, 500, 300)), place("unclear", (400, 0, 700, 300))]
    r = sightings(result(*boxes))
    assert found(r) == ["crack"] and r[0]["box"] == [0, 0, 700, 300]


def test_overlap_is_a_part_of_the_smaller_box():
    assert overlap([0, 0, 100, 100], [50, 0, 1000, 100]) == 0.5
    assert overlap([0, 0, 10, 10], [10, 0, 20, 10]) == 0


def test_visits():
    f = Finding()
    f.times = [1, 2, 3, 20, 21]
    assert f.visits() == [[1, 3], [20, 21]]


# ---------------------------------------------------------------- reading the file
def test_the_sharpest_frame_is_used(tmp_path):
    sharp = wall((640, 360))
    blurred = sharp.filter(ImageFilter.GaussianBlur(4))
    path = write_video(tmp_path / "v.mp4", ([blurred] * 4 + [sharp] + [blurred] * 5) * 2)
    times = [t for t, _, _ in video.sharp_frames(path, 1)]
    assert [round(t % 1, 1) for t in times] == [0.4, 0.4]


def test_camera_speed(tmp_path):
    scene = wall((4000, 450))
    slow = list(video.sharp_frames(write_video(tmp_path / "s.mp4", pan(scene, 3, speed=80)), 1))
    fast = list(video.sharp_frames(write_video(tmp_path / "f.mp4", pan(scene, 3, speed=800)), 1))
    assert slow[-1][2] == pytest.approx(0.1, abs=0.03)
    assert fast[-1][2] == pytest.approx(1.0, abs=0.1)


def test_a_wrong_file_is_explained(tmp_path):
    (tmp_path / "v.mp4").write_text("hello")
    with pytest.raises(VideoError, match="could not be opened"):
        video.probe(tmp_path / "v.mp4")


# ---------------------------------------------------------------- the whole job
def check(tmp_path, model, frames, rooms=()):
    path = write_video(tmp_path / "walk.mp4", frames)
    return video.analyse_video(path, model, tmp_path / "report", "Test", rooms)


def test_one_defect_in_many_frames_is_one_finding(tmp_path, model):
    scene = wall((2000, 450), [("stain", (900, 150, 1050, 300))])
    meta, items = check(tmp_path, model, pan(scene, 12, speed=80))
    assert [(x["primary"], x["sure"]) for x in items] == [("stain", True)]
    assert items[0]["frames"] >= 5
    assert meta["counts"] == {"defect": 1, "unsure": 0}


def test_two_defects_are_two_findings(tmp_path, model):
    scene = wall((3000, 450), [("stain", (700, 150, 850, 300)), ("peeling", (2100, 150, 2250, 300))])
    _, items = check(tmp_path, model, pan(scene, 14, speed=150))
    assert [x["primary"] for x in items] == ["stain", "peeling"]


def test_a_defect_filmed_again_is_counted_once(tmp_path, model):
    rng = np.random.default_rng(5)
    spots = Image.fromarray(rng.integers(120, 240, (30, 200, 1), np.uint8).repeat(3, 2)).resize((3000, 450))
    spots.paste((128, 0, 255), (400, 150, 550, 300))
    there, back = pan(spots, 12, speed=180), pan(spots, 4, start=60, speed=20)
    _, items = check(tmp_path, model, there + back)
    assert [x["primary"] for x in items] == ["stain"]
    assert len(items[0]["visits"]) == 2


def test_seen_once_is_please_check(tmp_path, model):
    clean, stain = wall((800, 450)), wall((800, 450), [("stain", (300, 100, 500, 300))])
    _, items = check(tmp_path, model, [clean] * 20 + [stain] * 10 + [clean] * 20)
    assert [(x["primary"], x["sure"], x["status"]) for x in items] == [("stain", False, "unsure")]


def test_rooms_and_coverage(tmp_path, model):
    clean, door = wall((800, 450)), wall((800, 450), [("not_a_wall", (0, 0, 800, 450))])
    stain = wall((800, 450), [("stain", (300, 100, 500, 300))])
    rooms = [(0, "Hall"), (3, "Kitchen")]
    meta, items = check(tmp_path, model, [clean] * 30 + [stain] * 30 + [door] * 20, rooms)
    assert meta["frames"] == {"clear": 3, "marked": 3, "not_wall": 2}
    assert [(r["room"], r["frames"], r["findings"]) for r in meta["rooms"]] == [("Hall", 3, 0), ("Kitchen", 5, 1)]
    assert items[0]["room"] == "Kitchen"
    page = (tmp_path / "report" / "report.html").read_text()
    assert "not covered" in page and "Not checked: not a wall" in page


def test_fast_and_blurry_frames_are_not_called_clear(tmp_path, model):
    fast = check(tmp_path, model, pan(wall((4000, 450)), 3, speed=900))[0]
    assert "too_fast" in fast["frames"]
    smooth = check(tmp_path, model, [wall((800, 450), texture=False)] * 20)[0]
    assert smooth["frames"] == {"low_detail": 2}


def test_half_a_video_gives_a_warning():
    assert "NOT checked" in video_report.damaged_file_warning(read_to=1, length=46)
    assert video_report.damaged_file_warning(read_to=45, length=46) == ""


def test_too_long_video_is_refused(tmp_path, model, monkeypatch):
    monkeypatch.setattr(video, "probe", lambda path: (30, 3600))
    with pytest.raises(VideoError, match="limit is 20 minutes"):
        video.analyse_video("x.mp4", model, tmp_path)
