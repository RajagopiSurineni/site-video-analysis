"""How one photo is judged, marked and reported."""

import csv
import json

import pytest
import torch
from conftest import wall
from PIL import Image

import arch
import common
import report
from predictor import annotate, positions


def groups(boxes):
    return {b["group"] for b in boxes}


@pytest.mark.parametrize("length", [641, 800, 1000, 1365, 2048])
def test_tiles_cover_the_whole_photo(length):
    starts = positions(length, 300, 225)
    assert starts[0] == 0
    assert starts[-1] + 300 == length
    assert all(b - a <= 300 for a, b in zip(starts, starts[1:], strict=False))


def test_small_photo_is_judged_whole(model):
    assert model.tiles((640, 480)) == []
    assert len(model.tiles((641, 480))) > 1


def test_clean_wall(model):
    r = model.analyse(wall((1000, 700)))
    assert (r["status"], r["primary"], r["boxes"], r["defects"]) == ("no_defect", "plain", [], [])


@pytest.mark.parametrize("what", common.DEFECT_GROUPS)
def test_each_defect_is_named_and_marked_in_the_right_place(model, what):
    r = model.analyse(wall((1000, 700), [(what, (820, 520, 950, 650))]))
    assert (r["status"], r["primary"]) == ("defect", what)
    assert groups(r["boxes"]) == {what}
    for x0, y0, x1, y1 in (b["box"] for b in r["boxes"]):
        assert x0 < 950 and x1 > 820 and y0 < 650 and y1 > 520


def test_small_photo_gets_shading_instead_of_areas(model):
    r = model.analyse(wall((400, 400), [("crack", (0, 0, 120, 120))]))
    assert r["boxes"] == [] and r["heat"]["crack"]


def test_not_a_wall(model):
    r = model.analyse(wall((1000, 700), [("not_a_wall", (0, 0, 1000, 700))]))
    assert r["status"] == "not_wall"
    assert r["skipped_tiles"] == r["tiles"]


def test_damage_of_an_unclear_type(model):
    mixed = [("peeling", (100, 100, 220, 220)), ("spalling", (220, 100, 340, 220))]
    r = model.analyse(wall((700, 450), mixed))
    unclear = next(b for b in r["boxes"] if b["group"] == "unclear")
    assert set(unclear["candidates"]) == {"Peeling", "Spalling"}
    assert r["status"] == "defect"


def test_second_model_marks_please_check(model):
    r = model.analyse(wall((1000, 700), [("helper_only", (820, 520, 950, 650))]))
    assert groups(r["boxes"]) == {"check"}
    assert (r["status"], r["primary"]) == ("unsure", "check")


def test_second_opinion_can_be_switched_off(model):
    photo = wall((1000, 700), [("helper_only", (820, 520, 950, 650))])
    model.second_opinion = False
    assert model.analyse(photo)["status"] == "no_defect"
    model.second_opinion, model.helper = True, None
    assert model.analyse(photo)["status"] == "no_defect"


def test_second_model_is_ignored_where_it_is_not_a_wall(model):
    r = model.analyse(wall((1000, 700), [("not_a_wall", (0, 0, 1000, 700)), ("helper_only", (820, 520, 950, 650))]))
    assert "check" not in groups(r["boxes"])


def test_threshold_of_one_request_does_not_change_the_model(model):
    strict = model.with_threshold(0.95)
    assert (strict.threshold, model.threshold) == (0.95, 0.7)


def test_blurry_photo_has_low_detail(model):
    assert model.analyse(wall((800, 600), texture=False))["low_detail"]
    assert not model.analyse(wall((800, 600)))["low_detail"]


def test_marked_photo_keeps_its_size_and_shows_colour(model):
    img = wall((1000, 700), [("crack", (820, 520, 950, 650))])
    out = annotate(img, model.analyse(img))
    assert out.size == img.size
    assert out.getpixel((700, 400)) != img.getpixel((700, 400)) or out.getpixel((800, 500)) != img.getpixel((800, 500))


def test_large_photo_is_turned_and_made_smaller(model):
    photo = Image.new("RGB", (4000, 3000))
    exif = photo.getexif()
    exif[0x0112] = 6  # the camera was held upright
    photo.info["exif"] = exif.tobytes()
    assert model.prepare(photo).size == (1536, 2048)


# ---------------------------------------------------------------- the report
def test_report_files(folders, model, tmp_path):
    wall((800, 600), [("crack", (500, 300, 640, 440))]).save(tmp_path / "a.jpg")
    (tmp_path / "b.jpg").write_text("this is not a photo")
    folder = report.new_report_dir("Flat 302, hall")
    meta, items = report.photo_report([(n, tmp_path / n) for n in ("a.jpg", "b.jpg")], model, folder, "Flat 302, hall")
    assert folder.name.endswith("_Flat-302-hall")
    assert [i["status"] for i in items] == ["defect", "error"]
    assert (meta["counts"]["defect"], meta["counts"]["error"]) == (1, 1)
    assert json.loads((folder / "results.json").read_text())["items"] == json.loads(json.dumps(items))
    assert (folder / items[0]["marked"]).is_file()
    with open(folder / "results.csv", newline="") as fh:
        assert [row["file"] for row in csv.DictReader(fh)] == ["a.jpg", "b.jpg"]


def test_file_names_cannot_break_the_report_page(folders, model):
    folder = report.new_report_dir()
    report.photo_report([("<script>alert(1)</script>.jpg", folder / "missing.jpg")], model, folder, "<b>x</b>")
    page = (folder / "report.html").read_text()
    assert "<script>alert" not in page and "<b>x</b>" not in page


# ---------------------------------------------------------------- settings
def test_no_gpu_means_stop(monkeypatch):
    monkeypatch.delenv("ALLOW_CPU", raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="no GPU"):
        arch.pick_device()


def test_apple_gpu_is_used(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert arch.pick_device().type == "mps"


def test_mistake_in_config_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    assert common.load_settings("image_stage") == {}
    (tmp_path / "config.json").write_text('{"image_stage": {"threshold": 0.7,}}')
    with pytest.raises(SystemExit, match="config.json has a mistake"):
        common.load_settings("image_stage")
