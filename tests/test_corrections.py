"""Turning answers to "Is this right?" into training data."""

import csv
import json
import random
import zipfile

import pytest
from conftest import wall

import add_corrections


@pytest.fixture
def project(tmp_path, monkeypatch, model):
    """An empty project with a small data/v6."""
    data = tmp_path / "data"
    for name, folder in (("DATA", ""), ("BASE", "v6"), ("OUT", "v7"), ("TEST", "own_test"), ("COR", "corrections")):
        monkeypatch.setattr(add_corrections, name, data / folder)
    monkeypatch.setattr(add_corrections, "ROOT", tmp_path)
    monkeypatch.setattr(add_corrections, "Predictor", lambda: model)
    monkeypatch.setattr(add_corrections.Path, "home", lambda: tmp_path)
    for split in ("train", "val", "test"):
        (data / "v6" / split / "plain").mkdir(parents=True)
    (tmp_path / "reports/r1/images").mkdir(parents=True)
    (data / "corrections").mkdir()
    return tmp_path


def answers(project, *rows):
    """rows: (picture, what the app said, answer, time). Pictures with the same number look the same."""
    log = {}
    for i, (number, said, answer, when) in enumerate(rows):
        image = f"images/{i}.jpg"
        wall((300 + number, 300)).save(project / "reports/r1" / image)
        status = "unsure" if said == "check" else "defect"
        log[str(i)] = {
            **{"report": "r1", "image": image, "answer": answer},
            **{"app_said": status, "app_type": said, "when": when},
        }
    (project / "data/corrections/corrections.json").write_text(json.dumps(log))


def collected():
    photos, _, _ = add_corrections.collect()
    return sorted(answer for answer, _ in photos.values())


def test_right_uses_what_the_app_said(project):
    answers(project, (1, "crack", "right", "10:00"), (2, "crack", "plain", "10:01"))
    assert collected() == ["crack", "plain"]


def test_latest_answer_for_the_same_photo_wins(project):
    answers(project, (1, "peeling", "plain", "10:05"), (1, "peeling", "not_a_wall", "10:00"))
    assert collected() == ["plain"]


def test_cannot_tell_cancels_an_earlier_answer(project):
    answers(project, (1, "peeling", "stain", "10:00"), (1, "peeling", "skip", "10:05"))
    assert collected() == []


def test_right_on_please_check_is_not_used(project):
    answers(project, (1, "check", "right", "10:00"))
    assert collected() == []


def test_every_fifth_photo_is_kept_for_testing(project):
    clean = project / "data/clean_tiles"
    clean.mkdir()
    for i in range(6):
        wall((700 + i, 500)).save(clean / f"{i}.jpg")
    add_corrections.main()
    assert len(list((project / "data/own_test/plain").iterdir())) == 1
    used = {p.name.split("_")[1] for p in (project / "data/v7/train/plain").iterdir()}
    assert len(used) == 5


def test_extra_concrete_never_comes_from_test_photos(project):
    (project / "Downloads/sdnet").mkdir(parents=True)
    with zipfile.ZipFile(project / "Downloads/sdnet/SDNET2018.zip", "w") as z:
        for photo in ("7001", "7002", "7003"):  # 7001 trains, 7002 tests, 7003 was never used
            for piece in range(5):
                z.writestr(f"W/UW/{photo}-{piece}.jpg", b"x")
        z.writestr("W/CW/7001-9.jpg", b"cracked")
    (project / "data/v3").mkdir()
    with open(project / "data/v3/sdnet_manifest.csv", "w", newline="") as fh:
        rows = [["W/UW/7001-0.jpg", "plain", "train"], ["W/UW/7002-0.jpg", "plain", "test"]]
        csv.writer(fh).writerows([["file", "class", "used_for"], *rows])
    plain = project / "data/v7/train/plain"
    plain.mkdir(parents=True)
    add_corrections.add_clean_concrete(random.Random(1))
    assert sorted(p.name for p in plain.iterdir()) == [f"sdnetmore_7001-{i}.jpg" for i in (1, 2, 3, 4)]
