"""Turning answers to "Is this right?" into training data."""

import json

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
