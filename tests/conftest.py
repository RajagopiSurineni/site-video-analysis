"""Shared helpers. A pretend model reads colours instead of damage, so most tests need no GPU and no trained model."""

import cv2
import numpy as np
import pytest
from PIL import Image

import app as app_module
import report
from common import DEFECT_GROUPS, ROOT
from predictor import Predictor

CLASSES = ["algae", "crack", "honeycombing", "not_a_wall", "peeling", "plain", "spalling", "stain"]
WALL = (200, 200, 200)
PAINT = {  # a patch of this colour is this kind of damage to the pretend model
    "crack": (255, 0, 0),
    "honeycombing": (0, 128, 128),
    "peeling": (255, 128, 0),
    "stain": (128, 0, 255),
    "spalling": (0, 0, 255),
    "algae": (0, 255, 0),
    "not_a_wall": (0, 0, 0),
    "helper_only": (255, 255, 0),  # damage that only the second model sees
}


class PretendModel(Predictor):
    """Scores a picture by the paint in it. 4% of paint is enough to be sure."""

    def __init__(self, sees=(), helper=None):
        self.classes, self.arch, self.img_size = CLASSES, "dinov2_small", 252
        self.threshold, self.clear_threshold, self.helper_threshold = 0.7, 0.7, 0.8
        self.second_opinion = True
        self.max_tile, self.min_tile, self.overlap, self.tile_above, self.max_side = 512, 224, 0.25, 640, 2048
        self.device, self.model_path, self.helper = "pretend", ROOT / "runs" / "pretend" / "best_model.pt", helper
        self.sees = {**{k: v for k, v in PAINT.items() if k != "helper_only"}, **dict(sees)}

    def class_scores(self, crops):
        return [self._read(np.asarray(c.convert("RGB")).astype(int)) for c in crops]

    def _read(self, a):
        share = dict.fromkeys(CLASSES, 0.0)
        for name, colour in self.sees.items():
            part = (np.abs(a - colour).max(2) < 60).mean()
            share[name] += min(1.0, part / 0.04) if name != "not_a_wall" else float(part)
        total = sum(share.values())
        if total > 1:
            share = {k: v / total for k, v in share.items()}
        share["plain"] = max(0.0, 1 - sum(share.values()))
        return [share[c] for c in CLASSES]


def wall(size=(400, 400), patches=(), texture=True):
    """A wall with painted patches: [(what, (left, top, right, bottom))]"""
    a = np.full((size[1], size[0], 3), WALL, np.uint8)
    if texture:
        a = np.clip(a + np.random.default_rng(1).normal(0, 12, (*a.shape[:2], 1)), 0, 255).astype(np.uint8)
    for what, (x0, y0, x1, y1) in patches:
        a[y0:y1, x0:x1] = PAINT[what]
    return Image.fromarray(a)


def write_video(path, frames, fps=10):
    """Save PIL pictures as an MP4."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frames[0].size)
    for f in frames:
        out.write(np.asarray(f)[:, :, ::-1])
    out.release()
    return path


def pan(scene, seconds, start=0, speed=60, fps=10, size=(800, 450)):
    """The camera moves over a wide scene. Returns the frames."""
    xs = [round(start + i * speed / fps) for i in range(int(seconds * fps))]
    return [scene.crop((x, 0, x + size[0], size[1])) for x in xs]


@pytest.fixture
def model():
    helper = PretendModel(sees={"spalling": PAINT["helper_only"]})
    return PretendModel(helper=helper)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Reports and corrections go to an empty folder, never to the real ones."""
    monkeypatch.setattr(report, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(app_module, "CORRECTIONS", tmp_path / "corrections")
    (tmp_path / "reports").mkdir()
    return tmp_path


@pytest.fixture
def client(folders, model):
    app_module.app.config.update(TESTING=True, PREDICTOR=model)
    app_module.jobs.clear()
    return app_module.app.test_client()


assert set(DEFECT_GROUPS) < set(CLASSES)
