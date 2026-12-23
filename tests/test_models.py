"""Checks with the real trained models and real pictures. Slower: needs the GPU, runs/ and data/.

They protect against a change that quietly makes the results worse. Run only these with: pytest -m models
"""

from collections import Counter

import pytest
from PIL import Image

import video
from common import IMAGE_EXT, ROOT
from predictor import Predictor, damage

WALK = ROOT / "data/own_videos/test_walkthrough.mp4"
MODELS = [ROOT / "runs/dino_v7/best_model.pt", ROOT / "runs/v5/best_model.pt"]
# Share of the test pictures that must be named correctly. dino_v7 measured on 23 Dec 2026: crack 99%, peeling 94%,
# stain 96%, spalling 87% (often taken for peeling), algae 99%, no defect 100%. The limits are a few points lower.
LEAST = {"crack": 0.95, "peeling": 0.90, "stain": 0.92, "spalling": 0.82, "algae": 0.95, "plain": 0.96}
pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not all(m.is_file() for m in MODELS), reason="the trained models are not on this computer"),
]


@pytest.fixture(scope="module")
def real():
    return Predictor(helper=True)


@pytest.mark.parametrize(("kind", "least"), LEAST.items())
def test_pictures_never_used_in_training(real, kind, least):
    folder = ROOT / "data/v5/test" / kind
    if not folder.is_dir():
        pytest.skip("data/v5 is not on this computer")
    files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXT]
    likely = [max(s, key=s.get) for s in real.scores([real.prepare(Image.open(f)) for f in files])]
    assert likely.count(kind) / len(files) >= least, Counter(likely)


def test_honeycombing_in_places_never_used_in_training(real):
    folder = ROOT / "data/convid_test/honeycombing"
    if not folder.is_dir():
        pytest.skip("data/convid_test is not on this computer")
    scores = real.scores([real.prepare(Image.open(f)) for f in sorted(folder.glob("*.jpg"))])
    assert sum(damage(s) >= real.threshold for s in scores) / len(scores) >= 0.95


@pytest.mark.skipif(not WALK.is_file(), reason="the test video is not on this computer")
def test_the_test_video(real, tmp_path):
    rooms = [(0, "Living room"), (26, "Kitchen"), (40, "Living room")]
    meta, items = video.analyse_video(WALK, real, tmp_path, "Test", rooms)
    sure = [x for x in items if x["sure"]]
    assert [x["primary"] for x in sure] == ["crack", "peeling", "honeycombing"]
    assert len(sure[0]["visits"]) == 2  # filmed at the start and again at the end: one finding
    assert sure[2]["room"] == "Kitchen"
    assert meta["frames"]["not_wall"] >= 5  # the desk
