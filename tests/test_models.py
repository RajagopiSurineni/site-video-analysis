"""Checks with the real trained models and real pictures. Slower: needs the GPU, runs/ and data/.

They protect against a change that quietly makes the results worse. Run only these with: pytest -m models
"""

from collections import Counter

import pytest
from PIL import Image

import video
from common import IMAGE_EXT, ROOT
from predictor import Predictor

WALK = ROOT / "data/own_videos/test_walkthrough.mp4"
MODELS = [ROOT / "runs/dino/best_model.pt", ROOT / "runs/v5/best_model.pt"]
# Share of the test pictures that must be named correctly. DINOv2 measured on 23 Dec 2026: crack 96%, peeling 95%,
# stain 94%, spalling 85% (often taken for peeling), algae 100%, no defect 99%. The limits are about 3 points lower.
LEAST = {"crack": 0.93, "peeling": 0.92, "stain": 0.90, "spalling": 0.82, "algae": 0.97, "plain": 0.96}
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


@pytest.mark.skipif(not WALK.is_file(), reason="the test video is not on this computer")
def test_the_test_video(real, tmp_path):
    rooms = [(0, "Living room"), (26, "Kitchen"), (40, "Living room")]
    meta, items = video.analyse_video(WALK, real, tmp_path, "Test", rooms)
    sure = [x for x in items if x["sure"]]
    assert [x["primary"] for x in sure] == ["crack", "peeling", "crack"]
    assert len(sure[0]["visits"]) == 2  # filmed at the start and again at the end: one finding
    assert {x["room"] for x in items if not x["sure"]} == {"Kitchen"}
    assert meta["frames"]["not_wall"] >= 5  # the desk
