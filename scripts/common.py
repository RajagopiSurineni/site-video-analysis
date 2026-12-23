"""Names, colours and settings shared by all parts of the project."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}

GROUP_OF = {"major_crack": "crack", "minor_crack": "crack"}  # model class -> defect type; other classes keep their name
DEFECT_GROUPS = ["crack", "honeycombing", "peeling", "stain", "spalling", "algae"]
ANSWERS = [*DEFECT_GROUPS, "plain", "not_a_wall"]  # what a photo can be corrected to, and trained as
NOT_NAMED = {"unclear", "check"}  # marked areas without a defect type
LOW_PRIORITY = {"spalling", "algae"}  # mostly aged or outdoor surfaces in the training photos
LABELS = {
    "crack": "Crack",
    "honeycombing": "Honeycombing",
    "peeling": "Peeling",
    "stain": "Stain / mark",
    "spalling": "Spalling",
    "algae": "Algae",
    "plain": "No defect",
    "not_a_wall": "Not a wall",
    "unclear": "Defect, type unclear",
    "check": "Please check",
}
COLOURS = {
    "crack": (220, 38, 38),
    "honeycombing": (13, 148, 136),
    "peeling": (234, 88, 12),
    "stain": (147, 51, 234),
    "spalling": (37, 99, 235),
    "algae": (22, 163, 74),
    "unclear": (202, 138, 4),
    "check": (250, 204, 21),
}
DISCLAIMER = (
    "Automated visual screening of the supplied images only. It is not a structural assessment, "
    "cannot see behind surfaces, and does not measure crack width. Every finding must be confirmed "
    'by an inspector. "No defect detected" applies only to what is visible in the image reviewed.'
)


class VideoError(Exception):
    """A problem with a video, worded so that it can be shown to the user as it is."""


def load_settings(section):
    """One section of config.json ({} if there is none). A broken file stops the program instead of being ignored."""
    path = ROOT / "config.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(section, {})
    except ValueError as ex:
        raise SystemExit(f"STOPPED: config.json has a mistake in it: {ex}") from ex


def load_cv2():
    """OpenCV, loaded only when a video is used, so that photos also work without it."""
    try:
        import cv2
    except ImportError as ex:
        raise VideoError(
            "Video needs OpenCV. In Terminal run:  venv/bin/uv pip install -p venv315 -r requirements.txt"
        ) from ex
    return cv2


def relative(path):
    """A path as text, without the project folder in front."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
