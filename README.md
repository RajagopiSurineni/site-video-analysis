# Site video analysis (proof of concept)

Checks photos and walkthrough videos of buildings for visible wall defects (cracks, honeycombing, peeling, stains, spalling, algae)
and writes a report for an inspector to review.

**This is a screening aid, not an inspection.** It cannot see behind surfaces, does not measure crack width, and gives
false alarms, mainly on patterned marble. Every finding must be confirmed by a person.

Everything runs on your own computer. Photos, videos, datasets, trained models and reports are not in this repository.

## Set up (Mac with an M-series chip)

```
python3 -m venv venv && venv/bin/pip install uv
venv/bin/uv venv --python 3.15.3 venv315
venv/bin/uv pip install -p venv315 -r requirements.txt
```

The trained models must be in `runs/dino_v7/best_model.pt` and `runs/v5/best_model.pt`. Ask the project owner for them, or
train them with the steps below.

## Use it

```
source venv315/bin/activate
python scripts/app.py          # then open http://127.0.0.1:8000
```

From the command line:

```
python scripts/predictor.py folder_with_photos
python scripts/video.py walkthrough.mp4 --rooms "0:00 Living room; 1:20 Kitchen" --title "Flat 302"
```

The model runs on the GPU only and stops if there is none.

## How it works

| File in `scripts/` | Job |
| --- | --- |
| `app.py`, `web/` | Upload page, reports, "Is this right?" |
| `predictor.py`, `arch.py` | Judges one photo: DINOv2 is the main model, ResNet18 (v5) shades small photos and can give a second opinion |
| `video.py`, `tracking.py` | Picks sharp frames and joins sightings of one defect into one finding |
| `report.py`, `video_report.py`, `templates/` | Write the reports |
| `common.py` | Names, colours and settings used everywhere |
| `train_bd3.py`, `compare_models.py` | Train a model; compare models on photos never used in training |
| `add_corrections.py` | Turns your answers to "Is this right?" into training data |
| `clean_bd3.py`, `add_*.py`, `get_*.py` | Built the training data, one step each (see the text at the top of each file) |

Settings are in `config.json`: `image_stage` for photos and models, `video_stage` for videos.

## Train

```
python scripts/add_convid.py         # builds data/v6 (needs data/v5 and the ConViD dataset in Downloads)
caffeinate -i python scripts/train_bd3.py --data data/v6 --arch dinov2_small --unfreeze 3 --lr 1e-3 --epochs 8 --balance --out runs/dino_v6
python scripts/add_corrections.py    # builds data/v7: adds your own photos and corrections
caffeinate -i python scripts/train_bd3.py --data data/v7 --arch dinov2_small --init runs/dino_v6/best_model.pt --unfreeze 3 --lr 3e-4 --epochs 4 --balance --out runs/dino_v7
caffeinate -i python scripts/compare_models.py --models runs/dino_v6/best_model.pt runs/dino_v7/best_model.pt
```

## Work on the code

```
venv/bin/uv pip install -p venv315 -r requirements-dev.txt
python -m pytest -m "not models"     # quick tests with a pretend model, no GPU needed
python -m pytest                     # also checks the real models
ruff check scripts tests             # code checker
ruff format scripts tests            # code layout
```

## Data credits

- ConViD, Concrete Visual Defect Dataset, https://data.mendeley.com/datasets/fx3rthfjhy, CC BY 4.0
- The other datasets are named in the scripts that use them

## Before any use outside the team

The licences of some training datasets are not verified, and some allow research use only. The trained models are for
internal use until that is cleared.
