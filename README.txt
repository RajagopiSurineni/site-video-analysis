Video defect analysis POC: working folder

Layout
  scripts/            clean_bd3.py, train_bd3.py
  data/bd3_original/  raw BD3 'train' folder (from Kaggle, not committed)
  data/bd3_clean/     output of clean_bd3.py (train / val / test)
  data/ziya_test_set/ 51-image second set, visual check only
  data/own_videos/    your handheld walkthrough videos (never leave this machine)
  runs/               training results (best_model.pt, test_report.txt, confusion_matrix.csv)
  findings/           stage 2 output (frames, tiles, candidate findings)
  reports/            stage 3 output (PDF reports)
  logs/               run logs
  venv/               Python environment

Git ignore: see .gitignore. Datasets, videos, models and reports are not committed.
Config: config.json holds the paths and default settings.
Licences for BD3 and the ziya set are unverified. Check before any client use.

Image upload page (stage 1b)
  pip install flask                  (once)
  python scripts/app.py              then open http://127.0.0.1:8000
  Each analysis is saved to reports/<date-time>_<title>/ : report.html, results.csv, results.json, images/
  Command line, for a whole folder:  python scripts/predictor.py data/ziya_test_set
  Settings: config.json -> image_stage (threshold, tiling)

Walkthrough videos (stage 2)
  venv/bin/uv pip install -p venv315 -r requirements.txt     (once: adds OpenCV)
  python scripts/app.py              then open http://127.0.0.1:8000 and choose the Video tab
  Command line:  python scripts/video.py data/own_videos/walk.mp4 --rooms "0:00 Living room; 1:20 Kitchen" --title "Flat 302"
  Settings: config.json -> video_stage (frames_per_second, min_frames, max_speed, max_minutes)
  Models: runs/dino (main) and runs/v5 (second opinion), set in config.json -> image_stage
