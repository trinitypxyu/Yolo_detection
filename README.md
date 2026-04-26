# YOLO Animal Detection (Mac Camera)

This project reads from your Mac camera, runs YOLO animal detection, and saves annotated output to an MP4 video file.

## Quick Start

Run from the project root:

```bash
cd /Users/ttrinityyu/Yolo_detection/Yolo_detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
python yolo.py --output animals_annotated.mp4
```

## Notes

- The first run may download `yolo11n.pt` automatically.
- Press `Ctrl+C` to stop recording.
- If camera access fails, allow Terminal/VS Code camera permissions in macOS Privacy settings first, and then rerun the program.
