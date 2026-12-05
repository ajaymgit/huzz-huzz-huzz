# HUZZ HUZZ HUZZ! Two-Hand Gesture Tracker

A real-time Python two-hand gesture recognition app powered by OpenCV, MediaPipe Tasks (`HandLandmarker`), and Pygame. Raise one or both hands (with your index and middle fingers raised above their middle joints) in front of your webcam to trigger a bold green **"HUZZ HUZZ HUZZ!"** overlay, a console alert, and automatic MP3 sound playback.

## Prerequisites

- Python 3.9–3.12
- A working webcam

## Installation

1. Open a terminal in the `HUZZ HUZZ HUZZ` directory:
   ```bash
   cd "Desktop/HUZZ HUZZ HUZZ"
   ```

2. (Recommended) Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the tracker:
```bash
python3 huzz_tracker.py
```

- On first run, the script automatically downloads the official MediaPipe `hand_landmarker.task` model.
- Tracks **both hands** simultaneously with real-time landmarks, per-hand labels, and a live `Hands tracked: X/2` counter.
- Raise your **index** and **middle** fingertips above their middle (PIP) joints on one or both hands to display **"HUZZ HUZZ HUZZ!"** (or **"HUZZ HUZZ HUZZ! (2 HANDS)"**), print to the console, and play your sound clip once per raise.
- Press **`q`** in the video window to exit cleanly.

## Custom Sound Alert (`huzz_huzz_huzz.mp3` or `huzz.mp3`)

Audio playback is enabled automatically:

1. Place `huzz_huzz_huzz.mp3` (or `huzz.mp3`) in the `HUZZ HUZZ HUZZ` directory alongside `huzz_tracker.py`.
2. Run `python3 huzz_tracker.py`—the clip will automatically load and play each time you raise a hand into the gesture.
