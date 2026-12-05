# HUZZ HUZZ HUZZ! Hand-Gesture Tracker

A real-time Python hand-gesture recognition app powered by OpenCV and MediaPipe. Raise your hand (with your index and middle fingers raised above their middle joints) in front of your webcam to trigger a bold green **"HUZZ HUZZ HUZZ!"** overlay, a one-time console alert per raise, and an optional sound effect.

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

- Your webcam feed opens with a horizontal mirror flip and real-time MediaPipe hand landmarks.
- Raise your hand or show an open palm so that your **index** and **middle** fingertips are above their middle (PIP) joints to display **"HUZZ HUZZ HUZZ!"** on screen and print it once to the console.
- Lower your fingers and raise them again to trigger another alert.
- Press **`q`** in the video window to exit cleanly.

## Adding a Custom `huzz.mp3` Sound Alert

`huzz_tracker.py` includes ready-to-use `pygame` audio lines that are commented out by default:

1. Place your custom audio file named `huzz.mp3` in the `HUZZ HUZZ HUZZ` directory (alongside `huzz_tracker.py`).
2. Open `huzz_tracker.py` and uncomment the five `pygame` lines:
   - `import pygame`
   - `pygame.mixer.init()`
   - `huzz_sound = pygame.mixer.Sound("huzz.mp3")`
   - `huzz_sound.play()`
   - `pygame.mixer.quit()`
3. Run `python3 huzz_tracker.py` again. Each time you raise your hand into the gesture, `huzz.mp3` will play once.
