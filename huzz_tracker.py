"""HUZZ HUZZ HUZZ! Signature Pose Tracker.

Detects the signature two-hand HUZZ pose (and its mirror) with natural,
relaxed angle tolerances:
- One open hand held upright (vertical)
- The other open hand held sideways (horizontal)

A single open palm, two upright palms, or two horizontal hands will NOT trigger it.
Displays a bold green "HUZZ HUZZ HUZZ!" overlay, prints to the console, and
plays huzz_huzz_huzz.mp3 (or huzz.mp3) once per pose trigger.
"""

import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import pygame

BASE_DIR = Path(__file__).resolve().parent
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
SOUND_CANDIDATES = (BASE_DIR / "huzz_huzz_huzz.mp3", BASE_DIR / "huzz.mp3")

# MediaPipe Hand Landmark indices
WRIST = 0
FINGER_PAIRS = (
    (8, 6),    # Index (tip, pip)
    (12, 10),  # Middle (tip, pip)
    (16, 14),  # Ring (tip, pip)
    (20, 18),  # Pinky (tip, pip)
)
MIDDLE_FINGER_TIP = 12


def ensure_model_downloaded() -> Path:
    """Download the official MediaPipe hand landmarker model on first run."""
    if not MODEL_PATH.exists():
        print(f"Downloading MediaPipe hand landmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")
    return MODEL_PATH


class SoundPlayer:
    """Plays MP3 via pygame.mixer.music with a macOS afplay fallback."""

    def __init__(self) -> None:
        self.sound_path = next((p for p in SOUND_CANDIDATES if p.exists()), None)
        self.use_pygame = False
        self.afplay_proc = None

        if self.sound_path is None:
            print(
                "Note: No sound file found. Place 'huzz_huzz_huzz.mp3' or 'huzz.mp3' "
                f"in {BASE_DIR} to enable audio alerts.",
                file=sys.stderr,
            )
            return

        try:
            pygame.mixer.init()
            pygame.mixer.music.load(str(self.sound_path))
            pygame.mixer.music.set_volume(1.0)
            self.use_pygame = True
            print(f"Loaded sound alert (pygame): {self.sound_path.name}")
        except pygame.error as exc:
            if shutil.which("afplay"):
                print(f"Loaded sound alert (macOS afplay): {self.sound_path.name}")
            else:
                print(f"Warning: Could not initialize audio ({exc})", file=sys.stderr)

    def play(self) -> None:
        if self.sound_path is None:
            return
        if self.use_pygame:
            pygame.mixer.music.stop()
            pygame.mixer.music.play()
        elif shutil.which("afplay"):
            if self.afplay_proc and self.afplay_proc.poll() is None:
                self.afplay_proc.terminate()
            self.afplay_proc = subprocess.Popen(["afplay", str(self.sound_path)])

    def close(self) -> None:
        if self.use_pygame and pygame.mixer.get_init():
            pygame.mixer.music.stop()
            pygame.mixer.quit()
        if self.afplay_proc and self.afplay_proc.poll() is None:
            self.afplay_proc.terminate()


def _dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def is_open_hand(hand_landmarks) -> bool:
    """Relaxed rotation-invariant check that the hand is open (not a tight fist)."""
    wrist = hand_landmarks[WRIST]
    extended = 0
    for tip_idx, pip_idx in FINGER_PAIRS:
        if _dist(wrist, hand_landmarks[tip_idx]) > _dist(wrist, hand_landmarks[pip_idx]) * 1.02:
            extended += 1
    return extended >= 2 or _dist(wrist, hand_landmarks[MIDDLE_FINGER_TIP]) > 0.08


def classify_hand_orientation(hand_landmarks) -> str:
    """Return 'vertical', 'horizontal', or 'other' with relaxed angle tolerances."""
    if not is_open_hand(hand_landmarks):
        return "other"

    wrist = hand_landmarks[WRIST]
    tip = hand_landmarks[MIDDLE_FINGER_TIP]
    dx = tip.x - wrist.x
    dy = tip.y - wrist.y  # negative means pointing up

    if dy < -0.04 and abs(dy) >= abs(dx) * 0.55:
        return "vertical"
    if abs(dx) > 0.04 and abs(dx) >= abs(dy) * 0.85:
        return "horizontal"
    return "other"


def is_huzz_pose(hands_landmarks) -> tuple[bool, list[str]]:
    """Detect the HUZZ pose or its mirror: 1 vertical open hand + 1 horizontal open hand."""
    orientations = [classify_hand_orientation(lm) for lm in hands_landmarks]
    if len(hands_landmarks) != 2:
        return False, orientations

    o0, o1 = orientations[0], orientations[1]
    match = (o0 == "vertical" and o1 == "horizontal") or (
        o1 == "vertical" and o0 == "horizontal"
    )
    return match, orientations


def main() -> None:
    model_path = ensure_model_downloaded()
    player = SoundPlayer()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open the default webcam.", file=sys.stderr)
        sys.exit(1)

    was_huzz_active = False
    miss_frames = 0
    last_timestamp_ms = -1

    landmarker = vision.HandLandmarker.create_from_options(options)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam.", file=sys.stderr)
                break

            # Mirror flip horizontally for a natural webcam view.
            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]

            # MediaPipe Tasks expects an SRGB mp.Image with strictly increasing timestamps.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            results = landmarker.detect_for_video(mp_image, timestamp_ms)
            hands_list = results.hand_landmarks or []
            raw_match, orientations = is_huzz_pose(hands_list)

            # Brief 4-frame grace window so landmark flickers don't cut off or double-fire.
            huzz_detected = raw_match
            if raw_match:
                miss_frames = 0
            elif was_huzz_active and miss_frames < 4:
                miss_frames += 1
                huzz_detected = True

            for idx, hand_landmarks in enumerate(hands_list):
                vision.drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    vision.drawing_styles.get_default_hand_landmarks_style(),
                    vision.drawing_styles.get_default_hand_connections_style(),
                )

                wrist = hand_landmarks[WRIST]
                label_x = max(10, min(frame_w - 160, int(wrist.x * frame_w) - 30))
                label_y = max(30, min(frame_h - 10, int(wrist.y * frame_h) + 30))
                role = orientations[idx].upper()
                cv2.putText(
                    frame,
                    role,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if huzz_detected else (200, 200, 200),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                f"Hands: {len(hands_list)}/2 | Pose: {'HUZZ!' if huzz_detected else '1 Vertical + 1 Horizontal'}",
                (20, frame_h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if huzz_detected else (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if huzz_detected:
                cv2.putText(
                    frame,
                    "HUZZ HUZZ HUZZ!",
                    (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.6,
                    (0, 255, 0),
                    4,
                    cv2.LINE_AA,
                )

                # Trigger once per pose hold (reset when pose is released).
                if not was_huzz_active:
                    print("HUZZ HUZZ HUZZ!", flush=True)
                    player.play()

            was_huzz_active = huzz_detected

            cv2.imshow("HUZZ HUZZ HUZZ! Pose Tracker", frame)

            # Exit cleanly when 'q' is pressed.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()
        player.close()


if __name__ == "__main__":
    main()
