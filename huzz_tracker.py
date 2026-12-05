"""HUZZ HUZZ HUZZ! Signature Pose Tracker.

Detects the signature two-hand HUZZ pose (and its mirror):
- One flat/open hand held upright (vertical, fingers pointing up)
- The other flat/open hand held flat/horizontally, pointing toward the upright hand

A single open palm, two upright palms, or two horizontal hands will NOT trigger it.
Displays a bold green "HUZZ HUZZ HUZZ!" overlay, prints to the console, and
plays huzz_huzz_huzz.mp3 (or huzz.mp3) once per pose trigger.
"""

import math
from pathlib import Path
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


def load_huzz_sound():
    """Initialize pygame mixer and load huzz_huzz_huzz.mp3 or huzz.mp3 if present."""
    sound_path = next((p for p in SOUND_CANDIDATES if p.exists()), None)
    if sound_path is None:
        print(
            "Note: No sound file found. Place 'huzz_huzz_huzz.mp3' or 'huzz.mp3' "
            f"in {BASE_DIR} to enable audio alerts.",
            file=sys.stderr,
        )
        return None

    try:
        pygame.mixer.init()
        sound = pygame.mixer.Sound(str(sound_path))
        print(f"Loaded sound alert: {sound_path.name}")
        return sound
    except pygame.error as exc:
        print(f"Warning: Could not load audio file {sound_path.name}: {exc}", file=sys.stderr)
        return None


def _dist(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def is_open_hand(hand_landmarks) -> bool:
    """Rotation-invariant check that at least 3 of 4 fingers are extended."""
    wrist = hand_landmarks[WRIST]
    extended = 0
    for tip_idx, pip_idx in FINGER_PAIRS:
        if _dist(wrist, hand_landmarks[tip_idx]) > _dist(wrist, hand_landmarks[pip_idx]) * 1.15:
            extended += 1
    return extended >= 3


def classify_hand_orientation(hand_landmarks) -> str:
    """Return 'vertical', 'horizontal', or 'other' for an open hand."""
    if not is_open_hand(hand_landmarks):
        return "other"

    wrist = hand_landmarks[WRIST]
    tip = hand_landmarks[MIDDLE_FINGER_TIP]
    dx = tip.x - wrist.x
    dy = tip.y - wrist.y  # negative means pointing up

    if dy < -0.06 and abs(dy) > abs(dx) * 0.8:
        return "vertical"
    if abs(dx) > 0.06 and abs(dx) > abs(dy) * 1.25:
        return "horizontal"
    return "other"


def points_toward(horiz_hand, vert_hand) -> bool:
    """Return True if the horizontal hand points toward the vertical hand."""
    h_wrist = horiz_hand[WRIST]
    h_tip = horiz_hand[MIDDLE_FINGER_TIP]
    v_wrist = vert_hand[WRIST]

    horiz_dx = h_tip.x - h_wrist.x
    rel_x = v_wrist.x - h_wrist.x
    return (horiz_dx * rel_x) > 0


def is_huzz_pose(hands_landmarks) -> tuple[bool, list[str]]:
    """Detect the HUZZ pose or its mirror: 1 vertical open hand + 1 horizontal hand pointing at it."""
    orientations = [classify_hand_orientation(lm) for lm in hands_landmarks]
    if len(hands_landmarks) != 2:
        return False, orientations

    h0, h1 = hands_landmarks[0], hands_landmarks[1]
    o0, o1 = orientations[0], orientations[1]

    if o0 == "vertical" and o1 == "horizontal" and points_toward(h1, h0):
        return True, orientations
    if o1 == "vertical" and o0 == "horizontal" and points_toward(h0, h1):
        return True, orientations

    return False, orientations


def main() -> None:
    model_path = ensure_model_downloaded()
    huzz_sound = load_huzz_sound()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open the default webcam.", file=sys.stderr)
        sys.exit(1)

    was_huzz_active = False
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
            huzz_detected, orientations = is_huzz_pose(hands_list)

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
                    if huzz_sound is not None:
                        huzz_sound.stop()
                        huzz_sound.play()

            was_huzz_active = huzz_detected

            cv2.imshow("HUZZ HUZZ HUZZ! Pose Tracker", frame)

            # Exit cleanly when 'q' is pressed.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()
        if pygame.mixer.get_init():
            pygame.mixer.quit()


if __name__ == "__main__":
    main()
