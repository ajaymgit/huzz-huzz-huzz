"""HUZZ HUZZ HUZZ! Two-Hand Gesture Recognition Tracker.

Tracks up to two hands simultaneously using OpenCV and MediaPipe Tasks
(HandLandmarker). Triggers a bold green "HUZZ HUZZ HUZZ!" overlay, a console
print, and pygame audio playback (huzz_huzz_huzz.mp3 or huzz.mp3) whenever a
hand raises its index and middle fingers above their middle joints.
"""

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
INDEX_FINGER_PIP = 6
INDEX_FINGER_TIP = 8
MIDDLE_FINGER_PIP = 10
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


def is_huzz_gesture(hand_landmarks) -> bool:
    """Return True if both index and middle fingertips are above their PIP joints."""
    index_tip = hand_landmarks[INDEX_FINGER_TIP]
    index_pip = hand_landmarks[INDEX_FINGER_PIP]
    middle_tip = hand_landmarks[MIDDLE_FINGER_TIP]
    middle_pip = hand_landmarks[MIDDLE_FINGER_PIP]

    # In image coordinates, smaller y means higher on the frame.
    index_raised = index_tip.y < index_pip.y
    middle_raised = middle_tip.y < middle_pip.y

    return index_raised and middle_raised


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

    prev_raised_hands_count = 0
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

            total_hands = len(results.hand_landmarks) if results.hand_landmarks else 0
            raised_hands_count = 0

            if results.hand_landmarks:
                for idx, hand_landmarks in enumerate(results.hand_landmarks):
                    vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style(),
                    )

                    raised = is_huzz_gesture(hand_landmarks)
                    if raised:
                        raised_hands_count += 1

                    # Label each tracked hand near its wrist.
                    hand_label = f"Hand {idx + 1}"
                    if results.handedness and idx < len(results.handedness) and results.handedness[idx]:
                        hand_label = results.handedness[idx][0].category_name
                    wrist = hand_landmarks[0]
                    label_x = max(10, min(frame_w - 150, int(wrist.x * frame_w) - 30))
                    label_y = max(30, min(frame_h - 10, int(wrist.y * frame_h) + 30))
                    cv2.putText(
                        frame,
                        f"{hand_label}: {'HUZZ' if raised else 'Ready'}",
                        (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0) if raised else (200, 200, 200),
                        2,
                        cv2.LINE_AA,
                    )

            # Status bar showing live two-hand tracking count.
            cv2.putText(
                frame,
                f"Hands tracked: {total_hands}/2 | Raised: {raised_hands_count}/2",
                (20, frame_h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if raised_hands_count > 0:
                overlay_text = (
                    "HUZZ HUZZ HUZZ! (2 HANDS)"
                    if raised_hands_count == 2
                    else "HUZZ HUZZ HUZZ!"
                )
                cv2.putText(
                    frame,
                    overlay_text,
                    (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.4 if raised_hands_count == 2 else 1.6,
                    (0, 255, 0),
                    4,
                    cv2.LINE_AA,
                )

                # Trigger once each time a new hand is raised (hand 1 or hand 2).
                if raised_hands_count > prev_raised_hands_count:
                    print(overlay_text, flush=True)
                    if huzz_sound is not None:
                        huzz_sound.stop()
                        huzz_sound.play()

            prev_raised_hands_count = raised_hands_count

            cv2.imshow("HUZZ HUZZ HUZZ! Two-Hand Gesture Tracker", frame)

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
