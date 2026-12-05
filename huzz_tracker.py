"""HUZZ HUZZ HUZZ! Hand-Gesture Recognition Tracker.

Detects a raised hand / open palm (index and middle fingers raised above their
middle joints) using OpenCV and MediaPipe Tasks (HandLandmarker), displaying a
bold green overlay and printing to the console once per gesture raise.
"""

from pathlib import Path
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# Optional sound alert: uncomment the line below to enable pygame audio playback
# import pygame

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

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

    # Optional sound alert setup (place huzz.mp3 in this directory and uncomment):
    # pygame.mixer.init()
    # huzz_sound = pygame.mixer.Sound("huzz.mp3")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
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

            # MediaPipe Tasks expects an SRGB mp.Image with strictly increasing timestamps.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            huzz_detected = False

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style(),
                    )
                    if is_huzz_gesture(hand_landmarks):
                        huzz_detected = True

            if huzz_detected:
                # Display bold green "HUZZ HUZZ HUZZ!" overlay on the video feed.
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

                # Print to the console (and optionally play sound) once per gesture raise.
                if not was_huzz_active:
                    print("HUZZ HUZZ HUZZ!", flush=True)
                    # huzz_sound.play()

            was_huzz_active = huzz_detected

            cv2.imshow("HUZZ HUZZ HUZZ! Hand Gesture Tracker", frame)

            # Exit cleanly when 'q' is pressed.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()
        # pygame.mixer.quit()


if __name__ == "__main__":
    main()
