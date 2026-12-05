"""HUZZ HUZZ HUZZ! Hand-Gesture Recognition Tracker.

Detects a raised hand / open palm (index and middle fingers raised above their
middle joints) using OpenCV and MediaPipe, displaying a bold green overlay and
printing to the console once per gesture raise.
"""

import sys
import cv2
import mediapipe as mp

# Optional sound alert: uncomment the line below to enable pygame audio playback
# import pygame


def is_huzz_gesture(hand_landmarks, hand_landmark_enum) -> bool:
    """Return True if both index and middle fingertips are above their PIP joints."""
    landmarks = hand_landmarks.landmark

    index_tip = landmarks[hand_landmark_enum.INDEX_FINGER_TIP]
    index_pip = landmarks[hand_landmark_enum.INDEX_FINGER_PIP]
    middle_tip = landmarks[hand_landmark_enum.MIDDLE_FINGER_TIP]
    middle_pip = landmarks[hand_landmark_enum.MIDDLE_FINGER_PIP]

    # In image coordinates, smaller y means higher on the frame.
    index_raised = index_tip.y < index_pip.y
    middle_raised = middle_tip.y < middle_pip.y

    return index_raised and middle_raised


def main() -> None:
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    # Optional sound alert setup (place huzz.mp3 in this directory and uncomment):
    # pygame.mixer.init()
    # huzz_sound = pygame.mixer.Sound("huzz.mp3")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open the default webcam.", file=sys.stderr)
        sys.exit(1)

    was_huzz_active = False

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam.", file=sys.stderr)
                break

            # Mirror flip horizontally for a natural webcam view.
            frame = cv2.flip(frame, 1)

            # MediaPipe expects RGB input.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            huzz_detected = False

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )
                    if is_huzz_gesture(hand_landmarks, mp_hands.HandLandmark):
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
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        # pygame.mixer.quit()


if __name__ == "__main__":
    main()
