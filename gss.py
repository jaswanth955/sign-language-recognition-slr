import cv2
import numpy as np
import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def frame_to_skeleton(frame, size=256):
    blank = np.zeros((size, size, 3), dtype=np.uint8)

    with mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as holistic:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = holistic.process(rgb)

        if result.pose_landmarks:
            mp_drawing.draw_landmarks(
                blank,
                result.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS
            )

        if result.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                blank,
                result.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

        if result.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                blank,
                result.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS
            )

    gray = cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY)
    return gray


def get_skeleton_sequence(frames, size=256):
    skeletons = []
    for frame in frames:
        skeletons.append(frame_to_skeleton(frame, size))
    return skeletons