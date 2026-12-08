
import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load MediaPipe model
model_path = "models/face_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True
)

detector = vision.FaceLandmarker.create_from_options(options)

# Open input video
cap = cv2.VideoCapture("input/sample.mp4")

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

frame_index = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    height, width = frame.shape[:2]

    # Convert frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(frame_index * 1000 / fps)

    # Analyze face
    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if result.face_landmarks:

        # Get facial expression scores
        if result.face_blendshapes:

            blendshapes = result.face_blendshapes[0]

            print("\nFrame:", frame_index)

            for category in blendshapes:

                if category.score > 0.5:

                    print(
                        category.category_name,
                        round(category.score, 3)
                    )

        # Get facial transformation matrix
        if result.facial_transformation_matrixes:

            matrix = np.array(
                result.facial_transformation_matrixes[0]
            )

            print("\nFacial transformation matrix:")
            print(matrix)

    frame_index += 1

    if frame_index % 30 == 0:
        print(f"Analyzed {frame_index} frames")

cap.release()
detector.close()

print("\nExpression analysis completed!")
