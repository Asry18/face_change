
import cv2
import mediapipe as mp
import numpy as np

from scipy.spatial.transform import Rotation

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

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(frame_index * 1000 / fps)

    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if result.facial_transformation_matrixes:

        # Get 4x4 transformation matrix
        matrix = np.array(
            result.facial_transformation_matrixes[0]
        )

        # Extract rotation component
        rotation_matrix = matrix[:3, :3]

        # Convert rotation matrix into Euler angles
        rotation = Rotation.from_matrix(rotation_matrix)

        # Extract yaw, pitch and roll
        angles = rotation.as_euler("xyz", degrees=True)

        roll, pitch, yaw = angles

        print(f"\nFrame: {frame_index}")
        print(f"Roll:  {roll:.2f} degrees")
        print(f"Pitch: {pitch:.2f} degrees")
        print(f"Yaw:   {yaw:.2f} degrees")

    frame_index += 1

cap.release()
detector.close()

print("\nHead pose analysis completed!")
