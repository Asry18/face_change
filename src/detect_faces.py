
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Model location
model_path = "models/face_landmarker.task"

# Configure the model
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

# Initialize face detector
detector = vision.FaceLandmarker.create_from_options(options)

# Read input video
cap = cv2.VideoCapture("input/sample.mp4")

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video
writer = cv2.VideoWriter(
    "output/detected_faces.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video")

frame_index = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = int(frame_index * 1000 / fps)

    # Detect facial landmarks
    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if result.face_landmarks:

        for face in result.face_landmarks:

            xs = [int(p.x * width) for p in face]
            ys = [int(p.y * height) for p in face]

            x_min = max(0, min(xs))
            x_max = min(width - 1, max(xs))

            y_min = max(0, min(ys))
            y_max = min(height - 1, max(ys))

            # Draw face bounding box
            cv2.rectangle(
                frame,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2
            )

            # Draw facial landmarks
            for point in face:

                x = int(point.x * width)
                y = int(point.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 0, 255),
                    -1
                )

    writer.write(frame)

    frame_index += 1

    if frame_index % 30 == 0:
        print(f"Processed {frame_index} frames")

cap.release()
writer.release()
detector.close()

print("Processing completed!")
print("Output: output/detected_faces.mp4")
