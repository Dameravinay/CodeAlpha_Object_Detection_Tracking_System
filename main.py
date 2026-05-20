import cv2
import numpy as np
from ultralytics import YOLO
from sort.sort import *

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Load COCO class names
with open("coco.txt", "r") as f:
    classNames = f.read().splitlines()

# Initialize SORT tracker
tracker = Sort(
    max_age=20,
    min_hits=3,
    iou_threshold=0.3
)

# ==================================
# Select Input Source
# ==================================

print("===================================")
print(" Object Detection and Tracking ")
print("===================================")
print("1. Webcam")
print("2. Video File")

choice = input("Enter your choice (1 or 2): ")

# Webcam Input
if choice == "1":

    cap = cv2.VideoCapture(0)

# Video File Input
elif choice == "2":

    # Default test video path
    video_path = "videos/test.mp4"

    cap = cv2.VideoCapture(video_path)

    # Check video opened or not
    if not cap.isOpened():
        print("Error: Unable to open video file.")
        print("Check:")
        print("1. videos folder exists")
        print("2. test.mp4 is inside videos folder")
        print("3. Video file name is correct")
        exit()

else:
    print("Invalid Choice")
    exit()

# ==================================
# Main Loop
# ==================================

while True:

    success, frame = cap.read()

    # Stop if video ends
    if not success:
        print("Video ended.")
        break

    # Resize frame for better performance
    frame = cv2.resize(frame, (1020, 600))

    # YOLO Detection
    results = model(frame, stream=True)

    detections = np.empty((0, 5))

    for r in results:

        boxes = r.boxes

        for box in boxes:

            # Bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0]

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            # Confidence score
            confidence = float(box.conf[0])

            # Class ID
            cls = int(box.cls[0])

            # Object name
            class_name = classNames[cls]

            # Detect objects with confidence > 50%
            if confidence > 0.5:

                currentArray = np.array(
                    [x1, y1, x2, y2, confidence]
                )

                detections = np.vstack(
                    (detections, currentArray)
                )

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 255),
                    2
                )

                # Display class name
                cv2.putText(
                    frame,
                    f"{class_name}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # ==================================
    # Object Tracking
    # ==================================

    resultsTracker = tracker.update(detections)

    for result in resultsTracker:

        x1, y1, x2, y2, track_id = result

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)
        track_id = int(track_id)

        # Display Tracking ID
        cv2.putText(
            frame,
            f"Tracking ID: {track_id}",
            (x1, y2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    # ==================================
    # Show Output
    # ==================================

    cv2.imshow(
        "Object Detection and Tracking",
        frame
    )

    # Press Q to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==================================
# Release Resources
# ==================================

cap.release()
cv2.destroyAllWindows()