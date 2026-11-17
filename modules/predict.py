import cv2 as cv
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Load trained YOLO Pose model
MODEL_PATH = Path(__file__).resolve().parent.parent / "best.pt"
model = YOLO(str(MODEL_PATH))

# Canonical palm-line names
CLASSES = ["fate", "head", "heart", "life"]

COLORS = {
    "fate": (255, 0, 0),
    "head": (0, 255, 0),
    "heart": (0, 0, 255),
    "life": (0, 255, 255),
}

CONF_THRESHOLD = 0.5
KEYPOINT_THRESHOLD = 0.5


def predict(image):

    if image is None:
        return False, "Invalid input image."

    annotated = image.copy()

    # Initialize every expected feature.
    # Missing model detections must not be treated
    # as proof that the physical feature is absent.
    features = {
        name: {
            "status": "not_detected_by_model",
            "confidence": None,
            "points": [],
            "visible_keypoints": 0
        }
        for name in CLASSES
    }

    results = model.predict(
        source=image,
        conf=CONF_THRESHOLD,
        verbose=False
    )

    for result in results:

        if result.keypoints is None or result.boxes is None:
            continue

        if result.keypoints.conf is None:
            continue

        keypoints = result.keypoints.xy.cpu().numpy()
        kp_conf = result.keypoints.conf.cpu().numpy()

        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        box_conf = result.boxes.conf.cpu().numpy()

        for i, points in enumerate(keypoints):

            if i >= len(class_ids):
                continue

            class_id = class_ids[i]

            # Use the trained model's actual class mapping.
            model_names = model.names
            class_name = (
                model_names[class_id]
                if isinstance(model_names, dict)
                else model_names[class_id]
            )

            class_name = str(class_name).lower()

            if class_name not in CLASSES:
                continue

            confidence_values = kp_conf[i]

            visible = confidence_values >= KEYPOINT_THRESHOLD

            visible_count = int(np.sum(visible))

            # Only use visible keypoints.
            detected_points = []

            for j, point in enumerate(points):

                x, y = map(int, point)

                if visible[j]:

                    detected_points.append({
                        "x": x,
                        "y": y,
                        "confidence": float(confidence_values[j])
                    })

                    cv.circle(
                        annotated,
                        (x, y),
                        4,
                        COLORS[class_name],
                        -1
                    )

            # Connect consecutive visible keypoints.
            for j in range(len(points) - 1):

                if visible[j] and visible[j + 1]:

                    x1, y1 = map(int, points[j])
                    x2, y2 = map(int, points[j + 1])

                    cv.line(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        COLORS[class_name],
                        3
                    )

            # Calculate mean confidence of visible keypoints.
            if visible_count > 0:
                mean_confidence = float(
                    np.mean(confidence_values[visible])
                )
            else:
                mean_confidence = 0.0

            # Determine detection status.
            if visible_count >= 2:
                status = "detected"
            elif visible_count == 1:
                status = "uncertain"
            else:
                status = "uncertain"

            # Keep the strongest candidate if duplicates exist.
            previous = features[class_name]

            previous_score = (
                previous["confidence"]
                if previous["confidence"] is not None
                else -1
            )

            if mean_confidence > previous_score:

                features[class_name] = {
                    "status": status,
                    "confidence": round(mean_confidence, 4),
                    "points": detected_points,
                    "visible_keypoints": visible_count,
                    "box_confidence": float(box_conf[i])
                }

            # Add class label to annotated image.
            if visible_count > 0:

                label_x, label_y = detected_points[0]["x"], detected_points[0]["y"]

                cv.putText(
                    annotated,
                    class_name.upper(),
                    (label_x, max(20, label_y - 12)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    COLORS[class_name],
                    2
                )

    return True, {
        "annotated": annotated,
        "features": features
    }
