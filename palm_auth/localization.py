import cv2 as cv
import numpy as np
import mediapipe as mp
# hand detection and landmark detection(left or right, detect 21 land marks and there coordinates)
mp_hands = mp.solutions.hands
# drawing landmarks and connections on the image
mp_drawing = mp.solutions.drawing_utils
# controls the appearence of the drawn landmarks
mp_styles = mp.solutions.drawing_styles


def localize(image):
    # 1. Validate input image
    if image is None:
        raise ValueError("Invalid image")

    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image")

    height, width = image.shape[:2]

    # 2. Convert BGR to RGB
    rgb_image = cv.cvtColor(image,cv.COLOR_BGR2RGB)

    # Store results
    palm_rois = []
    annotated = image.copy()

    # 3. Initialize MediaPipe Hands object and allow only two hands and set the min conf to 50%
    with mp_hands.Hands(static_image_mode=True,max_num_hands=2,min_detection_confidence=0.5
    ) as hands:

        # Detect hand landmarks
        results = hands.process(rgb_image)

        if not results.multi_hand_landmarks:
            raise ValueError("No hand detected")
        # multi_hand_landmarks contains the 21 landmarks of the hands given

        # 4. Process each detected hand
        for idx, hand_landmarks in enumerate(
            results.multi_hand_landmarks
        ):
            handedness = results.multi_handedness[idx]
            hand_label = handedness.classification[0].label
            hand_confidence = handedness.classification[0].score

            # Correct handedness for normal, unmirrored images(this is cause mediapipe uses mirrored images so our ones detectted wrong)
            if hand_label == "Left":
                hand_label = "Right"
            else:
                hand_label = "Left"
            # Get normalized landmark coordinates
            normalized_landmarks = [
                {
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z
                }
                for landmark in hand_landmarks.landmark
            ]
            # Draw all 21 hand landmarks
            mp_drawing.draw_landmarks(annotated,hand_landmarks,mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )

            # 5. Convert normalized landmarks to pixel coordinates
            points = np.array([
                [
                    int(hand_landmarks.landmark[i].x * width),
                    int(hand_landmarks.landmark[i].y * height)
                ]
                for i in range(21)
            ], dtype=np.int32)

            # Keep coordinates inside image boundaries
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)

            points[:, 1] = np.clip(points[:, 1], 0, height - 1)

            # 6. Select palm landmarks
            # 0 = Wrist
            # 1 = Thumb CMC
            # 2 = Thumb MCP
            # 5 = Index MCP
            # 9 = Middle MCP
            # 13 = Ring MCP
            # 17 = Pinky MCP
            # we are using only 7 landmarks cause we are only doing palm based detection so we dont need the whole 21 landmarks
            palm_indices = [0, 1, 2, 5, 9, 13, 17]

            palm_points = points[palm_indices]

            # Draw selected palm landmarks
            for point in palm_points:
                cv.circle(annotated,tuple(point),5,(0, 255, 0),-1)

            # 7. Estimate palm boundary using convex hull
            hull = cv.convexHull(palm_points)

            cv.polylines(annotated,[hull],True,(255, 0, 0),2)

            # 8. Calculate palm bounding rectangle
            x, y, w, h = cv.boundingRect(hull)

            # Add padding around palm
            padding = int(max(w, h) * 0.10)

            x1 = max(0, x - padding)
            y1 = max(0, y - padding)

            x2 = min(width, x + w + padding)
            y2 = min(height, y + h + padding)

            # 9. Extract original palm ROI
            roi = image[y1:y2, x1:x2].copy()

            if roi.size == 0:
                continue

            # 10. Create palm segmentation mask
            mask = np.zeros((height, width),dtype=np.uint8)

            cv.fillConvexPoly(mask,hull,255)

            # Extract ROI mask
            roi_mask = mask[y1:y2, x1:x2]

            # Apply mask to palm ROI
            segmented_roi = cv.bitwise_and(roi,roi,mask=roi_mask)

            # 11. Estimate palm orientation
            # Direction: Wrist -> Middle MCP

            wrist = points[0].astype(np.float32)

            middle_mcp = points[9].astype(np.float32)

            direction = middle_mcp - wrist

            angle = np.degrees(
                np.arctan2(
                    direction[1],
                    direction[0]
                )
            )

            # Calculate rotation angle
            # Align wrist-to-middle-MCP direction vertically upwards
            rotation_angle = angle + 90

            # 12. Calculate expanded rotation canvas
            roi_height, roi_width = segmented_roi.shape[:2]

            center = (roi_width / 2,roi_height / 2)

            rotation_matrix = cv.getRotationMatrix2D(center,rotation_angle,1.0)

            cos = abs(rotation_matrix[0, 0])
            sin = abs(rotation_matrix[0, 1])

            new_width = int(roi_height * sin + roi_width * cos)

            new_height = int(roi_height * cos + roi_width * sin)

            # Adjust translation to keep the entire ROI
            rotation_matrix[0, 2] += (new_width / 2 - center[0])

            rotation_matrix[1, 2] += (new_height / 2 - center[1])

            # 13. Rotate segmented palm ROI
            aligned_roi = cv.warpAffine(
                segmented_roi,
                rotation_matrix,
                (new_width, new_height),
                flags=cv.INTER_LINEAR,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=(0, 0, 0)
            )

            # Rotate mask as well
            aligned_mask = cv.warpAffine(
                roi_mask,
                rotation_matrix,
                (new_width, new_height),
                flags=cv.INTER_NEAREST,
                borderMode=cv.BORDER_CONSTANT,
                borderValue=0
            )

            # 14. Draw bounding rectangle
            cv.rectangle(annotated,(x1, y1),(x2, y2),(0, 255, 255),2)

            # 15. Store all outputs
            palm_rois.append({

                # Hand identification
                "hand_label": hand_label,
                "hand_confidence": float(hand_confidence),

                # Landmark information
                "landmarks": points.tolist(),
                "normalized_landmarks": normalized_landmarks,
                "palm_landmarks": palm_points.tolist(),

                # Palm localization
                "roi": roi,
                "segmented_roi": segmented_roi,
                "aligned_roi": aligned_roi,

                # Masks
                "roi_mask": roi_mask,
                "aligned_mask": aligned_mask,

                # Geometry
                "hull": hull.tolist(),
                "bounding_box": [x1, y1, x2, y2],

                # Orientation
                "orientation_angle": float(angle),
                "rotation_angle": float(rotation_angle)
            })

    return annotated, palm_rois
