import numpy as np

def calculate_distance(point1, point2):
    """calculate Euclidean distance between two points."""
    return float(np.linalg.norm(
        np.array(point2, dtype=float) -
        np.array(point1, dtype=float)
    ))


def analyse_line(feature_data, palm_width, palm_height):
    """
    analyse the geometric characteristics of one palm line.

    feature_data: YOLO output for one line.
    palm_width: Width of the palm image/region.
    palm_height: Height of the palm image/region.
    """

    status = feature_data.get("status", "not_detected_by_model")
    points = feature_data.get("points", [])

    result = {
        "status": status,
        "confidence": feature_data.get("confidence"),
        "visible_keypoints": feature_data.get("visible_keypoints", 0),
        "length_pixels": None,
        "normalised_length": None,
        "curvature_degrees": None,
        "straightness": None,
        "starting_position": None,
        "ending_position": None
    }

    # Do not calculate measurements for uncertain or missing lines.
    if status != "detected" or len(points) < 2:
        return result

    if palm_width <= 0 or palm_height <= 0:
        raise ValueError("Palm dimensions must be positive.")

    coordinates = np.array(
        [[point["x"], point["y"]] for point in points],
        dtype=float
    )

    # calculate total line length.
    distances = np.linalg.norm(
        np.diff(coordinates, axis=0),
        axis=1
    )

    total_length = float(np.sum(distances))

    # calculate normalised length.
    normalised_length = total_length / palm_width

    # calculate straightness.
    endpoint_distance = calculate_distance(
        coordinates[0],
        coordinates[-1]
    )

    straightness = (
        endpoint_distance / total_length
        if total_length > 0 else None
    )

    # calculate cumulative direction change.
    curvature = 0.0

    if len(coordinates) >= 3:

        directions = np.diff(coordinates, axis=0)

        for i in range(len(directions) - 1):

            vector1 = directions[i]
            vector2 = directions[i + 1]

            norm1 = np.linalg.norm(vector1)
            norm2 = np.linalg.norm(vector2)

            if norm1 == 0 or norm2 == 0:
                continue

            cosine = np.dot(vector1, vector2) / (norm1 * norm2)
            cosine = np.clip(cosine, -1.0, 1.0)

            angle = np.degrees(np.arccos(cosine))
            curvature += angle

    # calculate normalised starting position.
    start_x, start_y = coordinates[0]

    starting_position = {
        "x": round(float(start_x / palm_width), 4),
        "y": round(float(start_y / palm_height), 4)
    }

    # calculate normalised ending position.
    end_x, end_y = coordinates[-1]

    ending_position = {
        "x": round(float(end_x / palm_width), 4),
        "y": round(float(end_y / palm_height), 4)
    }

    result.update({
        "length_pixels": round(total_length, 2),
        "normalised_length": round(normalised_length, 4),
        "curvature_degrees": round(curvature, 2),
        "straightness": round(
            float(straightness), 4
        ) if straightness is not None else None,
        "starting_position": starting_position,
        "ending_position": ending_position
    })

    return result


def palm_feature_analysis(features, palm_width, palm_height):
    """
    analyse all detected palm lines from YOLO output.
    """

    analysed_features = {}

    for line_name, feature_data in features.items():

        analysed_features[line_name] = analyse_line(
            feature_data,
            palm_width,
            palm_height
        )

    return analysed_features
