import base64
import os
import tempfile

import cv2 as cv
import numpy as np

from flask import Flask, jsonify, request, send_from_directory
from llm.src.report_generator import ReportGenerator
from modules.main_pipeline import main_pipeline

app = Flask(__name__, static_folder="static")
report_generator = None

def to_data_uri(img):
    """Convert an OpenCV image array into a Base64 image URI."""

    if img is None or not isinstance(img, np.ndarray):
        return None

    if img.dtype != np.uint8:
        if img.size > 0 and img.max() <= 1:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)

    ok, buf = cv.imencode(".png", img)

    if not ok:
        return None

    encoded = base64.b64encode(buf).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


def make_json_safe(obj):
    """Convert NumPy values into JSON-compatible values."""

    if isinstance(obj, dict):
        return {
            key: make_json_safe(value)
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [
            make_json_safe(value)
            for value in obj
        ]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.generic):
        return obj.item()

    return obj

@app.get("/")
def index():
    return send_from_directory(
        app.root_path,
        "palm-lab.html"
    )

# palm feature detection api
@app.post("/modules/main_pipeline")
def detect():
    left = request.files.get("left")
    right = request.files.get("right")

    if not left or not right:
        return jsonify(
            success=False,
            error="Both images are required."
        ), 400

    with tempfile.TemporaryDirectory() as d:

        lp = os.path.join(d, "left_palm.jpg")
        rp = os.path.join(d, "right_palm.jpg")

        left.save(lp)
        right.save(rp)

        val, results = main_pipeline(lp, rp)

    if not val:
        return jsonify(
            success=False,
            error=make_json_safe(results)
        ), 400

    # Retrieve preprocessing results
    preprocessing_results = {
        stage: {
            "left": to_data_uri(images[0]),
            "right": to_data_uri(images[1])
        }
        for stage, images in results["preprocessing"].items()
    }

    # Retrieve feature results
    features = results["features"]

    annotated_images = {
        "left": to_data_uri(features["left_annotated"]),
        "right": to_data_uri(features["right_annotated"])
    }

    # Original YOLO predictions
    palm_features = {
        "left_palm": features["left_features"],
        "right_palm": features["right_features"]
    }

    # Calculated geometric characteristics
    palm_analysis = {
        "left_palm": features["left_analysis"],
        "right_palm": features["right_analysis"]
    }
    # Generate AI palm reading report
    global report_generator
    palm_report = None
    report_error = None
    try:
        if report_generator is None:
            report_generator = ReportGenerator()

        palm_report = report_generator.generate_report(
            features["left_analysis"],
            features["right_analysis"]
        )

    except Exception as e:
        palm_report = None
        report_error = str(e)

    return jsonify(
        success=True,
        preprocessing=preprocessing_results,
        annotated_images=annotated_images,
        palm_features=make_json_safe(palm_features),
        palm_analysis=make_json_safe(palm_analysis),
        palm_report=palm_report,
        report_error=report_error if palm_report is None else None
    )


if __name__ == "__main__":
    app.run(debug=True,use_reloader=False)