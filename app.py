import base64
import os
import tempfile
import cv2 as cv
import uuid
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from llm.src.report_generator import ReportGenerator
from llm.src.chatbot import PalmChatbot
from modules.main_pipeline import main_pipeline


app = Flask(__name__, static_folder="static")

report_generator = None

# Store chatbot instances separately for each session
chatbot_sessions = {}


def get_report_generator():
    global report_generator

    if report_generator is None:
        report_generator = ReportGenerator()

    return report_generator


def to_data_uri(img):
    """Convert an OpenCV image into a Base64 URI."""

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

    preprocessing_results = {
        stage: {
            "left": to_data_uri(images[0]),
            "right": to_data_uri(images[1])
        }
        for stage, images in results["preprocessing"].items()
    }

    features = results["features"]

    annotated_images = {
        "left": to_data_uri(features["left_annotated"]),
        "right": to_data_uri(features["right_annotated"])
    }

    palm_features = {
        "left_palm": features["left_features"],
        "right_palm": features["right_features"]
    }

    palm_analysis = {
        "left_palm": features["left_analysis"],
        "right_palm": features["right_analysis"]
    }

    # Initialize the existing RAG system
    try:
        generator = get_report_generator()

        # Create a chatbot for this user's palm analysis
        session_id = str(uuid.uuid4())

        chatbot = PalmChatbot(
            generator.rag,
            features["left_analysis"],
            features["right_analysis"]
        )

        chatbot_sessions[session_id] = chatbot

    except Exception as e:
        app.logger.exception("Chatbot initialization failed")

        return jsonify(
            success=False,
            error="Unable to initialize the palm chatbot."
        ), 500

    return jsonify(
        success=True,
        preprocessing=preprocessing_results,
        annotated_images=annotated_images,
        palm_features=make_json_safe(palm_features),
        palm_analysis=make_json_safe(palm_analysis),
        session_id=session_id,
        report_pending=True
    )

@app.post("/modules/report_generator")
def generate_palm_report():

    data = request.get_json(silent=True)

    if not data:
        return jsonify(
            success=False,
            message="No palm analysis data received."
        ), 400

    palm_analysis = data.get("palm_analysis", {})

    left_analysis = (
        data.get("left_analysis")
        or palm_analysis.get("left_palm")
        or palm_analysis.get("left")
    )

    right_analysis = (
        data.get("right_analysis")
        or palm_analysis.get("right_palm")
        or palm_analysis.get("right")
    )

    if left_analysis is None or right_analysis is None:
        return jsonify(
            success=False,
            message="Both palm analyses are required."
        ), 400

    try:
        generator = get_report_generator()

        palm_report = generator.generate_report(
            left_analysis,
            right_analysis
        )

        return jsonify(
            success=True,
            palm_report=palm_report
        )

    except Exception as e:
        app.logger.exception("Report generation failed")

        return jsonify(
            success=False,
            message=str(e)
        ), 500

@app.post("/chat")
def chat():

    data = request.get_json(silent=True)

    if not data:
        return jsonify(
            success=False,
            error="Invalid request."
        ), 400

    session_id = data.get("session_id")
    question = data.get("question", "").strip()

    if not session_id or session_id not in chatbot_sessions:
        return jsonify(
            success=False,
            error="Chat session not found. Please process your palm images again."
        ), 404

    if not question:
        return jsonify(
            success=False,
            error="Please enter a question."
        ), 400

    if len(question) > 2000:
        return jsonify(
            success=False,
            error="Question is too long. Please keep it under 2000 characters."
        ), 400

    try:
        chatbot = chatbot_sessions[session_id]

        answer = chatbot.ask_question(question)

        return jsonify(
            success=True,
            answer=answer
        )

    except Exception as e:
        app.logger.exception("Chatbot response generation failed")

        return jsonify(
            success=False,
            error="Unable to generate an answer. Please try again."
        ), 500

if __name__ == "__main__":
    app.run(debug=True,use_reloader=False)
