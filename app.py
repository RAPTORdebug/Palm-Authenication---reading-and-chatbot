import base64
import json
import os
import re
import secrets
import sqlite3
import tempfile
import time
import uuid
from datetime import datetime, timezone
from functools import wraps

import cv2 as cv
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, session

from llm.src.report_generator import ReportGenerator
from llm.src.chatbot import PalmChatbot
from modules.main_pipeline import main_pipeline

# --- palm authentication (ported from the Streamlit app) ---
# These live in the palm_auth/ package (the old "Palm based authenticaiton/modules" folder).
from palm_auth.validation import validate
from palm_auth.localization import localize
from palm_auth.feature_extraction import extract_features
from palm_auth.preprocess import preprocess
from palm_auth.database import (
    connect as db_connect,
    initialize_database,
    create_user,
    get_user,
    save_palm_samples,
    get_palm_samples,
)
from palm_auth.matching import compare_palm, MATCH_THRESHOLD


app = Flask(__name__, static_folder="static")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_IMAGE_MB = 10  # keep in sync with MAX_MB in palm-lab.html
MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024

# Signup uploads six images at once, so allow room for them (plus form overhead).
app.config["MAX_CONTENT_LENGTH"] = (6 * MAX_IMAGE_MB + 10) * 1024 * 1024

# Same location the Streamlit app used, so existing enrolled users carry over.
DB_DIR = os.path.join(app.root_path, "database")
DB_PATH = os.path.join(DB_DIR, "palm_users.db")
os.makedirs(DB_DIR, exist_ok=True)
initialize_database(DB_PATH)

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,32}$")

# Failed-login throttle: MAX_FAILED_LOGINS failures per (ip, username) per window.
MAX_FAILED_LOGINS = 5
LOGIN_WINDOW_SECONDS = 10 * 60
failed_logins = {}


def load_secret_key():
    """Use PALM_SECRET_KEY if set, otherwise generate one and keep it on disk so
    logins survive a server restart. Do not commit database/.secret_key."""

    env_key = os.environ.get("PALM_SECRET_KEY")

    if env_key:
        return env_key

    key_path = os.path.join(DB_DIR, ".secret_key")

    if os.path.exists(key_path):
        with open(key_path, "r", encoding="utf-8") as f:
            key = f.read().strip()
        if key:
            return key

    key = secrets.token_hex(32)

    with open(key_path, "w", encoding="utf-8") as f:
        f.write(key)

    return key


app.secret_key = load_secret_key()
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    # Set to True when serving over HTTPS.
    SESSION_COOKIE_SECURE=os.environ.get("PALM_COOKIE_SECURE") == "1",
)

report_generator = None

# Chatbot instances, one per palm analysis: {session_id: {"owner": user_id, "bot": PalmChatbot}}
chatbot_sessions = {}

# Pipeline trace of each user's last successful login: {user_id: trace}
auth_traces = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


INSPECT_MAX_SIDE = 240  # thumbnail size of stage images sent to the browser

PREPROCESS_STAGES = [
    ("resized", "Resized Image"),
    ("grayscale", "Grayscale Image"),
    ("denoised", "Denoised Image"),
    ("enhanced", "Enhanced Image"),
    ("normalized", "Normalized Image"),
]


def is_image(a):
    return isinstance(a, np.ndarray) and a.size > 0


def to_uint8_for_view(img):
    """Any numeric image -> uint8 for display (0..1 floats are scaled, other
    ranges are min-max stretched)."""

    if img.dtype == np.uint8:
        return img

    a = np.nan_to_num(img.astype(np.float32))
    lo, hi = float(a.min()), float(a.max())

    if lo >= 0 and hi <= 1:
        a = a * 255.0
    elif lo < 0 or hi > 255:
        a = (a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)

    return np.clip(a, 0, 255).astype(np.uint8)


def image_info(img, fmt="png", max_side=INSPECT_MAX_SIDE):
    """Display-sized data URI plus the original size/dtype, or None if the
    value is not a usable image. fmt="jpg" keeps photo-like stages small."""

    if not is_image(img):
        return None

    height, width = img.shape[:2]
    view = to_uint8_for_view(img)

    if view.ndim == 3 and view.shape[2] == 1:
        view = view[:, :, 0]

    if view.ndim not in (2, 3) or (view.ndim == 3 and view.shape[2] not in (3, 4)):
        return None

    longest = max(height, width)

    if longest > max_side:
        scale = max_side / longest
        view = cv.resize(
            view,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv.INTER_AREA
        )

    if fmt == "jpg" and not (view.ndim == 3 and view.shape[2] == 4):
        ok, buf = cv.imencode(".jpg", view, [int(cv.IMWRITE_JPEG_QUALITY), 88])
        mime = "image/jpeg"
    else:
        ok, buf = cv.imencode(".png", view)
        mime = "image/png"

    if not ok:
        return None

    return {
        "src": f"data:{mime};base64,{base64.b64encode(buf).decode('utf-8')}",
        "width": int(width),
        "height": int(height),
        "dtype": str(img.dtype),
    }


def vec_preview(vec, n):
    if not isinstance(vec, np.ndarray):
        return None

    flat = np.nan_to_num(np.ravel(vec).astype(np.float64))

    return {
        "shape": [int(x) for x in vec.shape],
        "preview": np.round(flat[:n], 4).tolist(),
    }


def feature_dim(result, name, vec):
    value = result.get(name)

    if value is None:
        value = int(vec.size) if isinstance(vec, np.ndarray) else 0

    return value


def image_list(images):
    if not isinstance(images, dict):
        return []

    return [{"name": str(k), "image": image_info(v)} for k, v in images.items()]


def compact_details(result):
    """Whatever else compare_palm() returned besides the score, kept small and JSON-safe."""

    extra = {}

    for key, value in (result or {}).items():
        if key == "score":
            continue

        if isinstance(value, np.ndarray) and value.size > 64:
            value = f"array{tuple(value.shape)}"

        extra[str(key)] = value

    return json.loads(json.dumps(make_json_safe(extra), default=str))


def palm_trace(stages):
    """Thumbnails and dimensions for one palm's trip through the pipeline."""

    result = stages["result"]
    roi = stages["roi"]
    selected = roi.get("roi")

    pre = {}

    if is_image(selected):
        try:
            out = preprocess(selected)

            if isinstance(out, dict):
                pre = out

        except Exception:
            app.logger.exception("preprocess() failed while building the auth trace")

    lbp = result.get("lbp_features")
    gabor = result.get("gabor_features")
    glcm = result.get("glcm_features")
    combined = result.get("feature_vector")

    if combined is not None:
        combined = np.nan_to_num(np.asarray(combined, dtype=np.float32))

    return {
        "stages": {
            "original": image_info(stages["original"], "jpg"),
            "annotated": image_info(stages["annotated"], "jpg"),
            "roi": image_info(selected, "jpg"),
            "segmented": image_info(roi.get("segmented_roi"), "jpg"),
            "aligned": image_info(roi.get("aligned_roi"), "jpg"),
            "mask": image_info(roi.get("aligned_mask")),
            "preprocessing": [
                {"key": key, "title": title, "image": image_info(pre.get(key), "jpg")}
                for key, title in PREPROCESS_STAGES
            ],
        },
        "features": {
            "lbp": {
                "image": image_info(result.get("lbp_image")),
                "dimension": feature_dim(result, "lbp_dimension", lbp),
            },
            "gabor": {
                "images": image_list(result.get("gabor_images")),
                "dimension": feature_dim(result, "gabor_dimension", gabor),
            },
            "glcm": {
                "images": image_list(result.get("glcm_images")),
                "dimension": feature_dim(result, "glcm_dimension", glcm),
            },
            "combined": {
                "dimension": feature_dim(result, "feature_dimension", combined),
                "preview": vec_preview(combined, 50),
            },
        },
    }


def palm_entry(stages, result, samples):
    entry = {
        "score": float(result["score"]),
        "passed": float(result["score"]) >= MATCH_THRESHOLD,
        "samples": len(samples),
        "details": compact_details(result),
        "stages": {},
        "features": {},
    }

    try:
        entry.update(palm_trace(stages))

    except Exception:
        app.logger.exception("Could not build the pipeline trace for one palm")

    return entry


def build_auth_trace(user, username, palms, elapsed_ms):
    weakest = min(("left", "right"), key=lambda side: palms[side]["score"])
    score = palms[weakest]["score"]

    return {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_ms": int(elapsed_ms),
        "user": {"username": username, "full_name": user["full_name"]},
        "threshold": float(MATCH_THRESHOLD),
        "granted": all(p["passed"] for p in palms.values()),
        "overall": {
            "score": score,
            "weakest": weakest,
            "margin": score - float(MATCH_THRESHOLD),
        },
        "palms": palms,
    }


class AuthError(Exception):
    """A problem the user can fix (bad image, wrong hand, ...)."""


def read_image(upload, label):
    if upload is None or not upload.filename:
        raise AuthError(f"{label}: please upload an image.")

    data = upload.read()

    if not data:
        raise AuthError(f"{label}: the file is empty.")

    if len(data) > MAX_IMAGE_BYTES:
        raise AuthError(f"{label}: the image is larger than {MAX_IMAGE_MB} MB.")

    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)

    if image is None:
        raise AuthError(f"{label}: could not read {upload.filename}.")

    return image


def describe_validation(message):
    """Turn whatever validate() returns as its message into readable text."""

    if isinstance(message, dict):
        failed = [
            str(name).replace("_", " ")
            for name, check in message.items()
            if isinstance(check, dict) and check.get("passed") is False
        ]

        if failed:
            return "Please improve the " + ", ".join(failed) + " of this image."

    return str(message) if message else ""


def validate_image(image, label):
    path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            path = f.name
            cv.imwrite(path, image)

        result = validate(path)

        if isinstance(result, tuple):
            valid = result[0]
            message = result[1] if len(result) > 1 else ""
        else:
            valid, message = bool(result), ""

        if not valid:
            detail = describe_validation(message)
            raise AuthError(f"{label}: image validation failed. {detail}".strip())

        return message

    finally:
        if path and os.path.exists(path):
            os.remove(path)


def localize_image(image, label):
    """localize() with its ValueErrors (e.g. "No hand detected") turned into
    messages the user can act on."""

    try:
        return localize(image)

    except ValueError as e:
        raise AuthError(f"{label}: {e}.")


def run_palm(upload, side, label):
    """Validate one palm image, run the pipeline, and return
    (LBP / Gabor / GLCM feature vectors, raw intermediate outputs for the trace)."""

    image = read_image(upload, label)
    validate_image(image, label)

    annotated, rois = localize_image(image, label)

    candidates = [
        r for r in (rois or [])
        if isinstance(r, dict) and str(r.get("hand_label", "")).lower() == side
    ]

    if not candidates:
        detected = [
            str(r.get("hand_label", "unknown"))
            for r in (rois or [])
            if isinstance(r, dict)
        ]
        raise AuthError(
            f"{label}: no {side} hand detected. Detected: {', '.join(detected) or 'none'}."
        )

    roi = candidates[0]
    aligned = roi.get("aligned_roi")
    mask = roi.get("aligned_mask")

    if aligned is None or mask is None or aligned.shape[:2] != mask.shape[:2]:
        raise AuthError(
            f"{label}: localization did not return a matching aligned_roi and aligned_mask."
        )

    try:
        result = extract_features(aligned, mask)

    except ValueError as e:
        raise AuthError(f"{label}: {e}.")

    keys = ("lbp_features", "gabor_features", "glcm_features")

    if any(k not in result for k in keys):
        raise AuthError(f"{label}: feature extraction did not return all three feature vectors.")

    features = {
        "lbp": np.asarray(result["lbp_features"], np.float32),
        "gabor": np.asarray(result["gabor_features"], np.float32),
        "glcm": np.asarray(result["glcm_features"], np.float32),
    }

    stages = {"original": image, "annotated": annotated, "roi": roi, "result": result}

    return features, stages


def process_palm(upload, side, label):
    """Feature vectors only (used by enrollment)."""

    return run_palm(upload, side, label)[0]


def normalize_username(value):
    return (value or "").strip().lower()


def start_session(user_id, username, full_name):
    session.clear()
    session["user_id"] = user_id
    session["username"] = username
    session["full_name"] = full_name


def current_user():
    if "user_id" not in session:
        return None

    return {
        "username": session.get("username"),
        "full_name": session.get("full_name"),
    }


def drop_chat_sessions(user_id):
    for sid in [s for s, v in chatbot_sessions.items() if v["owner"] == user_id]:
        chatbot_sessions.pop(sid, None)


def login_required(view):
    """Server-side gate: the page's login screen is only a convenience."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return jsonify(
                success=False,
                error="Please log in first.",
                auth_required=True
            ), 401

        return view(*args, **kwargs)

    return wrapped


def visible_scores(scores):
    """Similarity scores would help someone tune a spoofed palm, so only
    expose them while debugging (or when PALM_SHOW_SCORES=1)."""

    if app.debug or os.environ.get("PALM_SHOW_SCORES") == "1":
        return scores

    return None


def throttle_key(username):
    return (request.remote_addr or "?", username)


def recent_failures(key):
    now = time.time()
    attempts = [t for t in failed_logins.get(key, []) if now - t < LOGIN_WINDOW_SECONDS]

    if attempts:
        failed_logins[key] = attempts
    else:
        failed_logins.pop(key, None)

    return attempts


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return send_from_directory(
        app.root_path,
        "palm-lab.html"
    )


@app.get("/favicon.ico")
def favicon():
    # Browsers ask for /favicon.ico at the site root; the file lives in static/.
    return send_from_directory(
        app.static_folder,
        "favicon.ico",
        mimetype="image/vnd.microsoft.icon"
    )


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

@app.get("/auth/me")
def auth_me():
    user = current_user()

    return jsonify(
        success=True,
        authenticated=user is not None,
        user=user
    )


@app.post("/auth/signup")
def auth_signup():
    """Enroll a user: name, username and three samples of each palm.

    Form fields: name, username, left_1..left_3, right_1..right_3.
    """

    name = (request.form.get("name") or "").strip()
    username = normalize_username(request.form.get("username"))

    if not name:
        return jsonify(success=False, error="Please enter your full name."), 400

    if not USERNAME_RE.match(username):
        return jsonify(
            success=False,
            error="Username must be 3-32 characters: letters, numbers, dot, dash or underscore."
        ), 400

    uploads = [
        (side, i, request.files.get(f"{side}_{i}"))
        for side in ("left", "right")
        for i in (1, 2, 3)
    ]

    if any(f is None or not f.filename for _, _, f in uploads):
        return jsonify(
            success=False,
            error="Please upload all six images (three per palm)."
        ), 400

    if get_user(username, DB_PATH):
        return jsonify(
            success=False,
            error="That username is already registered."
        ), 409

    samples = {"left": [], "right": []}

    try:
        for side, i, upload in uploads:
            label = f"{side.capitalize()} palm sample {i}"
            samples[side].append(process_palm(upload, side, label))

    except AuthError as e:
        return jsonify(success=False, error=str(e)), 400

    except Exception:
        app.logger.exception("Palm processing failed during enrollment")

        return jsonify(
            success=False,
            error="Could not process the palm images. Please try different photos."
        ), 500

    try:
        user_id = create_user(name, username, DB_PATH)

    except sqlite3.IntegrityError:
        return jsonify(
            success=False,
            error="That username is already registered."
        ), 409

    try:
        save_palm_samples(user_id, samples, DB_PATH)

    except Exception:
        app.logger.exception("Saving palm samples failed")

        # Avoid leaving an account with incomplete biometric enrollment.
        with db_connect(DB_PATH) as c:
            c.execute("DELETE FROM users WHERE id=?", (user_id,))

        return jsonify(
            success=False,
            error="Enrollment failed while saving your palm samples. Please try again."
        ), 500

    start_session(user_id, username, name)

    return jsonify(
        success=True,
        user=current_user()
    )


@app.post("/auth/login")
def auth_login():
    """Verify an enrolled user with both palms. Form fields: username, left, right."""

    username = normalize_username(request.form.get("username"))
    left_upload = request.files.get("left")
    right_upload = request.files.get("right")

    key = throttle_key(username)

    if len(recent_failures(key)) >= MAX_FAILED_LOGINS:
        return jsonify(
            success=False,
            error="Too many failed attempts. Please wait a few minutes and try again."
        ), 429

    if not username:
        return jsonify(success=False, error="Please enter your username."), 400

    if not left_upload or not right_upload:
        return jsonify(success=False, error="Upload both palm images."), 400

    user = get_user(username, DB_PATH)

    if not user:
        failed_logins.setdefault(key, []).append(time.time())

        return jsonify(
            success=False,
            error="Access denied. Username not found."
        ), 401

    started = time.time()

    try:
        left_features, left_stages = run_palm(left_upload, "left", "Left palm")
        right_features, right_stages = run_palm(right_upload, "right", "Right palm")

        left_samples = get_palm_samples(user["id"], "left", DB_PATH)
        right_samples = get_palm_samples(user["id"], "right", DB_PATH)

        left_result = compare_palm(left_features, left_samples)
        right_result = compare_palm(right_features, right_samples)

    except AuthError as e:
        return jsonify(success=False, error=str(e)), 400

    except Exception:
        app.logger.exception("Palm verification failed")

        return jsonify(
            success=False,
            error="Verification failed. Please try different photos."
        ), 500

    left_score = float(left_result["score"])
    right_score = float(right_result["score"])

    left_pass = left_score >= MATCH_THRESHOLD
    right_pass = right_score >= MATCH_THRESHOLD

    scores = {
        "left": {"score": left_score, "passed": left_pass},
        "right": {"score": right_score, "passed": right_pass},
        "threshold": float(MATCH_THRESHOLD),
    }

    if not (left_pass and right_pass):
        failed_logins.setdefault(key, []).append(time.time())

        return jsonify(
            success=False,
            error="Access denied. Both palms must match.",
            scores=visible_scores(scores)
        ), 401

    elapsed_ms = (time.time() - started) * 1000

    failed_logins.pop(key, None)
    start_session(user["id"], username, user["full_name"])

    # Keep the whole pipeline trace for the "Auth Pipeline" page. A failure to
    # build it must never block a login that already succeeded.
    try:
        auth_traces[user["id"]] = build_auth_trace(
            user,
            username,
            {
                "left": palm_entry(left_stages, left_result, left_samples),
                "right": palm_entry(right_stages, right_result, right_samples),
            },
            elapsed_ms
        )

    except Exception:
        app.logger.exception("Could not build the auth trace")
        auth_traces.pop(user["id"], None)

    # The user is in, so showing the scores reveals nothing an attacker could use.
    return jsonify(
        success=True,
        user=current_user(),
        scores=scores
    )


@app.post("/auth/logout")
def auth_logout():
    user_id = session.get("user_id")

    if user_id is not None:
        drop_chat_sessions(user_id)
        auth_traces.pop(user_id, None)

    session.clear()

    return jsonify(success=True)


# ---------------------------------------------------------------------------
# Auth pipeline page (login required): the trace of the user's last login
# ---------------------------------------------------------------------------

@app.get("/modules/auth_trace")
@login_required
def auth_trace():
    """Stages, scores and decision of this user's last login (null if there is
    none yet, e.g. right after signup or a server restart)."""

    return jsonify(
        success=True,
        trace=make_json_safe(auth_traces.get(session["user_id"]))
    )


# ---------------------------------------------------------------------------
# Palm lab (login required)
# ---------------------------------------------------------------------------

@app.post("/modules/main_pipeline")
@login_required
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

        # A new analysis replaces this user's previous chat sessions.
        drop_chat_sessions(session["user_id"])

        chatbot_sessions[session_id] = {
            "owner": session["user_id"],
            "bot": chatbot
        }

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
@login_required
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
@login_required
def chat():

    data = request.get_json(silent=True)

    if not data:
        return jsonify(
            success=False,
            error="Invalid request."
        ), 400

    session_id = data.get("session_id")
    question = data.get("question", "").strip()

    entry = chatbot_sessions.get(session_id) if session_id else None

    # A chat session only belongs to the user who created it.
    if not entry or entry["owner"] != session["user_id"]:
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
        answer = entry["bot"].ask_question(question)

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