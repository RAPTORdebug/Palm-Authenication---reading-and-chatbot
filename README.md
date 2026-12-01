# Palm-Based Authentication and AI Palm Analysis System

## 1. Project Overview

This project is an AI-powered palm analysis and biometric authentication application developed using Python and Flask.

The system combines palm-based biometric authentication, palm line detection, texture feature extraction, AI-powered palm analysis, report generation and an interactive chatbot.

## 2. Technologies Used

- Python, Flask, OpenCV, MediaPipe, YOLO, NumPy, scikit-image, SQLite, Sentence Transformers, FAISS, Gemini API, HTML, CSS and Js

## 3. Project Setup

### Step 1: Clone or Download the Project

Download or clone the project repository and open the project directory.

```bash
cd palm-project
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Make sure all required model files and project resources are available before running the application.

## 4. Environment Configuration

An `example.env` file is provided in the project directory as a template for the required environment variables.

Create a copy named `.env`:

```bash
copy example.env .env
```

Open the `.env` file and configure the required values.

Example:

```env
GEMINI_API_KEY=your_gemini_api_key
PALM_SECRET_KEY=your_secret_key
PALM_SHOW_SCORES=0
PALM_COOKIE_SECURE=0
```

- `GEMINI_API_KEY`: API key used to access the Gemini language model.
- `PALM_SECRET_KEY`: Secret key used for Flask session management.
- `PALM_SHOW_SCORES`: Controls whether biometric similarity scores are displayed for debugging.
- `PALM_COOKIE_SECURE`: Enables secure session cookies when HTTPS deployment is configured.

## 5. Model and Resource Configuration

Before execution, ensure that the required model and resource files are available in their configured locations.

These include:

- Trained YOLO model weights (`best.pt`).
- Palm image processing and feature extraction modules.
- Sentence Transformers embedding model (`all-MiniLM-L6-v2`).
- FAISS vector database and metadata files (`faiss_store`).
- Palmistry reference documents used by the RAG system.

The application must be able to access these resources using the paths configured in the project.

## 6. Database

The application uses SQLite to store registered user information and biometric enrollment templates.

The database is initialized by the application when required.

Users must complete biometric enrollment before attempting to log in.

During enrollment, three samples are collected for each hand. During login, both the left and right palms must successfully match the enrolled templates.

## 7. Running the Application

After completing the configuration and installing the dependencies, start the Flask application:

```bash
python app.py
```

Open the application in a browser using the local address displayed by Flask, typically:

```text
http://127.0.0.1:5000
```

## 8. Application Workflow

1. Register a user account.
2. Capture or upload three left-palm samples and three right-palm samples.
3. Complete biometric enrollment.
4. Log in using both palms.
5. Access the palm analysis interface.
6. Upload left- and right-palm images for analysis.
7. View detected palm lines and extracted geometric features.
8. Generate the palm analysis report.
9. Download the report as a PDF.
10. Ask questions using the integrated chatbot.

## 9. Important Notes

- Both palms must pass biometric verification for successful login.
- The biometric matching threshold is a development value and requires further calibration.
- The Gemini API key must be configured before using AI-powered report generation and chatbot features.
- Required model weights and FAISS resources must be available before execution.
- Keep the `.env` file private.
- The application can be demonstrated locally or exposed externally using a suitable tunnelling service.

## 10. Troubleshooting

**Missing Python packages**

```bash
pip install -r requirements.txt
```

**Gemini API errors**

Check that the API key in `.env` is valid and that the required API access is enabled.

**Model loading errors**

Verify that the YOLO weights and FAISS database files are available at the configured paths.

**Database errors**

Check that the application has permission to create and access the database directory.

---

**Developed as an integrated palm-based biometric authentication and AI-powered palm analysis application.**
