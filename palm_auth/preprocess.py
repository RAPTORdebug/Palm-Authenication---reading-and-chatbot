import cv2 as cv
import numpy as np

def preprocess(image):
    if image is None:
        raise ValueError("Invalid image")

    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image")

    # 2. Resize while preserving aspect ratio
    target_size = 640
    height, width = image.shape[:2]
    scale = target_size / max(height, width)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized_image = cv.resize(image,(new_width, new_height),interpolation=cv.INTER_AREA)

    # Place image on a consistent 640 x 640 canvas
    resized = np.zeros((target_size, target_size, 3),dtype=np.uint8)

    x_offset = (target_size - new_width) // 2
    y_offset = (target_size - new_height) // 2

    resized[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized_image

    # 3. Convert to grayscale
    gray = cv.cvtColor(resized,cv.COLOR_BGR2GRAY)

    # 4. Noise removal using Gaussian Blur
    denoised = cv.GaussianBlur(gray,(3, 3),0)

    # 5. Contrast enhancement using CLAHE
    clahe = cv.createCLAHE(clipLimit=2.0,tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 6. Normalize pixel values
    normalized = cv.normalize(enhanced,None,0,255,cv.NORM_MINMAX)

    # 7. Return all intermediate outputs
    return {
        "resized": resized,
        "grayscale": gray,
        "denoised": denoised,
        "enhanced": enhanced,
        "normalized": normalized
    }
