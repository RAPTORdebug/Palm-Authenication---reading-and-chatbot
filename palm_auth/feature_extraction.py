
import cv2 as cv
import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import gabor

# lbp config
lbp_points = 8
lbp_radius = 1
lbp_method = "uniform"
# gabor config
oriantations = [0, 45, 90, 135]
frequencies = [0.08, 0.12, 0.18]
# glcm config
distances = [1, 2]
angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
glcm_properties = ["contrast", "dissimilarity", "homogeneity", "energy"]
# common
grid_rows = 4
grid_cols = 4

output_size = 256

def normalize_palm(roi, mask):
    """
    Resize palm ROI while preserving aspect ratio.
    Place it on a fixed-size canvas.
    """

    if roi is None or roi.size == 0:
        raise ValueError("Invalid palm ROI")

    if mask is None or mask.size == 0:
        raise ValueError("Invalid palm mask")

    # Convert ROI to grayscale if needed.
    if roi.ndim == 2:
        roi = cv.cvtColor(roi,cv.COLOR_GRAY2BGR)
    elif roi.ndim == 3 and roi.shape[2] == 4:
        roi = cv.cvtColor(roi,cv.COLOR_BGRA2BGR)
    elif roi.ndim != 3 or roi.shape[2] != 3:
        raise ValueError("Unsupported palm ROI format")

    # Ensure mask is single-channel.
    if mask.ndim == 3:
        mask = cv.cvtColor(mask,cv.COLOR_BGR2GRAY)

    # Convert mask to binary.
    mask = np.where(mask > 0,255,0).astype(np.uint8)

    if mask.shape[:2] != roi.shape[:2]:
        raise ValueError("ROI and mask dimensions do not match")

    height, width = roi.shape[:2]

    # Calculate scale while preserving aspect ratio.
    scale = min(output_size / width,output_size / height)

    new_width = max(1,int(width * scale))
    new_height = max(1,int(height * scale))

    # Resize ROI.
    resized_roi = cv.resize(roi,(new_width, new_height),interpolation=cv.INTER_AREA)

    # Resize mask using nearest-neighbor interpolation.
    resized_mask = cv.resize(mask,(new_width, new_height),interpolation=cv.INTER_NEAREST)

    # Create fixed-size canvases.
    normalized_roi = np.zeros((output_size, output_size, 3),dtype=np.uint8)
    normalized_mask = np.zeros((output_size, output_size),dtype=np.uint8)

    # Center the resized palm.
    x_offset = (output_size - new_width) // 2
    y_offset = (output_size - new_height) // 2

    normalized_roi[y_offset:y_offset + new_height,x_offset:x_offset + new_width] = resized_roi
    normalized_mask[y_offset:y_offset + new_height,x_offset:x_offset + new_width] = resized_mask

    return normalized_roi, normalized_mask

def extract_lbp_features(aligned_roi, aligned_mask):
    # normalize palm ROI and mask
    normalized_roi, normalized_mask = normalize_palm(aligned_roi,aligned_mask)

    gray = cv.cvtColor(normalized_roi,cv.COLOR_BGR2GRAY)
    # lbp cal
    lbp = local_binary_pattern(gray,lbp_points,lbp_radius,lbp_method)

    # Number of histogram bins.
    bins = lbp_points + 2

    feature_vector = []
    valid_cells = []

    # divide image into spatial regions
    cell_height = output_size // grid_rows
    cell_width = output_size // grid_cols

    for row in range(grid_rows):
        for col in range(grid_cols):
            y1 = row * cell_height
            y2 = y1 + cell_height
            x1 = col * cell_width
            x2 = x1 + cell_width

            # Extract LBP cell.
            cell_lbp = lbp[y1:y2, x1:x2]

            # Extract corresponding mask cell.
            cell_mask = normalized_mask[y1:y2, x1:x2]

            # Select valid palm pixels.
            valid_pixels = cell_lbp[cell_mask > 0]

            # calculate histogram
            if valid_pixels.size == 0:
                hist = np.zeros(bins,dtype=np.float32)
                valid_cells.append(False)
            else:
                hist, _ = np.histogram(valid_pixels,bins=np.arange(bins + 1),density=False)
                hist = hist.astype(np.float32)
                hist /= (hist.sum() + 1e-7)

                valid_cells.append(True)

            feature_vector.extend(hist.tolist())

    # convert feature vector to NumPy feature vector
    feature_vector = np.asarray(feature_vector,dtype=np.float32)

    # generate LBP visualization
    lbp_visualization = np.uint8(np.clip(lbp * (255.0 / (bins - 1)),0,255))

    return {
        "feature_vector": feature_vector,
        "lbp_image": lbp_visualization,
        "normalized_roi": normalized_roi,
        "normalized_mask": normalized_mask,
        "valid_cells": valid_cells,
        "feature_dimension": len(feature_vector)
    }

def extract_gabor_features(aligned_roi, aligned_mask):
    # normalize palm ROI and mask
    normalized_roi, normalized_mask = normalize_palm(aligned_roi,aligned_mask)
    gray = cv.cvtColor(normalized_roi,cv.COLOR_BGR2GRAY)
    # convert image to floating-point values between 0 and 1
    gray = gray.astype(np.float32) / 255.0

    #slightly erode mask to reduce boundary influence
    kernel = np.ones((3, 3), np.uint8)

    valid_mask = cv.erode(normalized_mask,kernel,iterations=1)

    # prepare feature vector
    feature_vector = []
    valid_cells = []
    # Store response images for visualization
    response_images = {}

    # calculate spatial grid dimensions
    cell_height = output_size // grid_rows
    cell_width = output_size // grid_cols

    # Apply Gabor filter bank
    for frequency in frequencies:
        for angle in oriantations:
            theta = np.deg2rad(angle)

            # Apply Gabor filter
            real_response, imaginary_response = gabor(gray,frequency=frequency,theta=theta)

            # Calculate magnitude response
            magnitude = np.sqrt(real_response ** 2 + imaginary_response ** 2)

            response_images[f"frequency_{frequency}_angle_{angle}"] = magnitude

            # divide response into spatial regions
            for row in range(grid_rows):
                for col in range(grid_cols):
                    y1 = row * cell_height
                    y2 = y1 + cell_height
                    x1 = col * cell_width
                    x2 = x1 + cell_width

                    cell_response = magnitude[y1:y2,x1:x2]
                    cell_mask = valid_mask[y1:y2,x1:x2]

                    # Select valid palm pixels
                    valid_pixels = cell_response[cell_mask > 0]

                    if valid_pixels.size == 0:
                        mean_value = 0.0
                        std_value = 0.0
                        valid_cells.append(False)
                    else:
                        mean_value = float(np.mean(valid_pixels))
                        std_value = float(np.std(valid_pixels))
                        valid_cells.append(True)

                    # Append statistical features
                    feature_vector.extend([mean_value,std_value])

    # convert feature vector to NumPy feature vector
    feature_vector = np.asarray(feature_vector,dtype=np.float32)

    # generate visualization of the responses
    visualization = {}

    for name, response in response_images.items():
        # Normalize each response for display only
        response_image = cv.normalize(response,None,0,255,cv.NORM_MINMAX)

        visualization[name] = response_image.astype(np.uint8)

    return {
        "feature_vector": feature_vector,
        "response_images": visualization,
        "normalized_roi": normalized_roi,
        "normalized_mask": normalized_mask,
        "valid_cells": valid_cells,
        "feature_dimension": len(feature_vector)
    }

def extract_glcm_features(aligned_roi, aligned_mask):
    # normalize palm ROI and mask
    normalized_roi, normalized_mask = normalize_palm(aligned_roi,aligned_mask)

    gray = cv.cvtColor(normalized_roi,cv.COLOR_BGR2GRAY)

    # reduce gray levels for GLCM calculation
    gray_quantized = (gray // 16).astype(np.uint8)

    # prepare feature vector
    feature_vector = []
    visualization = {}
    valid_cells = []

    # calculate spatial grid dimensions
    cell_height = output_size // grid_rows
    cell_width = output_size // grid_cols

    # divide image into spatial regions
    for row in range(grid_rows):
        for col in range(grid_cols):
            y1 = row * cell_height
            y2 = y1 + cell_height
            x1 = col * cell_width
            x2 = x1 + cell_width

            cell_image = gray_quantized[y1:y2,x1:x2]
            cell_mask = normalized_mask[y1:y2,x1:x2]

            # Select valid palm pixels
            if np.count_nonzero(cell_mask) == 0:
                feature_vector.extend([0.0] * (len(glcm_properties) * len(distances) * len(angles)))
                valid_cells.append(False)
                continue

            # Exclude background pixels
            cell_image = cell_image.copy()
            cell_image[cell_mask == 0] = 0

            # calculate GLCM
            glcm = graycomatrix(
                cell_image,
                distances=distances,
                angles=angles,
                levels=16,
                symmetric=True,
                normed=True
            )

            # calculate GLCM properties
            for prop in glcm_properties:
                values = graycoprops(glcm,prop)
                feature_vector.extend(values.flatten().tolist())

            valid_cells.append(True)

            visualization[f"cell_{row}_{col}"] = cell_image * 16

    # convert feature vector to NumPy feature vector
    feature_vector = np.asarray(feature_vector,dtype=np.float32)

    return {
        "feature_vector": feature_vector,
        "glcm_images": visualization,
        "normalized_roi": normalized_roi,
        "normalized_mask": normalized_mask,
        "valid_cells": valid_cells,
        "feature_dimension": len(feature_vector)
    }

def extract_features(aligned_roi, aligned_mask):
    # extract LBP features
    lbp_result = extract_lbp_features(aligned_roi,aligned_mask)

    # extract Gabor features
    gabor_result = extract_gabor_features(aligned_roi,aligned_mask)

    # extract GLCM features
    glcm_result = extract_glcm_features(aligned_roi,aligned_mask)

    # combine feature vectors
    combined_features = np.concatenate([
        lbp_result["feature_vector"],
        gabor_result["feature_vector"],
        glcm_result["feature_vector"]
    ]).astype(np.float32)

    return {
        "feature_vector": combined_features,
        "lbp_features": lbp_result["feature_vector"],
        "gabor_features": gabor_result["feature_vector"],
        "glcm_features": glcm_result["feature_vector"],
        "lbp_image": lbp_result["lbp_image"],
        "gabor_images": gabor_result["response_images"],
        "glcm_images": glcm_result["glcm_images"],
        "normalized_roi": lbp_result["normalized_roi"],
        "normalized_mask": lbp_result["normalized_mask"],
        "feature_dimension": len(combined_features),
        "lbp_dimension": lbp_result["feature_dimension"],
        "gabor_dimension": gabor_result["feature_dimension"],
        "glcm_dimension": glcm_result["feature_dimension"]
    }
