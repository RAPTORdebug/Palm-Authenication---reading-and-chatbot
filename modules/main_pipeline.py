from modules.preprocessing import preprocessing
from modules.predict import predict
from modules.palm_feature_analysis import palm_feature_analysis

def main_pipeline(left_palm, right_palm):
    """
    Integrated palm image processing and YOLO Pose detection.

    Image preprocessing
    Palm feature identification
    Prepare structured data for LLM integration
    """

    #preprocess and validate both palm images
    completed, results = preprocessing(left_palm, right_palm)

    if not completed:
        return False, {
            "message": "Image validation failed.",
            "validation": results.get("validation", {})
        }

    #retrieve original resized images
    left, right = results["original"]

    # run YOLO Pose prediction independently
    left_success, left_results = predict(left)
    right_success, right_results = predict(right)

    if not left_success or not right_success:
        return False, {
            "message": "Palm feature detection failed.",
            "left_error": left_results if not left_success else None,
            "right_error": right_results if not right_success else None
        }

    # retrieve image dimensions
    left_height, left_width = left.shape[:2]
    right_height, right_width = right.shape[:2]

    # analyse geometric characteristics of both palms
    left_analysis = palm_feature_analysis(
        left_results["features"],
        left_width,
        left_height
    )

    right_analysis = palm_feature_analysis(
        right_results["features"],
        right_width,
        right_height
    )

    # collect annotated images and structured predictions
    feature_results = {
        "left_annotated": left_results["annotated"],
        "right_annotated": right_results["annotated"],

        "left_features": left_results["features"],
        "right_features": right_results["features"],

        "left_analysis": left_analysis,
        "right_analysis": right_analysis
    }

    return True, {
        "preprocessing": results,
        "features": feature_results
    }
