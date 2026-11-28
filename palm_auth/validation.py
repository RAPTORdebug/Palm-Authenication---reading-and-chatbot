
from PIL import Image
import os

def validate(file_path):

    allowed_extensions = ["jpg", "jpeg", "png", "webp"]
    allowed_formats = ["JPEG", "PNG", "WEBP"]
    max_size = 5 * 1024 * 1024  # 5 MB

    # Check file existence
    if not os.path.isfile(file_path):
        return False, "File does not exist"

    # Check extension
    extension = file_path.rsplit(".", 1)[-1].lower()

    if extension not in allowed_extensions:
        return False, "Invalid file extension"

    # Check file size
    if os.path.getsize(file_path) > max_size:
        return False, "File exceeds 5MB"

    # Check actual image format
    try:
        with Image.open(file_path) as image:

            if image.format not in allowed_formats:
                return False, "Unsupported image format"

            image.verify()

    except Exception:
        return False, "Invalid or corrupted image"

    return True, "Valid image"
