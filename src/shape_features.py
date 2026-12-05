import cv2
import numpy as np


def extract_shape_features(mask: np.ndarray) -> np.ndarray:
    """13 contour/shape values: area, perimeter, circularity, aspect ratio,
    extent, solidity, and seven log Hu moments.
    """
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros(13, dtype=np.float32)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    image_area = float(mask.shape[0] * mask.shape[1])
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    area_ratio = area / image_area
    perimeter_norm = perimeter / (2.0 * (mask.shape[0] + mask.shape[1]))
    circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
    aspect_ratio = w / h if h else 0.0
    extent = area / (w * h) if w * h else 0.0
    solidity = area / hull_area if hull_area > 0 else 0.0
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    # Log transform reduces the large dynamic range of Hu moments.
    hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    values = [area_ratio, perimeter_norm, circularity, aspect_ratio, extent, solidity, *hu.tolist()]
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


SHAPE_FEATURE_NAMES = [
    "area_ratio", "perimeter_normalized", "circularity", "aspect_ratio",
    "extent", "solidity", "hu1_log", "hu2_log", "hu3_log", "hu4_log",
    "hu5_log", "hu6_log", "hu7_log"
]
