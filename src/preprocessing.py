from pathlib import Path
import cv2
import numpy as np


def load_binary_image(path: str | Path, size=None) -> np.ndarray:
    """Load a silhouette as a boolean mask (True=foreground).

    The supplied dataset is already binary: white objects on a black background.
    Otsu thresholding handles small gray/compression variations. The foreground
    polarity is inferred from the image border (the background is expected there).
    """
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Image introuvable ou illisible: {path}")
    if size is not None:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = binary > 0
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    # If the border is predominantly white, invert so that the border is background.
    if border.mean() > 0.5:
        mask = ~mask
    # Remove isolated compression noise with a small opening, without resizing shapes.
    mask_u8 = (mask.astype(np.uint8) * 255)
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    # Keep the largest connected foreground component (one silhouette per file).
    n, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8), 8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cleaned = (labels == largest).astype(np.uint8) * 255
    return cleaned > 0
