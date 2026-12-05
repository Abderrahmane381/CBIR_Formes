import numpy as np
from skimage.morphology import skeletonize
from skimage.measure import euler_number


SKELETON_FEATURE_NAMES = [
    "skeleton_length_normalized", "endpoints_normalized", "junctions_normalized",
    "euler_number", "orientation_0", "orientation_22_5", "orientation_45",
    "orientation_67_5", "orientation_90", "orientation_112_5",
    "orientation_135", "orientation_157_5"
]


def extract_skeleton_features(mask: np.ndarray) -> np.ndarray:
    """12 skeleton values: normalized skeleton length, endpoints, junctions,
    Euler number, and an 8-bin histogram of skeleton segment orientations.
    """
    skel = skeletonize(mask.astype(bool))
    h, w = skel.shape
    scale = float(np.hypot(h, w))
    padded = np.pad(skel.astype(np.uint8), 1)
    neighbor_count = np.zeros_like(skel, dtype=np.uint8)
    # Count 8-neighbors for every skeleton pixel.
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor_count += padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    endpoints = int(np.count_nonzero(skel & (neighbor_count == 1)))
    junctions = int(np.count_nonzero(skel & (neighbor_count >= 3)))
    length = int(skel.sum())
    # Count undirected neighboring skeleton links and their orientations.
    # Four forward directions avoid counting each link twice.
    angles = []
    for dy, dx in [(0, 1), (1, 1), (1, 0), (1, -1)]:
        a = skel[max(0, -dy):h-max(0, dy), max(0, -dx):w-max(0, dx)]
        b = skel[max(0, dy):h-max(0, -dy), max(0, dx):w-max(0, -dx)]
        count = int(np.count_nonzero(a & b))
        if count:
            angle = np.degrees(np.arctan2(dy, dx)) % 180.0
            angles.extend([angle] * count)
    hist = np.zeros(8, dtype=np.float32)
    if angles:
        hist, _ = np.histogram(angles, bins=np.linspace(0, 180, 9))
        hist = hist.astype(np.float32)
        hist /= max(float(hist.sum()), 1.0)
    euler = float(euler_number(skel, connectivity=2))
    vals = [length / scale, endpoints / scale, junctions / scale, euler, *hist.tolist()]
    return np.nan_to_num(np.asarray(vals, dtype=np.float32))
