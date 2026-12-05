from pathlib import Path
import numpy as np
import pandas as pd
from .preprocessing import load_binary_image
from .shape_features import extract_shape_features
from .skeleton_features import extract_skeleton_features

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def class_from_filename(path: Path) -> str:
    # Dataset naming convention: class-name-<number>.jpg
    stem = path.stem
    return stem.rsplit("-", 1)[0] if "-" in stem else stem


def build_index(dataset_dir: str | Path):
    paths = sorted(p for p in Path(dataset_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise RuntimeError(f"Aucune image trouvée dans {dataset_dir}")
    shape_rows, skeleton_rows, labels, relpaths = [], [], [], []
    errors = []
    for path in paths:
        try:
            mask = load_binary_image(path)
            if not mask.any():
                raise ValueError("masque vide après prétraitement")
            shape_rows.append(extract_shape_features(mask))
            skeleton_rows.append(extract_skeleton_features(mask))
            labels.append(class_from_filename(path))
            relpaths.append(str(path))
        except Exception as exc:
            errors.append((str(path), str(exc)))
    if not shape_rows:
        raise RuntimeError("Aucune image n'a pu être indexée")
    return (np.vstack(shape_rows), np.vstack(skeleton_rows),
            np.asarray(labels), np.asarray(relpaths), errors)


def save_index(output_path, shape, skeleton, labels, paths):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, shape=shape, skeleton=skeleton,
                        labels=labels, paths=paths)


def save_feature_table(output_csv, shape, skeleton, labels, paths):
    data = {"path": paths, "label": labels}
    for i in range(shape.shape[1]):
        data[f"shape_{i+1}"] = shape[:, i]
    for i in range(skeleton.shape[1]):
        data[f"skeleton_{i+1}"] = skeleton[:, i]
    pd.DataFrame(data).to_csv(output_csv, index=False)
