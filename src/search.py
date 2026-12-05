from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from .preprocessing import load_binary_image
from .shape_features import extract_shape_features
from .skeleton_features import extract_skeleton_features


class CBIRSystem:
    def __init__(self, shape, skeleton, labels, paths):
        self.shape = np.asarray(shape, dtype=np.float32)
        self.skeleton = np.asarray(skeleton, dtype=np.float32)
        self.labels = np.asarray(labels)
        self.paths = np.asarray(paths)
        self.shape_scaler = StandardScaler().fit(self.shape)
        self.skeleton_scaler = StandardScaler().fit(self.skeleton)
        self.shape_z = self.shape_scaler.transform(self.shape)
        self.skeleton_z = self.skeleton_scaler.transform(self.skeleton)

    @classmethod
    def from_npz(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls(d["shape"], d["skeleton"], d["labels"], d["paths"])

    def query_vector(self, image_path):
        mask = load_binary_image(image_path)
        return (extract_shape_features(mask)[None, :],
                extract_skeleton_features(mask)[None, :])

    def search(self, image_path, mode="combined", top_k=10, exclude_path=None):
        q_shape, q_skeleton = self.query_vector(image_path)
        if mode == "shape":
            q = self.shape_scaler.transform(q_shape)
            db = self.shape_z
        elif mode == "skeleton":
            q = self.skeleton_scaler.transform(q_skeleton)
            db = self.skeleton_z
        elif mode == "combined":
            q = np.hstack([self.shape_scaler.transform(q_shape),
                           self.skeleton_scaler.transform(q_skeleton)])
            db = np.hstack([self.shape_z, self.skeleton_z])
        else:
            raise ValueError("mode doit être shape, skeleton ou combined")
        distances = pairwise_distances(q, db, metric="euclidean")[0]
        if exclude_path is not None:
            distances[self.paths == str(exclude_path)] = np.inf
        order = np.argsort(distances)[:top_k]
        return [(str(self.paths[i]), str(self.labels[i]), float(distances[i])) for i in order]
