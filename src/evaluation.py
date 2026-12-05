import numpy as np
from sklearn.metrics import pairwise_distances


def average_precision(relevant_flags):
    relevant_flags = np.asarray(relevant_flags, dtype=bool)
    total_relevant = int(relevant_flags.sum())
    if total_relevant == 0:
        return 0.0
    precisions = [relevant_flags[:i + 1].sum() / (i + 1)
                  for i, flag in enumerate(relevant_flags) if flag]
    return float(np.mean(precisions)) if precisions else 0.0



def evaluate_matrix(features, labels, paths, ks=(5, 10)):
    """Evaluation leave-one-out avec standardisation sans la requête."""

    aps = []
    p_at = {k: [] for k in ks}
    per_query = []

    for i in range(len(labels)):

        # Exclure la requête de la base d'apprentissage
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[i] = False

        train = features[train_mask]

        # Standardisation calculée uniquement sur les autres images
        mean = train.mean(axis=0)
        std = train.std(axis=0)
        std[std < 1e-8] = 1.0

        train_z = (train - mean) / std
        query_z = (features[i] - mean) / std

        # Distances entre la requête et les autres images
        distances = pairwise_distances(
            query_z.reshape(1, -1),
            train_z,
            metric="euclidean"
        )[0]

        train_labels = labels[train_mask]
        train_paths = paths[train_mask]

        order = np.argsort(distances)
        flags = (train_labels[order] == labels[i])

        # Ignorer les classes qui n'ont aucun autre exemple
        if not np.any(flags):
            continue

        ap = average_precision(flags)
        aps.append(ap)

        row = {
            "query": str(paths[i]),
            "class": str(labels[i]),
            "AP": ap
        }

        for k in ks:
            pk = float(flags[:k].sum() / k)
            p_at[k].append(pk)
            row[f"P@{k}"] = pk

        per_query.append(row)

    summary = {
        f"P@{k}": float(np.mean(vals))
        for k, vals in p_at.items()
    }

    summary["MAP"] = float(np.mean(aps)) if aps else 0.0
    summary["evaluated_queries"] = len(aps)

    return summary, per_query
