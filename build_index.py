
from pathlib import Path

from src.indexing import (
    build_index,
    save_index,
    save_feature_table
)


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "Formes"
DATABASE_DIR = BASE_DIR / "database"
RESULTS_DIR = BASE_DIR / "results"

INDEX_FILE = DATABASE_DIR / "features.npz"
CSV_FILE = RESULTS_DIR / "features.csv"


def main():

    print("\n====================================")
    print("       INDEXATION DU DATASET CBIR")
    print("====================================")

    # 1. Construire les vecteurs de caracteristiques
    print("\n1. Lecture et extraction des images...")

    shape, skeleton, labels, paths, errors = build_index(
        DATASET_DIR
    )

    # 2. Construire le vecteur combine
    combined = __import__("numpy").concatenate(
        [shape, skeleton],
        axis=1
    )

    # 3. Creer les dossiers de sortie
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 4. Enregistrer l'index
    save_index(
        INDEX_FILE,
        shape,
        skeleton,
        labels,
        paths
    )

    # 5. Enregistrer le tableau CSV
    save_feature_table(
        CSV_FILE,
        shape,
        skeleton,
        labels,
        paths
    )

    # 6. Afficher le bilan
    print("\n====================================")
    print("          INDEXATION TERMINEE")
    print("====================================")

    print(f"Images indexees : {len(paths)}")
    print(f"Descripteurs forme : {shape.shape[1]}")
    print(f"Descripteurs squelette : {skeleton.shape[1]}")
    print(f"Descripteurs combines : {combined.shape[1]}")

    print(f"\nIndex NPZ : {INDEX_FILE}")
    print(f"Tableau CSV : {CSV_FILE}")

    if errors:
        print(f"\nImages non indexees : {len(errors)}")
        for path, error in errors:
            print(f"- {path}: {error}")
    else:
        print("\nToutes les images ont ete indexees avec succes.")


if __name__ == "__main__":
    main()
