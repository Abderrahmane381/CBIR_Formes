
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from src.search import CBIRSystem
from src.evaluation import evaluate_matrix


ROOT = Path(__file__).resolve().parent
INDEX_FILE = ROOT / "database" / "features.npz"


def main():

    parser = argparse.ArgumentParser(
        description="CBIR par descripteurs de forme et squelette"
    )

    parser.add_argument(
        "--query",
        default=None,
        help="Chemin de l'image requete"
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Nombre de resultats"
    )

    args = parser.parse_args()

    # 1. Charger l'index existant
    print("\n=== 1. CHARGEMENT DE L'INDEX ===")

    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            "Index introuvable. Executez d'abord : python build_index.py"
        )

    data = np.load(INDEX_FILE)

    shape = data["shape"]
    skeleton = data["skeleton"]
    labels = data["labels"]
    paths = data["paths"]

    print(f"Images indexees : {len(paths)}")
    print(f"Descripteurs forme : {shape.shape[1]}")
    print(f"Descripteurs squelette : {skeleton.shape[1]}")
    print(f"Descripteurs combines : {shape.shape[1] + skeleton.shape[1]}")

    # 2. Evaluation comparative
    print("\n=== 2. EVALUATION COMPARATIVE ===")

    configurations = {
        "Forme/contour": shape,
        "Squelette": skeleton,
        "Combine": np.hstack([shape, skeleton]),
    }

    summaries = []

    for name, matrix in configurations.items():

        summary, details = evaluate_matrix(
            matrix, labels, paths, ks=(5, 10)
        )

        summaries.append({
            "Representation": name,
            **summary
        })

        output_name = (
            name.lower()
            .replace("/", "_")
            .replace("é", "e")
        )

        pd.DataFrame(details).to_csv(
            ROOT / "results" / f"evaluation_{output_name}.csv",
            index=False
        )

        print(
            f"{name:18s} | "
            f"P@5={summary['P@5']:.4f} | "
            f"P@10={summary['P@10']:.4f} | "
            f"MAP={summary['MAP']:.4f} | "
            f"requetes={summary['evaluated_queries']}"
        )

    pd.DataFrame(summaries).to_csv(
        ROOT / "results" / "comparaison.csv",
        index=False
    )

    print("\nTableau enregistre : results/comparaison.csv")

    # 3. Recherche par image requete
    if args.query:

        print("\n=== 3. RECHERCHE PAR IMAGE REQUETE ===")

        system = CBIRSystem(
            shape, skeleton, labels, paths
        )

        for mode in ("shape", "skeleton", "combined"):

            print(f"\n--- {mode.upper()} ---")

            results = system.search(
                args.query,
                mode=mode,
                top_k=args.topk,
                exclude_path=str(Path(args.query).resolve())
            )

            for rank, (path, label, distance) in enumerate(
                results, 1
            ):
                print(
                    f"{rank:2d}. classe={label:12s} "
                    f"distance={distance:.4f} | {path}"
                )

    print("\nTermine. Index charge depuis database/features.npz.")


if __name__ == "__main__":
    main()
