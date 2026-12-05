from pathlib import Path
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from src.search import CBIRSystem

ROOT = Path(__file__).resolve().parent
INDEX_FILE = ROOT / "database" / "features.npz"
COMPARISON_FILE = ROOT / "results" / "comparaison.csv"

st.set_page_config(page_title="CBIR - Recherche par forme", page_icon="🔎", layout="wide")
st.title("🔎 Système CBIR — Recherche d’images par la forme")
st.caption("Recherche par descripteurs de forme, de squelette ou combinaison des deux.")

if not INDEX_FILE.exists():
    st.error("Index introuvable : database/features.npz. Lance d’abord : python build_index.py")
    st.stop()


@st.cache_resource
def load_system(index_path):
    data = np.load(index_path, allow_pickle=False)
    return CBIRSystem(data["shape"], data["skeleton"], data["labels"], data["paths"])


system = load_system(str(INDEX_FILE))
data = np.load(INDEX_FILE, allow_pickle=False)
paths = data["paths"].astype(str)
labels = data["labels"].astype(str)

m1, m2, m3 = st.columns(3)
m1.metric("Images indexées", len(paths))
m2.metric("Descripteurs forme", data["shape"].shape[1])
m3.metric("Descripteurs squelette", data["skeleton"].shape[1])
st.divider()

left, right = st.columns([1, 2], gap="large")
with left:
    st.subheader("1. Image requête")
    query_source = st.radio("Choisir la provenance de l’image", ["Choisir une image de la base", "Importer une image"])
    query_path = None
    exclude_path = None
    temporary_path = None

    if query_source == "Choisir une image de la base":
        choices = list(range(len(paths)))
        def display_image(i):
            return f"{Path(paths[i]).name} — classe : {labels[i]}"
        selected_index = st.selectbox("Sélectionner une image", choices, format_func=display_image)
        query_path = paths[selected_index]
        exclude_path = query_path
    else:
        uploaded = st.file_uploader("Importer une image (JPG, PNG, BMP, TIFF)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                temporary_path = tmp.name
            query_path = temporary_path

    if query_path:
        st.image(query_path, caption="Image requête", use_container_width=True)

    st.subheader("2. Paramètres de recherche")
    mode_labels = {"Forme / contour": "shape", "Squelette": "skeleton", "Combinaison": "combined"}
    selected_mode_label = st.selectbox("Vecteur de caractéristiques", list(mode_labels))
    mode = mode_labels[selected_mode_label]
    top_k = st.slider("Nombre de résultats", min_value=1, max_value=20, value=5)
    run_search = st.button("Lancer la recherche", type="primary", use_container_width=True, disabled=query_path is None)

with right:
    st.subheader("3. Images les plus similaires")
    if run_search and query_path:
        try:
            results = system.search(query_path, mode=mode, top_k=top_k, exclude_path=exclude_path)
            if not results:
                st.warning("Aucun résultat trouvé.")
            else:
                st.success(f"{len(results)} résultat(s) trouvé(s) — méthode : {selected_mode_label}")
                columns_per_row = 3
                for start in range(0, len(results), columns_per_row):
                    cols = st.columns(columns_per_row)
                    for col, (result_path, result_label, distance) in zip(cols, results[start:start + columns_per_row]):
                        with col:
                            image_path = Path(result_path)
                            if image_path.exists():
                                st.image(str(image_path), use_container_width=True)
                            else:
                                st.warning(f"Image introuvable : {image_path.name}")
                            st.markdown(f"**{image_path.name}**")
                            st.write(f"Classe : `{result_label}`")
                            st.write(f"Distance : **{distance:.4f}**")
        except Exception as exc:
            st.error(f"Erreur pendant la recherche : {exc}")
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)
    else:
        st.info("Choisis une image et les paramètres, puis clique sur « Lancer la recherche ».")

st.divider()
st.header("📊 Évaluation comparative")
st.write("Comparaison des trois représentations sur les requêtes évaluables (Leave-One-Out).")
if COMPARISON_FILE.exists():
    comparison = pd.read_csv(COMPARISON_FILE)
    preferred_columns = [c for c in ["Representation", "P@5", "P@10", "MAP", "evaluated_queries"] if c in comparison.columns]
    st.dataframe(comparison[preferred_columns], use_container_width=True, hide_index=True)
    metric_options = [c for c in ["P@5", "P@10", "MAP"] if c in comparison.columns]
    if metric_options:
        default_index = metric_options.index("MAP") if "MAP" in metric_options else 0
        chosen_metric = st.selectbox("Métrique à visualiser", metric_options, index=default_index)
        chart_data = comparison.set_index("Representation")[[chosen_metric]]
        st.bar_chart(chart_data, y=chosen_metric)
    st.caption("Les valeurs affichées proviennent de results/comparaison.csv. Relance main.py après toute modification de l’évaluation.")
else:
    st.warning("Fichier results/comparaison.csv introuvable. Lance d’abord : python main.py")

st.divider()
st.caption("CBIR par descripteurs de forme et de squelette — recherche avec distance euclidienne.")
