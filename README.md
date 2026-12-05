# CBIR --- Recherche d'images par descripteurs de forme

Projet de **Content-Based Image Retrieval (CBIR)** : retrouver, à partir
d'une image requête, les images visuellement les plus proches dans une
base d'images binaires, en utilisant uniquement des caractéristiques de
forme et de squelette.

Le projet propose trois représentations : 1. **Forme / contour** : 13
caractéristiques. 2. **Squelette** : 12 caractéristiques. 3.
**Combinaison** : concaténation des deux vecteurs, soit 25
caractéristiques.

Les recherches utilisent la **distance euclidienne** après
standardisation des caractéristiques.

------------------------------------------------------------------------

## 1. Fonctionnalités

-   Prétraitement des images binaires.
-   Extraction de 13 descripteurs de forme et de contour.
-   Extraction de 12 descripteurs de squelette.
-   Construction et sauvegarde d'un index de caractéristiques.
-   Recherche des `k` images les plus similaires à une image requête.
-   Comparaison des trois représentations.
-   Évaluation avec **P@5**, **P@10** et **MAP**, selon un protocole
    Leave-One-Out.
-   Interface Web Streamlit pour lancer une recherche et visualiser les
    résultats.

## 2. Organisation du projet

L'arborescence attendue est la suivante :

``` text
CBIR_Formes/
│
├── Formes/                       # Dataset d’images binaires fourni
│   ├── apple-1.jpg
│   ├── apple-2.jpg
│   └── ...
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # Prétraitement des images
│   ├── shape_features.py         # 13 descripteurs de forme/contour
│   ├── skeleton_features.py      # 12 descripteurs de squelette
│   ├── indexing.py               # Construction et sauvegarde de l’index
│   ├── search.py                 # Recherche par distance euclidienne
│   └── evaluation.py              # P@k, AP et MAP
│
├── database/
│   └── features.npz              # Index généré
│
├── results/
│   ├── features.csv              # Vecteurs de caractéristiques
│   ├── comparaison.csv           # Résumé des métriques
│   └── evaluation_*.csv          # Détails par requête
│
├── build_index.py                # Création de l’index
├── main.py                       # Évaluation et recherche en terminal
├── app.py                        # Interface Web Streamlit
└── README.md
```

Les dossiers `database/` et `results/` ainsi que leurs fichiers sont
générés par les scripts. Si le dossier `Formes/` n'est pas présent,
placez-y le dataset fourni avant de commencer.

## 3. Prérequis

-   Python **3.10 ou plus récent** recommandé.
-   `pip`.
-   Le dossier du dataset `Formes/`.

Les bibliothèques Python utilisées sont : - NumPy - Pandas - OpenCV -
scikit-image - scikit-learn - Streamlit - Pillow

## 4. Installation

Ouvrez un terminal dans le dossier racine `CBIR_Formes`.

### Windows (PowerShell ou terminal VS Code)

``` powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy pandas opencv-python scikit-image scikit-learn streamlit pillow
```

Si l'activation PowerShell est bloquée, utilisez le terminal **Git
Bash** :

``` bash
python -m venv venv
source venv/Scripts/activate
python -m pip install --upgrade pip
pip install numpy pandas opencv-python scikit-image scikit-learn streamlit pillow
```

### Linux / macOS

``` bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install numpy pandas opencv-python scikit-image scikit-learn streamlit pillow
```

## 5. Préparer la base de caractéristiques

Après avoir placé les images dans `Formes/`, lancez :

``` bash
python build_index.py
```

Ce script : 1. parcourt les images du dataset ; 2. applique le
prétraitement ; 3. extrait les vecteurs de forme et de squelette ; 4.
associe chaque image à sa classe à partir de son nom ; 5. sauvegarde
l'index et le tableau CSV.

Fichiers générés : - `database/features.npz` : matrices de
caractéristiques, classes et chemins ; - `results/features.csv` :
tableau lisible des caractéristiques.

Le nom des fichiers doit suivre la convention `classe-numero.extension`
(exemple : `apple-1.jpg`). La classe est le nom situé avant le dernier
tiret.

**Important :** relancez `python build_index.py` si vous ajoutez,
supprimez ou modifiez des images dans `Formes/`.

## 6. Lancer le programme en terminal

Pour évaluer les trois représentations et rechercher les images
similaires à une image requête :

``` bash
python main.py --query Formes/apple-1.jpg --topk 5
```

Paramètres : - `--query` : chemin de l'image requête ; - `--topk` :
nombre de résultats à afficher.

Le programme affiche : - le nombre d'images indexées ; - le nombre de
caractéristiques par représentation ; - P@5, P@10 et MAP pour chaque
représentation ; - les images retrouvées, leur classe et leur distance.

Les résultats d'évaluation sont enregistrés dans
`results/comparaison.csv` et dans les fichiers
`results/evaluation_*.csv`.

Pour utiliser une autre image, remplacez `Formes/apple-1.jpg` par son
chemin.

## 7. Lancer l'interface Web

L'interface Streamlit permet de : - choisir une image déjà présente dans
la base ou importer une image ; - choisir la représentation **Forme /
contour**, **Squelette** ou **Combinaison** ; - choisir le nombre de
résultats ; - visualiser les images retrouvées, leur classe et leur
distance ; - consulter le tableau et le graphique de comparaison des
métriques.

Lancez l'interface depuis le dossier racine :

``` bash
streamlit run app.py
```

Streamlit ouvre l'interface dans le navigateur. Pour afficher les
métriques dans l'interface, exécutez d'abord `python main.py` afin de
générer `results/comparaison.csv`.

## 8. Prétraitement appliqué

Le fichier `src/preprocessing.py` applique les opérations suivantes :

1.  Lecture de l'image en niveaux de gris.
2.  Seuillage automatique d'Otsu pour obtenir un masque binaire.
3.  Vérification de la polarité à partir des pixels du bord, afin
    d'obtenir une silhouette blanche sur fond noir.
4.  Ouverture morphologique avec un noyau `3 × 3` pour réduire les
    petits bruits.
5.  Conservation de la plus grande composante connexe, en supposant
    qu'une image contient une silhouette principale.

Ces opérations visent à obtenir des masques propres et cohérents avant
l'extraction des caractéristiques.

## 9. Descripteurs utilisés

### 9.1 Forme et contour --- 13 valeurs

-   Aire relative.
-   Périmètre normalisé.
-   Circularité.
-   Rapport largeur / hauteur.
-   Extent (proportion de la boîte englobante occupée).
-   Solidity (rapport entre l'aire de la forme et celle de son enveloppe
    convexe).
-   Sept moments de Hu, transformés par logarithme signé.

### 9.2 Squelette --- 12 valeurs

-   Longueur normalisée du squelette.
-   Nombre normalisé d'extrémités.
-   Nombre normalisé de jonctions.
-   Nombre d'Euler.
-   Histogramme des orientations des liens du squelette en huit
    intervalles.

Le squelette est obtenu avec `skeletonize` de scikit-image.

## 10. Recherche et distance

Les vecteurs sont standardisés pour rendre les caractéristiques
comparables malgré leurs échelles différentes. La recherche calcule
ensuite la distance euclidienne entre le vecteur de l'image requête et
ceux de la base.

Les trois modes sont : - `shape` : 13 valeurs de forme/contour ; -
`skeleton` : 12 valeurs de squelette ; - `combined` : concaténation des
25 valeurs.

Les résultats sont triés par distance croissante : une distance plus
faible indique un vecteur plus proche selon la représentation utilisée.

## 11. Évaluation

L'évaluation utilise un protocole **Leave-One-Out** : chaque image est
prise successivement comme requête et exclue des images candidates. Pour
chaque requête, la standardisation est calculée à partir des autres
images, puis la requête est transformée avec ces mêmes statistiques.

Une image est considérée pertinente si elle appartient à la même classe
que la requête. La classe est déduite du nom du fichier.

Métriques : - **P@5** : proportion d'images pertinentes parmi les cinq
premiers résultats. - **P@10** : proportion d'images pertinentes parmi
les dix premiers résultats. - **AP** : précision moyenne pour une
requête. - **MAP** : moyenne des AP sur toutes les requêtes évaluables.

Si une classe ne contient qu'une seule image, cette image ne possède
aucun autre exemple pertinent : elle est donc ignorée dans le calcul de
la MAP et des précisions moyennes. Dans le dataset utilisé, cela
explique pourquoi 179 requêtes sur 180 sont évaluées.

## 12. Fichiers importants

  -----------------------------------------------------------------------
  Fichier                             Rôle
  ----------------------------------- -----------------------------------
  `build_index.py`                    Extrait et sauvegarde les
                                      caractéristiques

  `main.py`                           Évalue les méthodes et effectue une
                                      recherche en terminal

  `app.py`                            Interface Web Streamlit

  `database/features.npz`             Index des caractéristiques

  `results/features.csv`              Caractéristiques sous forme de
                                      tableau

  `results/comparaison.csv`           Résumé comparatif des métriques

  `src/search.py`                     Recherche par similarité

  `src/evaluation.py`                 Calcul des métriques
  -----------------------------------------------------------------------

## 13. Dépannage

**Erreur : index introuvable**

Lancez d'abord :

``` bash
python build_index.py
```

**Erreur : dataset introuvable ou aucune image indexée**

Vérifiez que le dossier `Formes/` existe à la racine du projet et
contient des images prises en charge (`.jpg`, `.jpeg`, `.png`, `.bmp`,
`.tif`, `.tiff`).

**Erreur : module introuvable**

Vérifiez que l'environnement virtuel est activé, puis réinstallez les
dépendances avec la commande `pip install` de la section Installation.

**Les métriques ne s'affichent pas dans l'interface**

Lancez :

``` bash
python main.py
```

Puis actualisez l'interface Streamlit.

------------------------------------------------------------------------

## 14. Résumé rapide des commandes

``` bash
# 1. Créer et activer l'environnement virtuel (voir section Installation)
# 2. Installer les dépendances (voir section Installation)

# 3. Construire l'index (à faire une première fois ou après modification du dataset)
python build_index.py

# 4. Évaluer et lancer une recherche dans le terminal
python main.py --query Formes/apple-1.jpg --topk 5

# 5. Lancer l'interface Web
streamlit run app.py
```
