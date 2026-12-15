# Classification des tumeurs mammaires · Wisconsin Diagnostic

Mini-projet de data mining, thème « Médecine, santé et bien-être ». L’objectif est de prédire la classe fournie dans le jeu de données et de mesurer l’effet du prétraitement sur cette classification supervisée.

**[Rapport illustré à ouvrir dans un navigateur](docs/analyse.html)** · [Notebook exécuté](notebooks/analyse.ipynb) · [Synthèse des résultats](docs/rapport.md)

## Lancer le tableau de bord

Depuis la racine du projet sous Windows avec PowerShell, si le dossier `.venv` est déjà installé, exécuter uniquement la dernière commande. Les résultats et le modèle sont fournis.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrir l’adresse locale affichée par Streamlit. L’onglet **Observations** montre par défaut les trois erreurs du jeu de test. Décocher le filtre pour rejouer la prédiction sur l’une des 114 lignes. L’application utilise uniquement le jeu public.

## Reproduire l’étude

Environnement testé avec Python 3.13.6 et scikit-learn 1.10.0. Les dépendances directes figurent dans `requirements.txt` et les versions de référence dans `requirements-lock.txt`. Les données sont incluses dans scikit-learn. Aucun téléchargement de données ni clé API ne sont nécessaires.

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jupyterlab notebooks/analyse.ipynb
```

La première commande régénère les données, tableaux, métriques, figures et modèle. Les tests vérifient la séparation des données, la sélection du modèle, les prédictions et les interactions avec le tableau de bord. Le notebook réutilise les fonctions du projet. Pour actualiser le rapport après modification, exécuter toutes les cellules, enregistrer puis lancer `python -m nbconvert --to html --output-dir docs notebooks/analyse.ipynb` dans l’environnement activé.

## Organisation

- `src/train.py` charge les données, effectue la séparation, sélectionne le modèle et évalue le test.
- `src/plots.py` génère les trois illustrations dans `results/figures/`.
- `data/raw/wisconsin.csv` contient les 30 variables originales et la cible recodée. La colonne id correspond à l’index de ligne et ne participe jamais à l’apprentissage.
- `data/processed/` contient les partitions avant standardisation. Le pipeline ajuste les transformations à chaque pli.
- `models/pipeline.joblib` contient le prétraitement et le classifieur ajustés. Charger uniquement des fichiers joblib de confiance.
- `results/tables/` contient les statistiques descriptives, les 20 configurations et les prédictions individuelles. Le fichier `results/metrics/test.json` rassemble les scores finaux.

**Source** — Wolberg, Street et Mangasarian, [Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository](https://doi.org/10.24432/C5DW2B), via `sklearn.datasets.load_breast_cancer`. [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nous avons recodé la cible, ajouté un index et séparé les observations en deux partitions.

Ce projet pédagogique ne fournit aucun diagnostic médical.
