"""Tableau de bord local du mini-projet."""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
LABELS = {0: "Bénigne", 1: "Maligne"}
st.set_page_config(page_title="Wisconsin | Classification", layout="wide")
st.caption("DATA MINING   /   WISCONSIN DIAGNOSTIC")
st.title("Classification des tumeurs mammaires")
st.caption("Étude pédagogique sur des données publiques. Aucun usage diagnostique.")
if not (RESULTS / "figures/evaluation.png").exists():
    st.info("Exécutez python -m src.train à la racine du projet puis actualisez la page.")
    st.stop()

cv = pd.read_csv(TABLES / "validation.csv")
metrics = json.loads((RESULTS / "metrics/test.json").read_text())
winner = cv.iloc[0]
st.subheader(f"{winner['Modèle']} · {winner['Réglage']}  |  Test indépendant")
for column, (label, key) in zip(st.columns(4), [
    ("Exactitude", "accuracy"), ("F1", "f1"), ("Rappel · maligne", "recall"), ("Précision · maligne", "precision")
]):
    column.metric(label, f"{metrics[key]:.2%}".replace(".", ","), border=True)

summary, explore, models, cases = st.tabs(["Bilan", "Exploration", "Comparaison", "Observations"])
with summary:
    st.write(f"Le modèle retrouve **{metrics['tp']} cas malins sur {metrics['tp'] + metrics['fn']}**. "
             f"Il manque {metrics['fn']} cas malins et produit {metrics['fp']} fausse(s) alerte(s).")
    st.image(str(RESULTS / "figures/evaluation.png"), width="stretch")
    st.caption("La diagonale de la matrice correspond aux bonnes réponses. La courbe ROC compare les seuils de décision.")
with explore:
    train = pd.read_csv(ROOT / "data/processed/train.csv", index_col="id")
    features = train.columns.drop("maligne").tolist()
    st.write(f"{len(train)} observations d’entraînement · {len(features)} mesures · "
             f"{train.maligne.sum()} cas malins")
    left, right = st.columns(2)
    x = left.selectbox("Axe horizontal", features)
    y = right.selectbox("Axe vertical", features, index=1)
    chart = px.scatter(train.assign(Classe=train.maligne.map(LABELS)), x=x, y=y,
                       color="Classe", symbol="Classe", opacity=0.75,
                       color_discrete_map={"Bénigne": "#00857c", "Maligne": "#ce5431"})
    st.plotly_chart(chart, width="stretch")
    with st.expander("Corrélations des dix mesures moyennes"):
        st.image(str(RESULTS / "figures/correlations.png"))
with models:
    st.write("Validation croisée stratifiée sur cinq plis. Le classement utilise le F1 moyen de la classe maligne.")
    all_rows = st.checkbox("Afficher tous les réglages")
    view = cv if all_rows else cv.drop_duplicates("Modèle")
    if not all_rows:
        st.plotly_chart(px.bar(view, x="f1", y="Modèle", orientation="h", range_x=[0, 1],
                               text_auto=".3f", color_discrete_sequence=["#00857c"])
                        .update_yaxes(autorange="reversed"), width="stretch")
    st.dataframe(view.round(4), hide_index=True, width="stretch")
    st.download_button("Télécharger les résultats CSV", (TABLES / "validation.csv").read_bytes(),
                       "validation.csv", "text/csv")
with cases:
    test = pd.read_csv(ROOT / "data/processed/test.csv", index_col="id")
    pred = pd.read_csv(TABLES / "predictions.csv", index_col="id")
    errors = st.checkbox("Limiter aux erreurs", value=True)
    subset = pred[pred["réel"] != pred["prédit"]] if errors else pred
    if subset.empty:
        st.info("Aucune erreur dans cette sélection.")
    else:
        row = st.selectbox("Identifiant de l’observation", subset.index.tolist())
        model = joblib.load(ROOT / "models/pipeline.joblib")
        sample = test.loc[[row], features]
        prediction = model.predict(sample)[0]
        st.write(f"Classe observée **{LABELS[test.loc[row, 'maligne']]}** · "
                 f"Classe prédite **{LABELS[prediction]}**")
        st.dataframe(pd.DataFrame({"Mesure": sample.iloc[0], "Médiane d’entraînement": train[features].median()}),
                     width="stretch")
