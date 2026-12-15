"""Entraînement et évaluation du modèle Wisconsin Diagnostic."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn import metrics as m
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LABELS = ["Bénigne", "Maligne"]


def dataset():
    source = load_breast_cancer(as_frame=True)
    frame = source.data.copy()
    frame["maligne"] = (source.target == list(source.target_names).index("malignant")).astype(int)
    if frame.isna().any().any() or frame.duplicated().any():
        raise ValueError("Vérifier les valeurs manquantes et les doublons.")
    return frame


def split(frame):
    return train_test_split(frame, test_size=0.2, random_state=SEED, stratify=frame.maligne)


def compare(x, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {k: k for k in ("f1", "recall", "accuracy", "roc_auc")}
    scoring["precision"] = m.make_scorer(m.precision_score, zero_division=0)
    candidates = [
        ("Majorité", DummyClassifier(strategy="most_frequent"), False, {}),
        ("Régression logistique", LogisticRegression(max_iter=5000), True, {"alpha": [100, 10, 1, 0.1]}),
        ("KNN", KNeighborsClassifier(), False, {"n_neighbors": [5]}),
        ("KNN", KNeighborsClassifier(), True, {"n_neighbors": [3, 5, 7, 11, 15]}),
        ("SVM RBF", SVC(), True, {"C": [0.1, 1, 10, 100]}),
        ("Arbre", DecisionTreeClassifier(random_state=SEED), False, {"max_depth": [3, 5, None]}),
        ("Forêt aléatoire", RandomForestClassifier(n_estimators=150, random_state=SEED),
         False, {"max_depth": [5, None]}),
    ]
    rows, best_score, best = [], -1, None
    for name, model, scale, grid in candidates:
        pipe = Pipeline([("scale", StandardScaler() if scale else "passthrough"), ("model", model)])
        search = GridSearchCV(pipe, {"model__" + k: v for k, v in grid.items()},
                              scoring=scoring, refit="f1", cv=folds, error_score="raise")
        search.fit(x, y)
        if search.best_score_ > best_score:
            best_score, best = search.best_score_, search.best_estimator_
        result = search.cv_results_
        for i, params in enumerate(result["params"]):
            settings = ", ".join(f"{k[7:]}={v}" for k, v in params.items())
            rows.append({"Modèle": name, "Réglage": settings or "défaut",
                         "Standardisé": "oui" if scale else "non",
                         **{k: result[f"mean_test_{k}"][i] for k in scoring},
                         "écart_type_f1": result["std_test_f1"][i]})
    return pd.DataFrame(rows).sort_values("f1", ascending=False, kind="stable"), best


def evaluate(model, x, y):
    pred = model.predict(x)
    score = (model.decision_function(x) if hasattr(model, "decision_function")
             else model.predict_proba(x)[:, 1])
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, pred, labels=[0, 1]).ravel())
    metrics = dict(f1=m.f1_score(y, pred), recall=m.recall_score(y, pred),
                   precision=m.precision_score(y, pred, zero_division=0),
                   accuracy=m.accuracy_score(y, pred), roc_auc=m.roc_auc_score(y, score),
                   specificity=tn / (tn + fp), tn=tn, fp=fp, fn=fn, tp=tp)
    return metrics, pd.DataFrame({"réel": y, "prédit": pred, "score": score})


def main(root=ROOT):
    results = root / "results"
    for folder in ("data/raw", "data/processed", "models", "results/metrics", "results/tables", "results/figures"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    frame = dataset()
    train, test = split(frame)
    for path, data in [("raw/wisconsin", frame), ("processed/train", train), ("processed/test", test)]:
        data.to_csv(root / f"data/{path}.csv", index_label="id")
    train.describe().T.to_csv(results / "tables/statistiques.csv")
    with threadpool_limits(limits=1):
        table, model = compare(train.drop(columns="maligne"), train.maligne)
        metrics, predictions = evaluate(model, test.drop(columns="maligne"), test.maligne)
    table.to_csv(results / "tables/validation.csv", index=False)
    predictions.to_csv(results / "tables/predictions.csv", index_label="id")
    (results / "metrics/test.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    joblib.dump(model, root / "models/pipeline.joblib", compress=3)
    print(table.head().to_string(index=False))
    print(metrics)
    from src.plots import figures
    figures(train, predictions, results / "figures")


if __name__ == "__main__":
    main()
