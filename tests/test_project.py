import json

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.train import ROOT, dataset, evaluate, split


def test_split_and_labels():
    frame = dataset()
    train, test = split(frame)
    assert frame.shape == (569, 31)
    assert frame.maligne.value_counts().to_dict() == {0: 357, 1: 212}
    assert train.index.intersection(test.index).empty
    assert len(train) == 455 and len(test) == 114
    assert test.maligne.sum() == 42
    for name, part in [("train", train), ("test", test)]:
        exported = pd.read_csv(ROOT / f"data/processed/{name}.csv", index_col="id")
        pd.testing.assert_frame_equal(exported, part, check_names=False)


def test_selection_and_scaling():
    table = pd.read_csv(ROOT / "results/tables/validation.csv")
    assert len(table) == 20 and table.f1.is_monotonic_decreasing
    assert set(table.loc[table["Réglage"] == "n_neighbors=5", "Standardisé"]) == {"oui", "non"}
    model = joblib.load(ROOT / "models/pipeline.joblib")
    train, _ = split(dataset())
    np.testing.assert_allclose(model["scale"].mean_, train.drop(columns="maligne").mean())
    assert table.iloc[0]["Réglage"] == f"C={model['model'].C}"


def test_saved_predictions():
    model = joblib.load(ROOT / "models/pipeline.joblib")
    _, test = split(dataset())
    scores, pred = evaluate(model, test.drop(columns="maligne"), test.maligne)
    expected = json.loads((ROOT / "results/metrics/test.json").read_text())
    assert scores == pytest.approx(expected)
    saved = pd.read_csv(ROOT / "results/tables/predictions.csv", index_col="id")
    pd.testing.assert_frame_equal(pred, saved, check_names=False)
    assert (scores["fn"], scores["fp"], scores["tp"], scores["tn"]) == (3, 0, 39, 72)


def test_dashboard():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) == 4
    assert len(app.selectbox[2].options) == 3
    app.checkbox[0].check()
    app.checkbox[1].uncheck()
    app.selectbox[0].select("mean area").run()
    assert not app.exception
    assert len(app.selectbox[2].options) == 114
    assert len(app.dataframe[0].value) == 20
