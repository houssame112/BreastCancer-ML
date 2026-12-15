import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def figures(train, predictions, folder):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    labels = ["Bénigne", "Maligne"]
    for ax, col in zip(axes, ["mean radius", "mean texture", "mean area"]):
        sns.boxplot(data=train, x=train.maligne.map(dict(enumerate(labels))), y=col,
                    order=labels, color="#53bfba", ax=ax)
        ax.set_xlabel("")
    fig.savefig(folder / "distributions.png", dpi=140)
    means = train.filter(regex="^mean ").copy()
    means.columns = means.columns.str[5:]
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    sns.heatmap(means.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    fig.savefig(folder / "correlations.png", dpi=140)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    y = predictions["réel"]
    ConfusionMatrixDisplay.from_predictions(y, predictions["prédit"], display_labels=labels,
                                           ax=left, colorbar=False, cmap="GnBu")
    left.set(xlabel="Classe prédite", ylabel="Classe observée")
    RocCurveDisplay.from_predictions(y, predictions.score, ax=right, plot_chance_level=True,
                                    name="Test")
    right.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs")
    fig.savefig(folder / "evaluation.png", dpi=150)
    plt.close("all")
