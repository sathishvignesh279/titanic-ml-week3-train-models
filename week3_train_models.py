"""Week 3 — Train & Compare Baseline Models on the Titanic Dataset.

Standalone script training LogisticRegression and RandomForestClassifier on the
same stratified 80/20 split, printing metrics & confusion matrices, and saving
`assets/week3_confusion_matrices.png`.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 140, "savefig.bbox": "tight"})


def main() -> None:
    df = sns.load_dataset("titanic")
    feature_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    X, y = df[feature_cols].copy(), df["survived"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), ["age", "sibsp", "parch", "fare"]),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), ["sex", "embarked"]),
        ],
        remainder="passthrough",
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest (Baseline)": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }

    rows, cms = [], {}
    for name, model in models.items():
        model.fit(X_train_proc, y_train)
        y_pred = model.predict(X_test_proc)
        cm = confusion_matrix(y_test, y_pred)
        cms[name] = (cm, accuracy_score(y_test, y_pred))
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
        })
        print(f"\n{name} Confusion Matrix [[TN, FP], [FN, TP]]:\n{cm}")

    print("\nModel Comparison Table (Unseen 20% Test Set):")
    print(pd.DataFrame(rows).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, (name, (cm, acc)) in zip(axes, cms.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred: Died (0)", "Pred: Survived (1)"],
            yticklabels=["Actual: Died (0)", "Actual: Survived (1)"],
            ax=ax, annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{name}\nAcc={acc*100:.1f}%", fontsize=11, fontweight="bold")
    fig.suptitle("Week 3 Confusion Matrices (Unseen Test Set, n=179)", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "week3_confusion_matrices.png")
    plt.close(fig)
    print(f"\nSaved confusion matrices chart to: {ASSETS_DIR / 'week3_confusion_matrices.png'}")


if __name__ == "__main__":
    main()
