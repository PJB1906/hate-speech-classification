import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import load_dataset, CLASS_NAMES

LABEL_ORDER = ["hate_speech", "offensive_language", "neither"]


def main():
    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_tweet"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), min_df=2, stop_words="english"
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", C=1.0
        ),
        "linear_svc": LinearSVC(class_weight="balanced", C=1.0),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        report = classification_report(
            y_test, preds, labels=LABEL_ORDER, output_dict=True
        )
        results[name] = report
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, labels=LABEL_ORDER))

        cm = confusion_matrix(y_test, preds, labels=LABEL_ORDER)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER,
        )
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        plt.savefig(f"results/confusion_matrix_{name}.png", dpi=150)
        plt.close()

    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved confusion matrices and metrics.json to results/")


if __name__ == "__main__":
    main()
