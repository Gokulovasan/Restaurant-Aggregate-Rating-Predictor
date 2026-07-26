"""
Cognifyz Technologies - Machine Learning Internship
Task 3: Cuisine Classification

Trains a classifier to predict a restaurant's primary cuisine from its
non-cuisine attributes (city, cost, price range, votes, services, rating).
"""

import argparse
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

FEATURES = ["City_enc", "Average Cost for two", "Price range", "Votes",
            "Has Table booking", "Has Online delivery", "Aggregate rating"]


def load_and_prepare(path: str, top_k: int):
    df = pd.read_csv(path)
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")
    df["Primary Cuisine"] = df["Cuisines"].apply(lambda x: x.split(",")[0].strip())

    top_cuisines = df["Primary Cuisine"].value_counts().nlargest(top_k).index
    df = df[df["Primary Cuisine"].isin(top_cuisines)].copy()

    df["Has Table booking"] = (df["Has Table booking"] == "Yes").astype(int)
    df["Has Online delivery"] = (df["Has Online delivery"] == "Yes").astype(int)

    city_encoder = LabelEncoder()
    df["City_enc"] = city_encoder.fit_transform(df["City"])

    return df, list(top_cuisines)


def train_and_evaluate(df, test_size=0.2, seed=42):
    X = df[FEATURES]
    y = df["Primary Cuisine"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=300, max_depth=None,
                                  class_weight="balanced", random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return clf, X_test, y_test, y_pred


def main():
    parser = argparse.ArgumentParser(description="Restaurant cuisine classifier")
    parser.add_argument("--data", default="Dataset.csv")
    parser.add_argument("--top-k", type=int, default=10,
                         help="Number of most common cuisines to classify between")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    df, cuisine_labels = load_and_prepare(args.data, args.top_k)
    print(f"Training on {len(df)} restaurants across the top {args.top_k} cuisines:")
    print(df["Primary Cuisine"].value_counts().to_string())

    clf, X_test, y_test, y_pred = train_and_evaluate(df, args.test_size)

    baseline_acc = y_test.value_counts(normalize=True).iloc[0]
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\nMajority-class baseline accuracy: {baseline_acc:.3f} (always predicting the top cuisine)")
    print(f"Model accuracy: {acc:.3f}")
    print(f"Precision (macro/weighted): {prec_macro:.3f} / {prec_weighted:.3f}")
    print(f"Recall    (macro/weighted): {rec_macro:.3f} / {rec_weighted:.3f}")

    report = classification_report(y_test, y_pred, zero_division=0)
    print("\nPer-cuisine performance:")
    print(report)
    with open("task3_classification_report.txt", "w") as f:
        f.write(report)

    # Feature importance - what drives the predictions
    importances = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("Feature importance:")
    print(importances.round(3).to_string())

    cm = confusion_matrix(y_test, y_pred, labels=sorted(y_test.unique()))
    pd.DataFrame(cm, index=sorted(y_test.unique()), columns=sorted(y_test.unique())) \
        .to_csv("task3_confusion_matrix.csv")
    print("\nSaved -> task3_classification_report.txt, task3_confusion_matrix.csv")


if __name__ == "__main__":
    main()
