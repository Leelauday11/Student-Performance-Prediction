import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")          # save charts to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, recall_score)
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PASS_MARK = 10          # G3 is out of 20; >= 10 means Pass
RANDOM_STATE = 42
YES_NO_COLS = ["schoolsup", "famsup", "paid", "activities",
               "nursery", "higher", "internet", "romantic"]
FEATURES = ["studytime", "failures", "absences", "G1", "G2",
            "schoolsup", "famsup", "higher", "internet",
            "Medu", "Fedu", "goout", "health"]
EARLY_FEATURES = [f for f in FEATURES if f not in ("G1", "G2")]


def load_data(path):
    df = pd.read_csv(path, sep=";")
    print(f"Loaded {path}: {df.shape[0]} rows, {df.shape[1]} columns")
    print("Missing values:", int(df.isnull().sum().sum()))
    return df


def clean_data(df):
    df = df.drop_duplicates().copy()
    df = df.fillna(df.median(numeric_only=True))
    for col in YES_NO_COLS:
        df[col] = df[col].map({"yes": 1, "no": 0})
    cap = np.percentile(df["absences"], 95)       # cap outliers
    df["absences"] = np.where(df["absences"] > cap, cap, df["absences"])
    df["result"] = np.where(df["G3"] >= PASS_MARK, 1, 0)   # 1 Pass, 0 At-Risk
    print("Class balance (1=Pass, 0=At-Risk):", df["result"].value_counts().to_dict())
    return df


def make_charts(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(); plt.hist(df["G3"], bins=15, color="steelblue", edgecolor="black")
    plt.title("Distribution of Final Grades"); plt.xlabel("G3"); plt.ylabel("Students")
    plt.savefig(f"{out_dir}/01_grade_distribution.png", dpi=150, bbox_inches="tight"); plt.close()

    plt.figure(); df.groupby("studytime")["G3"].mean().plot(kind="bar", color="seagreen")
    plt.title("Average Final Grade by Study Time"); plt.ylabel("Average G3")
    plt.savefig(f"{out_dir}/02_studytime_vs_grade.png", dpi=150, bbox_inches="tight"); plt.close()

    plt.figure(); plt.scatter(df["absences"], df["G3"], alpha=0.5)
    plt.title("Absences vs Final Grade"); plt.xlabel("Absences"); plt.ylabel("G3")
    plt.savefig(f"{out_dir}/03_absences_vs_grade.png", dpi=150, bbox_inches="tight"); plt.close()

    plt.figure(); df.groupby("failures")["G3"].mean().plot(kind="bar", color="tomato")
    plt.title("Average Final Grade by Past Failures"); plt.ylabel("Average G3")
    plt.savefig(f"{out_dir}/04_failures_vs_grade.png", dpi=150, bbox_inches="tight"); plt.close()

    plt.figure(figsize=(11, 8)); sns.heatmap(df.select_dtypes("number").corr(), cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig(f"{out_dir}/05_correlation_heatmap.png", dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved 5 charts to {out_dir}/")


def get_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE),
    }


def train_and_compare(df, features, label):
    X, y = df[features], df["result"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    scores = {}
    print(f"\n=== {label} ===")
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores[name] = (model, accuracy_score(y_test, pred),
                        recall_score(y_test, pred, pos_label=0))
        print(f"{name}: accuracy = {scores[name][1]:.3f}, "
              f"at-risk recall = {scores[name][2]:.3f}")
    best_name = max(scores, key=lambda k: scores[k][1])
    best_model = scores[best_name][0]
    return best_name, best_model, X_test, y_test


def evaluate(name, model, X_test, y_test, features, out_dir):
    pred = model.predict(X_test)
    print(f"\nBest model: {name}")
    print(classification_report(y_test, pred, target_names=["At-Risk", "Pass"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))

    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=features).sort_values()
        plt.figure(figsize=(8, 6)); imp.plot(kind="barh", color="slateblue")
        plt.title("Feature Importance"); plt.tight_layout()
        plt.savefig(f"{out_dir}/06_feature_importance.png", dpi=150); plt.close()


def reason(row):
    r = []
    if row["absences"] > 10: r.append("High absences")
    if row["failures"] >= 1: r.append("Past failures")
    if row["G2"] < 10: r.append("Low previous grade")
    if row["studytime"] <= 1: r.append("Low study time")
    return ", ".join(r) if r else "General risk"


def build_support_report(df, model_name, out_path):
    """Out-of-fold predictions for every student (no student is predicted by a
    model that saw their own label), then list the at-risk ones."""
    X, y = df[FEATURES], df["result"]
    model = get_models()[model_name]
    proba = cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1]
    report = df[["G1", "G2", "G3", "absences", "failures", "studytime"]].copy()
    report["Pass_Probability"] = proba.round(3)
    report["Prediction"] = np.where(proba >= 0.5, "Pass", "At-Risk")
    at_risk = report[report["Prediction"] == "At-Risk"].copy()
    at_risk["Support_Reason"] = at_risk.apply(reason, axis=1)
    at_risk = at_risk.sort_values("Pass_Probability")
    at_risk.index.name = "Student_ID"
    at_risk.to_csv(out_path)
    print(f"\n{len(at_risk)} of {len(df)} students flagged for support -> {out_path}")
    print(at_risk.head(10).to_string())


def main():
    parser = argparse.ArgumentParser()
    default = "data/student-mat.csv"
    if not os.path.exists(default):
        default = "data/student-mat-sample.csv"
    parser.add_argument("--data", default=default)
    args = parser.parse_args()

    for d in ("figures", "reports", "models"):
        os.makedirs(d, exist_ok=True)

    df = clean_data(load_data(args.data))
    make_charts(df, "figures")

    name, model, X_test, y_test = train_and_compare(df, FEATURES, "Full model (uses G1 and G2)")
    evaluate(name, model, X_test, y_test, FEATURES, "figures")
    joblib.dump(model, "models/student_model.pkl")

    # Early-warning version: no G1/G2, so it works before term grades exist
    train_and_compare(df, EARLY_FEATURES, "Early-warning model (no G1/G2)")

    build_support_report(df, name, "reports/students_needing_support.csv")


if __name__ == "__main__":
    main()
