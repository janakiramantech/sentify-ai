
import json
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/cleaned_sentiment.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

LABELS = ["negative", "neutral", "positive"]

RANDOM_STATE = 42


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    print("\n" + "=" * 60)
    print("SENTIFY AI - MACHINE LEARNING TRAINING")
    print("=" * 60)

    # ======================================
    # LOAD DATASET
    # ======================================

    print("\nLoading cleaned dataset...")

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(
        subset=["cleaned_text", "sentiment"]
    )

    df = df[df["sentiment"].isin(LABELS)]

    df = df[
        df["cleaned_text"].str.strip() != ""
    ]

    print("Total records:", len(df))

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    X = df["cleaned_text"]
    y = df["sentiment"]

    # ======================================
    # TRAIN-TEST SPLIT
    # ======================================

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # ======================================
    # MACHINE LEARNING MODELS
    # ======================================

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Multinomial Naive Bayes": MultinomialNB(
            alpha=0.5
        ),

        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000
            ),
            method="sigmoid",
            cv=3
        )

    }

    filenames = {
        "Logistic Regression": "logistic_regression.pkl",
        "Multinomial Naive Bayes": "naive_bayes.pkl",
        "Linear SVM": "linear_svm.pkl"
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    trained_models = {}

    best_model_name = None
    best_cv_score = -1

    # ======================================
    # TRAIN AND EVALUATE EACH MODEL
    # ======================================

    for name, classifier in models.items():

        print("\n" + "=" * 60)
        print("Training:", name)
        print("=" * 60)

        start_time = time.time()

        # TF-IDF + classifier pipeline
        pipeline = Pipeline([

            (
                "tfidf",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True
                )
            ),

            ("classifier", classifier)

        ])

        # Cross-validation on training data
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1
        )

        mean_cv_score = cv_scores.mean()

        print(
            "Cross-validation Macro F1:",
            round(mean_cv_score, 4)
        )

        # Train on complete training set
        pipeline.fit(X_train, y_train)

        # Predict test dataset
        predictions = pipeline.predict(X_test)

        elapsed_time = time.time() - start_time

        # ==================================
        # EVALUATION METRICS
        # ==================================

        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        results.append({

            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "Weighted F1": weighted_f1,
            "CV Macro F1": mean_cv_score,
            "Training Time": elapsed_time

        })

        trained_models[name] = pipeline

        print(f"\nAccuracy : {accuracy:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall   : {recall:.2%}")
        print(f"Macro F1 : {f1:.2%}")
        print(f"Time     : {elapsed_time:.2f} seconds")

        # ==================================
        # CLASSIFICATION REPORT
        # ==================================

        report = classification_report(
            y_test,
            predictions,
            labels=LABELS,
            zero_division=0
        )

        print("\nClassification Report:")
        print(report)

        safe_name = name.lower().replace(" ", "_")

        report_path = (
            REPORT_DIR /
            f"{safe_name}_classification_report.txt"
        )

        report_path.write_text(
            report,
            encoding="utf-8"
        )

        # ==================================
        # CONFUSION MATRIX
        # ==================================

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=LABELS
        )

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Purples",
            xticklabels=LABELS,
            yticklabels=LABELS
        )

        plt.title(f"{name} - Confusion Matrix")
        plt.xlabel("Predicted Sentiment")
        plt.ylabel("Actual Sentiment")

        plt.tight_layout()

        plt.savefig(
            REPORT_DIR /
            f"{safe_name}_confusion_matrix.png",
            dpi=200
        )

        plt.close()

        # ==================================
        # SAVE TRAINED MODEL
        # ==================================

        joblib.dump(
            pipeline,
            MODEL_DIR / filenames[name]
        )

        print("\nModel saved successfully!")

        # Select best model using CV only
        if mean_cv_score > best_cv_score:

            best_cv_score = mean_cv_score
            best_model_name = name

    # ======================================
    # SAVE BEST MODEL
    # ======================================

    best_model = trained_models[best_model_name]

    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.pkl"
    )

    # ======================================
    # SAVE MODEL COMPARISON RESULTS
    # ======================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "CV Macro F1",
        ascending=False
    )

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    best_result = results_df.iloc[0]

    metadata = {

        "best_model": best_model_name,
        "accuracy": float(best_result["Accuracy"]),
        "precision": float(best_result["Precision"]),
        "recall": float(best_result["Recall"]),
        "f1_score": float(best_result["F1 Score"]),
        "cv_macro_f1": float(best_cv_score),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "total_records": len(df),
        "sentiment_classes": LABELS

    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    # ======================================
    # MODEL COMPARISON CHART
    # ======================================

    chart_data = results_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ]

    ax = chart_data.plot(
        kind="bar",
        figsize=(12, 7),
        color=[
            "#8B5CF6",
            "#22C55E",
            "#0EA5E9",
            "#F59E0B"
        ]
    )

    plt.title("Sentify AI - ML Model Comparison")
    plt.ylabel("Score")
    plt.xlabel("Machine Learning Model")
    plt.ylim(0, 1.10)
    plt.xticks(rotation=0)
    plt.legend(loc="upper right")

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=8
        )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "model_comparison.png",
        dpi=200
    )

    plt.close()

    # ======================================
    # FINAL RESULTS
    # ======================================

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("BEST MODEL:", best_model_name)
    print("=" * 60)

    print(f"Accuracy: {metadata['accuracy']:.2%}")
    print(f"Macro F1: {metadata['f1_score']:.2%}")
    print(f"CV Macro F1: {best_cv_score:.2%}")

    print("\nBest model saved to models/best_model.pkl")

    print("Evaluation reports saved to reports/")

    print("\nTRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
