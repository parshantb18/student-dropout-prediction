from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

from preprocessing import create_preprocessor

ROOT = Path(__file__).resolve().parent
THRESHOLD = 0.39
MODEL_DIGEST = "ece369abc82bf56db714571c65752a62f0f9fd8f5819f7836f4ecd84a3f93965"

def load_model():
    payload = (ROOT / "best_dropout_model.pkl").read_bytes()
    if sha256(payload).hexdigest() != MODEL_DIGEST:
        raise ValueError("The local model differs from the confirmed project artifact.")
    artifact = joblib.load(BytesIO(payload))
    pipeline = artifact["model"]
    features = artifact["features"]
    if (artifact["threshold"] != THRESHOLD or list(pipeline.classes_) != [0, 1]
            or list(pipeline.feature_names_in_) != features or len(features) != 17):
        raise ValueError("The model metadata does not match the project.")
    return pipeline, features, artifact["threshold"]

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 1. Load dataset
    df = pd.read_csv(ROOT / "student_dropout_dataset_v3.csv")

    X = df.drop(columns=["Student_ID", "Dropout"])
    y = df["Dropout"]

    # 2. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 3. Define models
    models = {
        "Logistic Regression": None,

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "Optimized Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42
        )
    }

    saved_pipeline, features, threshold = load_model()
    if list(X.columns) != features:
        raise ValueError("The CSV feature order does not match the saved pipeline.")
    optimized_name = "Optimized Logistic Regression"
    models[optimized_name] = None
    saved_probabilities = saved_pipeline.predict_proba(X_test)[:, 1]

    results = []
    predictions = {}
    probabilities = {}

    # 4. Train and evaluate models
    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        if model is None:
            y_prob = saved_probabilities
            y_pred = (y_prob >= (threshold if name == optimized_name else 0.50)).astype(int)
        else:
            pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("classifier", model)
            ])
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]

        predictions[name] = y_pred
        probabilities[name] = y_prob

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
            "ROC AUC": roc_auc_score(y_test, y_prob)
        })

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            y_pred,
            target_names=["Non-Dropout", "Dropout"],
            zero_division=0
        ))

    # 5. Model comparison table
    results_df = pd.DataFrame(results)

    print("\nFinal Model Comparison:")
    print(results_df.round(4).to_string(index=False))

    # Save results
    results_df.to_csv(
        ROOT / "model_comparison_results.csv",
        index=False
    )

    # 6. Model performance comparison graph
    results_df.set_index("Model").plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    plt.title("Machine Learning Model Comparison")
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "model_comparison.png", dpi=300)
    plt.close()

    # 7. Confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for ax, (name, y_pred) in zip(
        axes.flatten(), predictions.items()
    ):

        cm = confusion_matrix(y_test, y_pred)

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Non-Dropout", "Dropout"],
            yticklabels=["Non-Dropout", "Dropout"]
        )

        ax.set_title(name)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    axes.flat[-1].set_visible(False)
    plt.suptitle("Confusion Matrices of All Models")
    plt.tight_layout()
    plt.savefig(ROOT / "confusion_matrices.png", dpi=300)
    plt.close()

    # 8. ROC curves
    plt.figure(figsize=(10, 7))

    for name, y_prob in probabilities.items():

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            linestyle="--" if name == optimized_name else "-",
            label=f"{name} (AUC = {auc_score:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    plt.title("ROC Curve Comparison • Logistic regression curves overlap")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "roc_curves.png", dpi=300)
    plt.close()

    print("\nModel evaluation completed successfully!")


if __name__ == "__main__":
    main()
