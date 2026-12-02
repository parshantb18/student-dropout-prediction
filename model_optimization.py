
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from shutil import copy2

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from preprocessing import create_preprocessor


# 1. Load dataset
df = pd.read_csv("student_dropout_dataset_v3.csv")

X = df.drop(columns=["Student_ID", "Dropout"])
y = df["Dropout"]


# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 3. Create Logistic Regression pipeline
pipeline = Pipeline([
    ("preprocessor", create_preprocessor(X_train)),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])


# 4. Generate cross-validation probabilities
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("Generating cross-validation predictions...")

validation_probabilities = cross_val_predict(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]


# 5. Test different prediction thresholds
thresholds = np.arange(0.10, 0.91, 0.01)

results = []

for threshold in thresholds:

    y_pred = (
        validation_probabilities >= threshold
    ).astype(int)

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy_score(y_train, y_pred),
        "Precision": precision_score(
            y_train, y_pred, zero_division=0
        ),
        "Recall": recall_score(y_train, y_pred),
        "F1 Score": f1_score(y_train, y_pred)
    })

results_df = pd.DataFrame(results)


# 6. Select threshold
# Maximize F1 while maintaining at least 80% CV accuracy
eligible = results_df[
    results_df["Accuracy"] >= 0.80
]

if not eligible.empty:

    best_result = eligible.sort_values(
        by=["F1 Score", "Accuracy"],
        ascending=False
    ).iloc[0]

else:

    print("No threshold achieved 80% CV accuracy.")

    best_result = results_df.sort_values(
        by=["Accuracy", "F1 Score"],
        ascending=False
    ).iloc[0]

best_threshold = float(best_result["Threshold"])

print("\nSelected Threshold:", best_threshold)

print("\nCross-validation Performance:")
print(best_result.round(4).to_string())


# 7. Train final model
pipeline.fit(X_train, y_train)

y_prob = pipeline.predict_proba(X_test)[:, 1]


# 8. Compare default and optimized thresholds
comparison = []

for name, threshold in [
    ("Default Logistic Regression", 0.50),
    ("Optimized Logistic Regression", best_threshold)
]:

    y_pred = (y_prob >= threshold).astype(int)

    comparison.append({
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "ROC AUC": roc_auc_score(y_test, y_prob)
    })

comparison_df = pd.DataFrame(comparison)

print("\nFinal Model Comparison:")
print(comparison_df.round(4).to_string(index=False))


# 9. Final classification report
y_final = (y_prob >= best_threshold).astype(int)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_final,
    target_names=["Non-Dropout", "Dropout"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_final))


# 10. Threshold optimization graph
plt.figure(figsize=(10, 6))

for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:

    plt.plot(
        results_df["Threshold"],
        results_df[metric],
        label=metric,
        linewidth=2
    )

plt.axvline(
    best_threshold,
    color="black",
    linestyle="--",
    label=f"Selected Threshold = {best_threshold:.2f}"
)

plt.title("Logistic Regression Threshold Optimization")
plt.xlabel("Prediction Threshold")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("threshold_optimization.png", dpi=300)
plt.close()


# 11. Preserve previous Random Forest model
model_path = Path("best_dropout_model.pkl")
backup_path = Path("random_forest_backup.pkl")

if model_path.exists() and not backup_path.exists():

    copy2(model_path, backup_path)

    print("\nPrevious model preserved as:", backup_path)


# 12. Save final model and threshold
model_data = {
    "model": pipeline,
    "threshold": best_threshold,
    "model_name": "Logistic Regression",
    "features": X.columns.tolist()
}

joblib.dump(model_data, model_path)

print("\nFinal model saved successfully!")
print("File: best_dropout_model.pkl")
print("Selected threshold:", best_threshold)
