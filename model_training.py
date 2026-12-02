
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import create_preprocessor


# Step 1: Load dataset
df = pd.read_csv("student_dropout_dataset_v3.csv")

# Step 2: Separate features and target
X = df.drop(columns=["Student_ID", "Dropout"])
y = df["Dropout"]

# Step 3: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 4: Define ML algorithms
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Step 5: Train models
results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor(X_train)),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    # Step 6: Make predictions
    y_pred = pipeline.predict(X_test)

    # Step 7: Evaluate models
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    })

# Step 8: Display comparison
results_df = pd.DataFrame(results)

print("\nModel Comparison Results:")
print(results_df.round(4).to_string(index=False))
