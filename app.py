import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from model_evaluation import ROOT, THRESHOLD, load_model

load_model = st.cache_resource(load_model)

@st.cache_data
def dataset():
    return pd.read_csv(ROOT / "student_dropout_dataset_v3.csv")

def explain(pipeline, row):
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = preprocessor.get_feature_names_out()
    values = transformed[0] * classifier.coef_[0]
    return pd.Series(values, index=[name.split("__", 1)[-1] for name in names])

def evaluate(pipeline, X, y, threshold):
    _, test, _, labels = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    scores = pipeline.predict_proba(test)[:, 1]
    predictions = scores >= threshold
    metrics = [accuracy_score(labels, predictions), precision_score(labels, predictions),
               recall_score(labels, predictions), f1_score(labels, predictions), roc_auc_score(labels, scores)]
    return metrics, confusion_matrix(labels, predictions, labels=[0, 1]), labels, scores

def main():
    st.set_page_config(page_title="Student Dropout Prediction", layout="wide")
    with st.sidebar:
        st.header("Student Dropout Prediction")
        page = st.radio("Dashboard", ["Overview", "Dropout Prediction", "Dataset Analytics", "Model Performance", "About"])
    st.title(page if page != "Overview" else "Student Dropout Prediction")
    if page == "About":
        st.write("Thapar Institute of Engineering & Technology · Computer Science and Engineering")
        st.write("Parshant Bansal (1024031089) and Ritish Garg (1024030584)")
        st.write("Submitted to Charchit Chandra · Academic session 2026–2027")
        return
    try:
        data = dataset()
        if page in {"Dropout Prediction", "Model Performance"}:
            pipeline, features, threshold = load_model()
            if list(data.drop(columns=["Student_ID", "Dropout"]).columns) != features:
                raise ValueError("The CSV feature order does not match the saved pipeline.")
    except (OSError, ValueError, ImportError) as error:
        st.error(f"Unable to open the project inputs. {error}")
        return
    if page == "Overview":
        st.write("Explore the dataset, score an example student profile, or review the original test-split results.")
        cards = st.columns(3)
        cards[0].metric("Student records", f"{len(data):,}")
        cards[1].metric("Observed dropout share", f"{data.Dropout.mean():.2%}")
        cards[2].metric("Decision threshold", f"{THRESHOLD:.2f}")
        st.info("Academic demonstration for support planning. Use synthetic or anonymized examples.")
    elif page == "Dataset Analytics":
        st.bar_chart(data.Dropout.map({0: "No dropout", 1: "Dropout"}).value_counts())
        st.subheader("Median GPA by outcome")
        st.bar_chart(data.assign(Outcome=data.Dropout.map({0: "No dropout", 1: "Dropout"})).groupby("Outcome").GPA.median())
        st.subheader("Missing values")
        missing = data.isna().sum()
        st.dataframe(missing[missing > 0].rename("Missing records"))
    elif page == "Model Performance":
        metrics, matrix, _, _ = evaluate(pipeline, data[features], data.Dropout, threshold)
        st.caption("Recomputed for the saved model on the original stratified 20% test split (seed 42). The comparison shows the five configurations from the evaluation script.")
        for field, value, card in zip(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], metrics, st.columns(5)):
            card.metric(field, f"{value:.4f}" if field == "ROC-AUC" else f"{value:.2%}")
        table = pd.read_csv(ROOT / "model_comparison_results.csv")
        st.dataframe(table, hide_index=True)
        st.bar_chart(table.set_index("Model")[["Accuracy", "Recall", "F1 Score"]])
        for title, filename in [("All confusion matrices", "confusion_matrices.png"), ("ROC curves", "roc_curves.png")]:
            with st.expander(title):
                st.image(str(ROOT / filename))
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame(matrix, index=["Actual no dropout", "Actual dropout"],
                                 columns=["Predicted no dropout", "Predicted dropout"]))
    else:
        st.caption("Enter an example profile. The model flags scores at or above 39% for review.")
        preprocessor = pipeline.named_steps["preprocessor"]
        numeric = set(preprocessor.transformers_[0][2])
        values = {}
        with st.form("student"):
            columns = st.columns(3)
            for index, feature in enumerate(features):
                label = feature.replace("_", " ")
                observed = data[feature].dropna()
                with columns[index % len(columns)]:
                    if feature in numeric:
                        values[feature] = st.number_input(label, min_value=float(observed.min()),
                                                          max_value=float(observed.max()),
                                                          value=float(observed.median()))
                    else:
                        options = sorted(observed.unique().tolist())
                        values[feature] = st.selectbox(label, options, index=options.index(observed.mode().iloc[0]))
            submitted = st.form_submit_button("Estimate dropout risk", type="primary")
        if submitted:
            row = pd.DataFrame([values], columns=features)
            score = pipeline.predict_proba(row)[0, 1]
            st.metric("Estimated dropout probability", f"{score:.1%}")
            st.write("Flagged for review" if score >= threshold else "Below review threshold")
            effects = explain(pipeline, row)
            largest = effects.abs().nlargest(8).index
            st.subheader("Largest contributions for this profile")
            st.bar_chart(effects.loc[largest].rename("Contribution to dropout log-odds"), horizontal=True)
            st.caption("Each bar is a transformed input multiplied by its coefficient. The intercept and all contributions sum to the prediction log-odds. These associations do not establish causation.")

if __name__ == "__main__":
    main()

