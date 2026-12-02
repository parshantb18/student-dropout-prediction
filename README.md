# Student Dropout Prediction

Use Python 3.13. Download the dataset described below, then run these commands from this folder.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app uses a trained logistic regression pipeline with a 0.39 threshold. Download the [Student Dropout Prediction Dataset by Mehar Shan Ali](https://www.kaggle.com/datasets/meharshanali/student-dropout-prediction-dataset) and place `student_dropout_dataset_v3.csv` next to `app.py` before launching Streamlit. The application checks the model's SHA-256 before loading it. Keep the bundled model and evaluation files alongside the app. Load a replacement pickle only after confirming its provenance and updating the expected hash deliberately.

The Model Performance page recreates the original stratified 80:20 split with seed 42 and checks the saved model without retraining. All five comparison rows come from the regenerated evaluation. Run `python model_evaluation.py` to reproduce the CSV and charts. The two logistic regression rows use the same fitted model at thresholds 0.50 and 0.39. The explanation chart shows signed additive terms on the log-odds scale. Use anonymized examples for the demonstration.
