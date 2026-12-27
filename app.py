"""Titanic Survival Predictor - simple Streamlit app (COMP 30044, CW2).

Run:  pip install -r requirements.txt
      streamlit run app.py

The app trains the two final models from the report (same split, same
preprocessing, same best hyperparameters) and predicts the outcome for the
passenger details entered in the form.
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Sex", "Embarked"]
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


def build_pipeline(model):
    """Impute + scale numeric columns, impute + one-hot encode categorical ones."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


@st.cache_resource
def train_models():
    """Train both tuned models once and evaluate them on the held-out test set."""
    df = pd.read_csv(Path(__file__).parent / "Titanic-Dataset.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["Survived"], test_size=0.20, random_state=42, stratify=df["Survived"])
    models = {
        "Random Forest": build_pipeline(RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5,
            class_weight="balanced", random_state=42)),
        "Logistic Regression": build_pipeline(LogisticRegression(C=1, max_iter=2000)),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_test, predicted),
                     "Precision": precision_score(y_test, predicted),
                     "Recall": recall_score(y_test, predicted),
                     "F1-score": f1_score(y_test, predicted),
                     "ROC-AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])})
    return models, pd.DataFrame(rows).set_index("Model")


st.set_page_config(page_title="Titanic Survival Predictor")
st.title("Titanic Survival Predictor")
st.write("Enter the passenger details and press **Predict**.")

models, results = train_models()

with st.form("passenger"):
    left, right = st.columns(2)
    pclass = left.selectbox("Passenger class", [1, 2, 3], index=2)
    sex = right.selectbox("Sex", ["female", "male"])
    age = left.number_input("Age", 0.0, 100.0, 22.0, step=1.0)
    fare = right.number_input("Ticket fare", 0.0, 600.0, 7.25)
    sibsp = left.number_input("Siblings / spouses aboard", 0, 10, 1)
    parch = right.number_input("Parents / children aboard", 0, 10, 0)
    ports = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}
    port = left.selectbox("Port of embarkation", list(ports))
    model_name = right.selectbox("Model", list(models))
    submitted = st.form_submit_button("Predict")

if submitted:
    passenger = pd.DataFrame([[pclass, sex, age, sibsp, parch, fare, ports[port]]], columns=FEATURES)
    survived = models[model_name].predict(passenger)[0] == 1
    probability = models[model_name].predict_proba(passenger)[0, 1]
    message = f"{'Survived' if survived else 'Did not survive'} (survival probability {probability:.1%})"
    (st.success if survived else st.error)(message)

st.subheader("Model results on the test set (179 passengers)")
st.table(results.style.format("{:.4f}"))
