"""Production-friendly Streamlit app for the Mushroom Classifier."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

from train_model import build_pipeline
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "mushrooms.csv"
MODEL_PATH = ROOT / "model" / "mushroom_pipeline.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

DISPLAY_NAMES = {
    "e": "Edible",
    "p": "Poisonous",
}

LABELS = {
    "cap-shape": {"b":"bell","c":"conical","x":"convex","f":"flat","k":"knobbed","s":"sunken"},
    "cap-surface": {"f":"fibrous","g":"grooves","y":"scaly","s":"smooth"},
    "cap-color": {"n":"brown","b":"buff","c":"cinnamon","g":"gray","r":"green","p":"pink","u":"purple","e":"red","w":"white","y":"yellow"},
    "bruises": {"t":"bruises","f":"no bruises"},
    "odor": {"a":"almond","l":"anise","c":"creosote","y":"fishy","f":"foul","m":"musty","n":"none","p":"pungent","s":"spicy"},
    "gill-attachment": {"a":"attached","d":"descending","f":"free","n":"notched"},
    "gill-spacing": {"c":"close","w":"crowded","d":"distant"},
    "gill-size": {"b":"broad","n":"narrow"},
    "gill-color": {"k":"black","n":"brown","b":"buff","h":"chocolate","g":"gray","r":"green","o":"orange","p":"pink","u":"purple","e":"red","w":"white","y":"yellow"},
    "stalk-shape": {"e":"enlarging","t":"tapering"},
    "stalk-root": {"b":"bulbous","c":"club","e":"equal","r":"rooted","?":"unknown"},
    "stalk-surface-above-ring": {"f":"fibrous","y":"scaly","k":"silky","s":"smooth"},
    "stalk-surface-below-ring": {"f":"fibrous","y":"scaly","k":"silky","s":"smooth"},
    "stalk-color-above-ring": {"n":"brown","b":"buff","c":"cinnamon","g":"gray","o":"orange","p":"pink","e":"red","w":"white","y":"yellow"},
    "stalk-color-below-ring": {"n":"brown","b":"buff","c":"cinnamon","g":"gray","o":"orange","p":"pink","e":"red","w":"white","y":"yellow"},
    "veil-type": {"p":"partial","u":"universal"},
    "veil-color": {"n":"brown","o":"orange","w":"white","y":"yellow"},
    "ring-number": {"n":"none","o":"one","t":"two"},
    "ring-type": {"e":"evanescent","f":"flaring","l":"large","n":"none","p":"pendant"},
    "spore-print-color": {"k":"black","n":"brown","b":"buff","h":"chocolate","r":"green","o":"orange","u":"purple","w":"white","y":"yellow"},
    "population": {"a":"abundant","c":"clustered","n":"numerous","s":"scattered","v":"several","y":"solitary"},
    "habitat": {"g":"grasses","l":"leaves","m":"meadows","p":"paths","u":"urban","w":"waste","d":"woods"},
}

st.set_page_config(page_title="Mushroom Classifier", page_icon="🍄", layout="wide")

@st.cache_data

def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource

def load_model():
    # Prefer the saved artifact for fast startup. If it is unavailable, train from
    # the included dataset. This fallback makes the app resilient on GitHub/Cloud.
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    df = load_data()
    X = df.drop(columns=["class"]).astype(str)
    y = df["class"].astype(str)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    model = build_pipeline(X_train)
    model.fit(X_train, y_train)
    return model

@st.cache_data

def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def humanize(feature, value):
    return LABELS.get(feature, {}).get(value, value)


def main():
    st.title("🍄 Mushroom Classification — AI/ML Project")
    st.caption("Random Forest classification with automatic one-hot encoding")
    st.warning("Educational project only. Never use this model to decide whether a real wild mushroom is safe to eat.")

    df = load_data()
    model = load_model()
    metrics = load_metrics()

    tab_predict, tab_data, tab_model, tab_about = st.tabs(["🔍 Predict", "📊 Dataset", "📈 Model Performance", "ℹ️ About"])

    with tab_predict:
        st.subheader("Enter mushroom characteristics")
        st.write("Choose the observed characteristics. The model predicts **Edible (e)** or **Poisonous (p)**.")
        features = [c for c in df.columns if c != "class"]
        user_input = {}
        columns = st.columns(2)
        for i, feature in enumerate(features):
            values = sorted(df[feature].dropna().astype(str).unique().tolist())
            display_values = [humanize(feature, v) for v in values]
            selected_display = columns[i % 2].selectbox(feature.replace("-", " ").title(), display_values, key=f"select_{feature}")
            reverse = {humanize(feature, v): v for v in values}
            user_input[feature] = reverse[selected_display]

        if st.button("🔮 Predict Mushroom Class", type="primary", use_container_width=True):
            input_df = pd.DataFrame([user_input]).astype(str)
            prediction = str(model.predict(input_df)[0])
            probabilities = model.predict_proba(input_df)[0]
            classes = list(model.classes_)
            confidence = float(probabilities[classes.index(prediction)])

            st.divider()
            if prediction == "e":
                st.success(f"### ✅ Prediction: {DISPLAY_NAMES[prediction]}")
            else:
                st.error(f"### ☠️ Prediction: {DISPLAY_NAMES[prediction]}")
            st.metric("Model confidence", f"{confidence:.1%}")
            st.info("Confidence is a model probability, not a guarantee of safety.")

    with tab_data:
        st.subheader("Dataset overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Features", f"{df.shape[1]-1}")
        c3.metric("Target classes", f"{df['class'].nunique()}")
        st.write("Class distribution")
        st.bar_chart(df["class"].value_counts().rename(index={"e":"Edible","p":"Poisonous"}))
        st.dataframe(df.head(20), use_container_width=True)

    with tab_model:
        st.subheader("Random Forest performance")
        if metrics:
            st.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
            report = metrics.get("classification_report", {})
            rows = []
            for label, name in [("e", "Edible"), ("p", "Poisonous")]:
                if label in report:
                    rows.append({"Class": name, "Precision": report[label]["precision"], "Recall": report[label]["recall"], "F1-score": report[label]["f1-score"]})
            if rows:
                st.dataframe(pd.DataFrame(rows).set_index("Class").style.format("{:.2%}"), use_container_width=True)
            st.write("Confusion matrix (rows = actual, columns = predicted)")
            cm = pd.DataFrame(metrics["confusion_matrix"], index=["Actual Edible", "Actual Poisonous"], columns=["Predicted Edible", "Predicted Poisonous"])
            st.dataframe(cm, use_container_width=True)
        else:
            st.info("Run `python train_model.py` once to generate detailed metrics.")

    with tab_about:
        st.subheader("Project pipeline")
        st.markdown("""
        1. Load the mushroom dataset.
        2. Separate the target (`class`) from 22 categorical features.
        3. One-hot encode categorical values.
        4. Train a Random Forest classifier.
        5. Evaluate on a stratified 20% test set.
        6. Save the complete preprocessing + model pipeline.
        7. Use the same pipeline inside Streamlit for prediction.
        """)
        st.markdown("**Tech stack:** Python, Pandas, Scikit-learn, Joblib, Streamlit")
        st.markdown("**Dataset:** UCI Mushroom dataset (classic educational classification dataset).")

if __name__ == "__main__":
    main()
