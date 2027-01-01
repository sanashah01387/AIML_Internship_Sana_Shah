"""Streamlit interface for the Wine classifier. All prediction logic lives in predict.py."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import predict

st.set_page_config(page_title="Wine classifier", page_icon="🍷", layout="wide")


@st.cache_resource
def get_artifacts():
    """Load the pipeline and model_info.json once per session."""
    return predict.load_artifacts()


pipeline, info = get_artifacts()
feature_names = info["feature_names"]
class_names = info["class_names"]

st.title("Wine classifier")
st.caption("Predicts the wine class (class_0, class_1, class_2) from 13 chemical measurements.")

tab_single, tab_batch, tab_about = st.tabs(["Single prediction", "Batch prediction", "About the model"])

with tab_single:
    st.subheader("Enter the measurements")
    values = {}
    cols = st.columns(3)
    for i, name in enumerate(feature_names):
        lo = float(info["feature_min"][name])
        hi = float(info["feature_max"][name])
        default = float((lo + hi) / 2)
        with cols[i % 3]:
            values[name] = st.slider(name, min_value=lo, max_value=hi, value=default)

    if st.button("Predict", type="primary"):
        result = predict.predict_one(values, pipeline, info)
        st.success(f"Predicted class: **{result['predicted_class']}**")
        probs = pd.DataFrame({
            "class": class_names,
            "probability": [result[f"prob_{c}"] for c in class_names],
        })
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(probs["class"], probs["probability"], color="steelblue")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        ax.set_title("Probability of each class")
        st.pyplot(fig)
        if result["low_confidence"]:
            st.warning(
                f"The highest probability is {result['max_probability']:.2f}, below 0.70. "
                "The model is not confident about this prediction."
            )

with tab_batch:
    st.subheader("Upload a CSV file")
    st.write("The file must contain these columns (names must match exactly):")
    st.code(", ".join(feature_names))
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        try:
            predict.check_columns(batch_df, feature_names)
            result_df = predict.predict_frame(batch_df, pipeline, info)
            out_of_range = predict.out_of_range_features(batch_df, info)
            st.dataframe(pd.concat([batch_df, result_df], axis=1))
            if out_of_range:
                st.warning(
                    "Some values are outside the range seen in training: "
                    + ", ".join(f"{k} (rows {v})" for k, v in out_of_range.items())
                )
            st.download_button(
                "Download results as CSV",
                data=pd.concat([batch_df, result_df], axis=1).to_csv(index=False),
                file_name="predictions.csv",
                mime="text/csv",
            )
        except predict.InputError as exc:
            st.error(str(exc))

with tab_about:
    st.subheader("Model information")
    st.write(f"**Model type:** {info['model_type']}")
    st.write(f"**Winner by nested CV:** {info['winner_by_nested_cv']}")
    st.write(f"**Best parameters:** {info['best_params']}")
    st.write(f"**CV macro-F1 (best_score_):** {info['cv_score_macro_f1']:.3f}")
    st.write(f"**Nested CV macro-F1:** {info['nested_cv_macro_f1']:.3f}")
    st.write(f"**Test macro-F1:** {info['test_macro_f1']:.3f}")
    st.write(f"**scikit-learn version:** {info['scikit_learn_version']}")

    st.subheader("Feature importance")
    st.info(
        "SVM (RBF) has no built-in feature importance. "
        "Use the Random Forest from Task 11 for this chart, or see the notebook for permutation importance."
    )