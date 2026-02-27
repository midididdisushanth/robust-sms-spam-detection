import streamlit as st
import pickle
import numpy as np
from preprocessing import preprocess_text

# -----------------------------
# Load Model & Vectorizer
# -----------------------------

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


# -----------------------------
# Sidebar Information
# -----------------------------

st.sidebar.title("📊 Model Information")
st.sidebar.write("**Baseline Model:** Naive Bayes")
st.sidebar.write("**Improved Model:** Logistic Regression (Balanced)")
st.sidebar.write("**Evaluation Metrics:**")
st.sidebar.write("- F1-score")
st.sidebar.write("- ROC-AUC")
st.sidebar.write("**Spam F1-score:** 0.92")


# -----------------------------
# Main App UI
# -----------------------------

st.title("📩 Robust SMS Spam Detection")
st.write("Machine Learning-based Spam Classifier with Explainability")

message = st.text_area("Enter SMS message:")


# -----------------------------
# Prediction Logic
# -----------------------------

if st.button("Predict"):

    if message.strip() == "":
        st.warning("⚠️ Please enter a message before predicting.")
    else:
        # Preprocess
        cleaned = preprocess_text(message)

        # Vectorize
        vec = vectorizer.transform([cleaned])

        # Predict
        prediction = model.predict(vec)[0]
        probability = model.predict_proba(vec)[0][1]

        # Display Result
        if prediction == 1:
            st.error("🚨 Spam Detected")
            st.progress(float(probability))
            confidence_display = probability
        else:
            st.success("✅ Legitimate Message (Ham)")
            st.progress(float(1 - probability))
            confidence_display = 1 - probability

        st.write(f"**Confidence Score:** {confidence_display:.2f}")

        # -----------------------------
        # Explainability Section
        # -----------------------------

        feature_names = vectorizer.get_feature_names_out()
        coefficients = model.coef_[0]
        vec_array = vec.toarray()[0]

        contributing_words = []

        for i in range(len(vec_array)):
            if vec_array[i] > 0:
                weight = coefficients[i]
                contributing_words.append((feature_names[i], weight))

        # Sort by absolute importance
        contributing_words = sorted(
            contributing_words,
            key=lambda x: abs(x[1]),
            reverse=True
        )[:5]

        if contributing_words:
            st.subheader("🔍 Key Influential Words")
            for word, weight in contributing_words:
                if weight > 0:
                    st.write(f"• {word} (Spam Influence)")
                else:
                    st.write(f"• {word} (Ham Influence)")