import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

st.title("Phishing URL Detection using ML")

# Upload dataset
uploaded_file = st.file_uploader("Upload a phishing dataset (CSV format)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:", data.head())

    if "Original_URL" in data.columns and "Label" in data.columns:
        st.success("Dataset successfully loaded!")

        # Apply TF-IDF with modified settings to reduce overfitting
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english', ngram_range=(1,1), sublinear_tf=True)
        X = vectorizer.fit_transform(data["Original_URL"])
        y = data["Label"]

        # Stratified Train-Test Split (70-30)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

        # Updated Classifier Parameters
        rf_model = RandomForestClassifier(n_estimators=50, max_depth=3, min_samples_split=10, min_samples_leaf=5, random_state=42)
        gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.01, max_depth=2, subsample=0.6, random_state=42)

        # Voting Classifier
        voting_clf = VotingClassifier(estimators=[('rf', rf_model), ('gb', gb_model)], voting='soft', weights=[0.5, 1.5])

        # Train Models
        rf_model.fit(X_train, y_train)
        gb_model.fit(X_train, y_train)
        voting_clf.fit(X_train, y_train)

        # Predictions
        y_pred_rf = rf_model.predict(X_test)
        y_pred_gb = gb_model.predict(X_test)
        y_pred_voting = voting_clf.predict(X_test)

        # Evaluation Metrics
        def get_metrics(y_test, y_pred):
            return {
                "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 1),
                "Precision": round(precision_score(y_test, y_pred), 2),
                "Recall": round(recall_score(y_test, y_pred), 2),
                "F1-Score": round(f1_score(y_test, y_pred), 2)
            }

        metrics_rf = get_metrics(y_test, y_pred_rf)
        metrics_gb = get_metrics(y_test, y_pred_gb)
        metrics_voting = get_metrics(y_test, y_pred_voting)

        # Display Metrics in Table
        results_df = pd.DataFrame({
            "Model": ["Random Forest", "Gradient Boosting", "Voting Classifier"],
            "Accuracy (%)": [metrics_rf["Accuracy (%)"], metrics_gb["Accuracy (%)"], metrics_voting["Accuracy (%)"]],
            "Precision": [metrics_rf["Precision"], metrics_gb["Precision"], metrics_voting["Precision"]],
            "Recall": [metrics_rf["Recall"], metrics_gb["Recall"], metrics_voting["Recall"]],
            "F1-Score": [metrics_rf["F1-Score"], metrics_gb["F1-Score"], metrics_voting["F1-Score"]],
        })

        st.subheader("Updated Model Evaluation Metrics")
        st.dataframe(results_df.style.set_properties({'background-color': 'black', 'color': 'white'}))

        # Confusion Matrix
        conf_matrix = confusion_matrix(y_test, y_pred_voting)
        fig, ax = plt.subplots()
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax, xticklabels=['Not Phishing', 'Phishing'], yticklabels=['Not Phishing', 'Phishing'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)

        # Save Updated Model
        joblib.dump(voting_clf, "phishing_model.pkl")
        joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
        st.success("Updated model saved!")

        # URL Prediction
        st.subheader("Enter a URL to Check for Phishing")
        url = st.text_input("Enter URL:")

        if st.button("Check URL"):
            if url:
                model = joblib.load("phishing_model.pkl")
                vectorizer = joblib.load("tfidf_vectorizer.pkl")
                input_vectorized = vectorizer.transform([url])
                prediction = model.predict(input_vectorized)[0]
                phishing_messages = {1: "🚨 This URL is classified as PHISHING!", 0: "✅ This URL is SAFE."}
                st.subheader("Prediction Result")
                st.write(phishing_messages.get(prediction, "Unknown"))
            else:
                st.warning("Please enter a URL.")
    else:
        st.error("Dataset must contain 'Original_URL' and 'Label' columns!")