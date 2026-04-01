import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, auc
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# Streamlit App Title
st.title("Phishing URL Detection using ML")

# Upload Dataset
uploaded_file = st.file_uploader("Upload a phishing dataset (CSV format)", type=["csv"])

if uploaded_file is not None:
    # Load dataset
    data = pd.read_csv(uploaded_file)
    
    # Display dataset preview
    st.write("Dataset Preview:", data.head())

    # Check if necessary columns exist
    if "Original_URL" in data.columns and "Label" in data.columns:
        st.success("Dataset successfully loaded!")
        
        # Convert URLs to numerical features using optimized TF-IDF
        vectorizer = TfidfVectorizer(max_features=200, stop_words='english', ngram_range=(1,2), sublinear_tf=True)
        X_text = vectorizer.fit_transform(data["Original_URL"])
        
        # Combine textual and numeric features
        X_numeric = data.drop(columns=["Original_URL", "Label"]).fillna(0)
        X = np.hstack((X_text.toarray(), X_numeric.values))
        y = data["Label"]

        # Split data into train and test sets (Stratified for balanced classes)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

        # Define optimized classifiers with slightly reduced complexity
        rf_model = RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_split=5, min_samples_leaf=4, random_state=42)
        gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.07, max_depth=2, subsample=0.7, random_state=42)

        # Voting Classifier (Weighted Ensemble of RF & GB with adjusted weights)
        voting_clf = VotingClassifier(estimators=[('rf', rf_model), ('gb', gb_model)], voting='soft', weights=[1, 1.3])

        # Train the model with progress bar
        with st.spinner('Training model...'):
            voting_clf.fit(X_train, y_train)
            st.success('Model trained successfully!')

        # Predict on test set
        y_pred = voting_clf.predict(X_test)
        y_proba = voting_clf.predict_proba(X_test)[:, 1]  # Probability of phishing

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)

        # Display accuracy metrics in columns
        st.subheader("Model Evaluation Metrics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        col2.metric("Precision", f"{precision * 100:.2f}%")
        col3.metric("Recall", f"{recall * 100:.2f}%")
        col4.metric("F1-Score", f"{f1 * 100:.2f}%")

        # Display classification report as DataFrame
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        
        # Use Streamlit's native dataframe display without problematic styling
        st.dataframe(report_df.style.format("{:.2f}"))

        # Display Confusion Matrix
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax, 
                    xticklabels=['Not Phishing', 'Phishing'], 
                    yticklabels=['Not Phishing', 'Phishing'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)

        # ROC Curve
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic')
        ax.legend(loc="lower right")
        st.pyplot(fig)

        # Save trained model
        joblib.dump(voting_clf, "phishing_model.pkl")
        joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
        st.success("Model saved successfully!")

        # URL Prediction Section
        st.subheader("URL Phishing Detection")
        url = st.text_input("Enter URL to check:", placeholder="https://example.com")

        if st.button("Check URL"):
            if url:
                try:
                    # Transform input URL
                    input_vectorized = vectorizer.transform([url]).toarray()
                    
                    # Use mean values for numeric features
                    numeric_features_mean = np.mean(X_numeric, axis=0)
                    input_features = np.hstack((input_vectorized, numeric_features_mean.reshape(1, -1)))
                    
                    # Predict
                    prediction = voting_clf.predict(input_features)[0]
                    probability = voting_clf.predict_proba(input_features)[0][1]
                    
                    # Display result
                    st.subheader("Prediction Result")
                    if prediction == 1:
                        st.error(f"🚨 Phishing Detected (Confidence: {probability:.2%})")
                        st.warning("Warning: This URL appears to be malicious!")
                    else:
                        st.success(f"✅ Safe URL (Confidence: {1-probability:.2%})")
                        st.info("This URL appears to be legitimate.")
                    
                    # Show probability distribution
                    fig, ax = plt.subplots(figsize=(6, 2))
                    ax.barh(['Safe', 'Phishing'], [1-probability, probability], color=['green', 'red'])
                    ax.set_xlim(0, 1)
                    ax.set_title('URL Classification Probabilities')
                    st.pyplot(fig)
                    
                except Exception as e:
                    st.error(f"Error processing URL: {str(e)}")
            else:
                st.warning("Please enter a URL to check.")
    else:
        st.error("Dataset must contain 'Original_URL' and 'Label' columns!")
else:
    st.info("Please upload a CSV file containing phishing URLs to begin analysis.")