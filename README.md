# 📩 Robust SMS Spam Detection with Explainability

## 🚀 Project Overview
This project builds a robust machine learning pipeline to classify SMS messages as Spam or Ham with strong focus on generalization and model interpretability.

## 📊 Dataset
- SMS Spam Collection Dataset
- 5,574 messages
- Imbalanced dataset

## 🧠 Models Used
- Baseline: Multinomial Naive Bayes
- Improved: Logistic Regression (class_weight='balanced')

## 📸 Application Screenshots

### 🏠 Home Interface
![Home UI](assets/ui_home.png)

### 🚨 Spam Detection Example
![Spam Example](assets/spam_prediction.png)

### ✅ Ham Detection Example
![Ham Example](assets/ham_prediction.png)

## 📈 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Precision-Recall Curve

## 🔍 Explainability
- Global feature importance
- Token-level prediction explanation

## 🌐 Deployment
Streamlit Web Application

Run locally:
```bash
streamlit run app.py


