"""
Model Training and Evaluation Pipeline.
Trains and compares Logistic Regression, Multinomial Naive Bayes, and Linear SVM (Calibrated).
Evaluates Accuracy, Precision, Recall, F1-Score, and Confusion Matrix across 4 classes:
- NORMAL / SAFE
- SCAM
- CYBER HARASSMENT
- SPAM
Saves model.pkl, vectorizer.pkl, and evaluation_metrics.json.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# NLTK resources setup
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = {
        'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'in',
        'for', 'to', 'of', 'with', 'as', 'by', 'this', 'that', 'it', 'from'
    }

stemmer = PorterStemmer()
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def clean_text(text: str) -> str:
    """Cleans and normalizes text for feature extraction."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    # Normalize URLs and emails
    text = re.sub(r'http\S+|www\.\S+|bit\.ly\S+', 'urllink', text)
    text = re.sub(r'\S+@\S+', 'emailaddr', text)
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    words = text.split()
    processed_words = [
        stemmer.stem(w) for w in words
        if w not in STOP_WORDS and len(w) > 1
    ]
    return " ".join(processed_words)


def train_and_save_models(dataset_path: str = None):
    """Executes the full training and comparison pipeline."""
    if dataset_path is None:
        dataset_path = os.path.join(CURRENT_DIR, "scam_cyber_harassment_dataset.csv")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"[*] Dataset loaded successfully: {len(df)} samples.")
    print(f"[*] Class distribution:\n{df['label'].value_counts()}\n")

    df['cleaned_text'] = df['text'].apply(clean_text)

    X = df['cleaned_text']
    y = df['label']
    classes_list = sorted(list(y.unique()))

    # Train / Test split (80/20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # TF-IDF Feature Extraction
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=4000,
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Models to compare
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.5, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
        "Support Vector Machine (SVM)": CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42))
    }

    best_model_name = None
    best_f1 = -1.0
    best_model_obj = None
    comparison_summary = {}
    detailed_reports = {}

    print("=" * 65)
    print("           MODEL PERFORMANCE COMPARISON MATRIX")
    print("=" * 65)

    for name, clf in models.items():
        clf.fit(X_train_tfidf, y_train)
        y_pred = clf.predict(X_test_tfidf)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
        rec = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=classes_list).tolist()
        report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        comparison_summary[name] = {
            "Accuracy": round(acc * 100, 2),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ConfusionMatrix": cm,
            "Classes": classes_list
        }
        detailed_reports[name] = report_dict

        print(f"\nModel: {name}")
        print(f" -> Accuracy : {acc * 100:.2f}%")
        print(f" -> Precision: {prec:.4f}")
        print(f" -> Recall   : {rec:.4f}")
        print(f" -> F1-Score : {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = clf

    print("\n" + "=" * 65)
    print(f"[+] BEST MODEL SELECTED: {best_model_name} (F1-Score: {best_f1:.4f})")
    print("=" * 65)

    # Save artifacts
    model_path = os.path.join(CURRENT_DIR, "model.pkl")
    vectorizer_path = os.path.join(CURRENT_DIR, "vectorizer.pkl")
    metrics_path = os.path.join(CURRENT_DIR, "evaluation_metrics.json")

    joblib.dump(best_model_obj, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    export_payload = {
        "best_model_name": best_model_name,
        "best_f1": round(best_f1, 4),
        "classes": classes_list,
        "comparison_summary": comparison_summary,
        "detailed_reports": detailed_reports
    }
    with open(metrics_path, "w") as f:
        json.dump(export_payload, f, indent=4)

    print(f"[+] Model saved to: {model_path}")
    print(f"[+] Vectorizer saved to: {vectorizer_path}")
    print(f"[+] Evaluation metrics saved to: {metrics_path}")

    return export_payload


if __name__ == "__main__":
    train_and_save_models()
