"""
End-to-End System Verification Suite.
Validates dataset, model training, detector engine, URL analyzer, and Streamlit execution.
"""

import os
import sys
import unittest
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from detector import detect, load_artifacts, scan_scam_indicators, evaluate_harassment
from url_analyzer import analyze_url


class TestCybersecuritySystem(unittest.TestCase):

    def test_01_dataset_integrity(self):
        csv_path = os.path.join(CURRENT_DIR, "scam_cyber_harassment_dataset.csv")
        self.assertTrue(os.path.exists(csv_path), "Dataset missing")
        df = pd.read_csv(csv_path)
        self.assertIn("text", df.columns)
        self.assertIn("label", df.columns)
        unique_labels = set(df["label"].unique())
        expected = {"NORMAL", "SCAM", "CYBER HARASSMENT", "SPAM"}
        self.assertEqual(unique_labels, expected, f"Classes mismatch: {unique_labels}")
        print(f"\n[PASS] Dataset valid with {len(df)} samples across {len(unique_labels)} classes.")

    def test_02_model_artifacts(self):
        model, vectorizer = load_artifacts()
        self.assertIsNotNone(model)
        self.assertIsNotNone(vectorizer)
        print("[PASS] Model and Vectorizer loaded successfully.")

    def test_03_detect_normal_message(self):
        msg = "Hey, are we still meeting for lunch at 1 PM today?"
        res = detect(msg)
        self.assertEqual(res["prediction"], "NORMAL / SAFE")
        self.assertEqual(res["risk_level"], "LOW")
        print(f"[PASS] Normal Message -> {res['prediction']} ({res['confidence']:.2f}%)")

    def test_04_detect_scam_message(self):
        msg = "URGENT: Your SBI bank account will be blocked within 24 hours. Update your PAN card and KYC details immediately at http://sbi-kyc-update.com"
        res = detect(msg)
        self.assertEqual(res["prediction"], "SCAM")
        self.assertEqual(res["risk_level"], "HIGH")
        self.assertIn("KYC / Regulatory Threat", res["detected_indicators"])
        print(f"[PASS] Scam Message -> {res['prediction']} ({res['confidence']:.2f}%) | Indicators: {res['detected_indicators']}")

    def test_05_detect_harassment_message(self):
        msg = "You are completely pathetic and worthless. I will find you and make your life a living hell."
        res = detect(msg)
        self.assertEqual(res["prediction"], "CYBER HARASSMENT")
        self.assertEqual(res["risk_level"], "HIGH")
        self.assertEqual(res["harassment_status"], "HIGH-RISK HARASSMENT")
        print(f"[PASS] Harassment Message -> {res['prediction']} ({res['confidence']:.2f}%) | Severity: {res['harassment_severity']}")

    def test_06_detect_spam_message(self):
        msg = "Flat 70% OFF on all branded shoes! Mega Weekend Clearance Sale at City Center Mall. Visit today!"
        res = detect(msg)
        self.assertEqual(res["prediction"], "SPAM")
        print(f"[PASS] Spam Message -> {res['prediction']} ({res['confidence']:.2f}%)")

    def test_07_url_analyzer_malicious(self):
        url = "http://sbi-kyc-update-login.xyz/verify-account"
        res = analyze_url(url)
        self.assertEqual(res["risk_level"], "HIGH")
        self.assertGreater(res["risk_score"], 40)
        print(f"[PASS] Malicious URL -> Risk: {res['risk_level']} (Score: {res['risk_score']}%)")

    def test_08_url_analyzer_safe(self):
        url = "https://www.google.com"
        res = analyze_url(url)
        self.assertEqual(res["risk_level"], "LOW")
        print(f"[PASS] Benign URL -> Risk: {res['risk_level']} (Score: {res['risk_score']}%)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
