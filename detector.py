"""
Core Detection Engine for Scam and Cyber Harassment Detection System.
Provides the detect(text) function with ML classification, rule-based indicator scanning,
scam category detection, harassment severity analysis, and actionable security protocols.
"""

import os
import re
import joblib
import pandas as pd
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CURRENT_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(CURRENT_DIR, "vectorizer.pkl")

# Cached model & vectorizer
_MODEL = None
_VECTORIZER = None

# -----------------------------------------------------------------------------
# RULE-BASED SCAM INDICATORS & CATEGORY DEFINITIONS
# -----------------------------------------------------------------------------
SCAM_INDICATOR_PATTERNS = {
    "OTP / PIN Request": [r'\botp\b', r'\bpin\b', r'one\s*time\s*password', r'verification\s*code'],
    "Banking / Card Credential": [r'bank\s*account', r'credit\s*card', r'debit\s*card', r'\bcvv\b', r'net\s*banking', r'unfreeze\s*account', r'account\s*blocked'],
    "UPI / Payment Demands": [r'\bupi\b', r'transfer\s*money', r'send\s*money', r'scan\s*qr', r'wire\s*transfer', r'pay\s*fee'],
    "Urgency / Coercion": [r'\burgent\b', r'immediately', r'within\s*24\s*hours?', r'final\s*warning', r'account\s*suspend', r'deactivat'],
    "Prize / Lottery / Rewards": [r'lottery', r'claim\s*prize', r'won\s*[\$₹\d]', r'cash\s*reward', r'gift\s*card', r'jackpot', r'congratulations'],
    "Suspicious Links / Actions": [r'click\s*here', r'click\s*this\s*link', r'bit\.ly', r'update\s*kyc', r'verify\s*account', r'http[s]?://'],
    "Investment / Crypto Fraud": [r'double\s*your\s*money', r'guaranteed\s*returns', r'bitcoin', r'crypto', r'daily\s*profit', r'zero\s*risk'],
    "Fake Job / Task Fraud": [r'part\s*time\s*job', r'earn\s*[\$₹\d]+\s*/\s*day', r'rating\s*apps', r'work\s*from\s*home', r'like\s*videos'],
    "KYC / Regulatory Threat": [r'\bkyc\b', r'pan\s*card', r'aadhaar', r'sim\s*card\s*deactivat', r'electricity\s*disconnect', r'income\s*tax\s*refund']
}

# -----------------------------------------------------------------------------
# CYBER HARASSMENT PATTERNS & SEVERITY
# -----------------------------------------------------------------------------
HARASSMENT_PATTERNS = {
    "Direct Threat / Violence": [r'kill\s*you', r'destroy\s*everything', r'make\s*you\s*pay', r'won\'t\s*walk\s*away', r'living\s*hell', r'watch\s*your\s*back', r'come\s*to\s*your\s*house'],
    "Doxxing / Blackmail": [r'know\s*where\s*you\s*live', r'leak\s*all\s*your', r'private\s*pictures', r'private\s*photos', r'hacked\s*your\s*webcam', r'post\s*your\s*home\s*address', r'send\s*to\s*your\s*family'],
    "Severe Cyberbullying / Abuse": [r'pathetic\s*and\s*worthless', r'ugly\s*and\s*disgusting', r'waste\s*of\s*space', r'disgrace\s*to', r'go\s*die', r'nobody\s*wants\s*you', r'piece\s*of\s*trash'],
    "Intimidation / Stalking": [r'tracking\s*every\s*move', r'cannot\s*hide', r'find\s*you\s*after', r'spread\s*humiliating\s*rumors']
}


def load_artifacts():
    """Loads trained model and vectorizer with auto-training if missing."""
    global _MODEL, _VECTORIZER
    if _MODEL is None or _VECTORIZER is None:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
            # Auto train if artifacts are not yet generated
            from train_model import train_and_save_models
            train_and_save_models()

        _MODEL = joblib.load(MODEL_PATH)
        _VECTORIZER = joblib.load(VECTORIZER_PATH)
    return _MODEL, _VECTORIZER


def scan_scam_indicators(text: str) -> tuple[list[str], str]:
    """Scans text for scam indicators and determines specific scam category."""
    detected = []
    text_lower = text.lower()

    category_scores = {
        "Phishing": 0,
        "OTP Scam": 0,
        "Banking Scam": 0,
        "Lottery Scam": 0,
        "Investment Scam": 0,
        "Job Scam": 0,
        "Other": 0
    }

    for indicator_name, patterns in SCAM_INDICATOR_PATTERNS.items():
        matched = False
        for pattern in patterns:
            if re.search(pattern, text_lower):
                matched = True
                break
        if matched:
            detected.append(indicator_name)
            if "OTP" in indicator_name:
                category_scores["OTP Scam"] += 3
            elif "Banking" in indicator_name or "KYC" in indicator_name:
                category_scores["Banking Scam"] += 2
                category_scores["Phishing"] += 2
            elif "Prize" in indicator_name:
                category_scores["Lottery Scam"] += 3
            elif "Investment" in indicator_name:
                category_scores["Investment Scam"] += 3
            elif "Job" in indicator_name:
                category_scores["Job Scam"] += 3
            elif "Suspicious Links" in indicator_name:
                category_scores["Phishing"] += 2

    # Determine highest scoring scam category
    best_cat = max(category_scores, key=category_scores.get)
    scam_category = best_cat if category_scores[best_cat] > 0 else "General Scam / Phishing"

    return detected, scam_category


def evaluate_harassment(text: str) -> tuple[str, str, list[str]]:
    """Evaluates harassment status, severity, and detected harassment patterns."""
    text_lower = text.lower()
    matched_flags = []
    severity_score = 0

    for category, patterns in HARASSMENT_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_lower):
                matched_flags.append(category)
                if "Threat" in category or "Doxxing" in category:
                    severity_score += 3
                else:
                    severity_score += 2
                break

    if severity_score >= 3:
        status = "HIGH-RISK HARASSMENT"
        severity = "High"
    elif severity_score >= 1:
        status = "POSSIBLE HARASSMENT"
        severity = "Medium"
    else:
        status = "SAFE"
        severity = "Low"

    return status, severity, matched_flags


def detect(text: str) -> dict:
    """
    Main real-time detection function.
    Combines Machine Learning classification with rule-based heuristics.
    
    Returns:
        dict containing:
        - prediction (NORMAL / SAFE, SCAM, CYBER HARASSMENT, SPAM)
        - risk_level (LOW, MEDIUM, HIGH)
        - confidence (float percentage)
        - detected_indicators (list of strings)
        - scam_category (str)
        - harassment_status (str)
        - harassment_severity (str)
        - recommended_action (str)
        - probabilities (dict of class: prob)
    """
    from train_model import clean_text

    if not text or not isinstance(text, str) or not text.strip():
        return {
            "prediction": "NORMAL / SAFE",
            "risk_level": "LOW",
            "confidence": 0.0,
            "detected_indicators": ["No content provided"],
            "scam_category": "None",
            "harassment_status": "SAFE",
            "harassment_severity": "Low",
            "recommended_action": "Please enter a non-empty message to analyze.",
            "probabilities": {"NORMAL": 100.0, "SCAM": 0.0, "CYBER HARASSMENT": 0.0, "SPAM": 0.0}
        }

    model, vectorizer = load_artifacts()

    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])

    # Model inference
    raw_pred = model.predict(features)[0]

    # Calculate probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = model.classes_
        prob_dict = {cls: float(np.round(p * 100, 2)) for cls, p in zip(classes, probs)}
        confidence = prob_dict.get(raw_pred, 0.0)
    else:
        prob_dict = {raw_pred: 100.0}
        confidence = 100.0

    # Rule-based detections
    scam_indicators, scam_category = scan_scam_indicators(text)
    harassment_status, harassment_severity, harassment_flags = evaluate_harassment(text)

    all_indicators = scam_indicators + harassment_flags

    # Normalize prediction display label
    display_pred = raw_pred
    if raw_pred == "NORMAL":
        display_pred = "NORMAL / SAFE"

    # Hybrid Risk Assessment (Combining ML + Rule Indicators)
    if raw_pred in ["SCAM", "CYBER HARASSMENT"] or harassment_severity == "High" or len(scam_indicators) >= 2:
        risk_level = "HIGH"
    elif raw_pred == "SPAM" or len(all_indicators) >= 1 or harassment_severity == "Medium":
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    # Action Recommendations
    if raw_pred == "SCAM" or (raw_pred != "CYBER HARASSMENT" and len(scam_indicators) >= 2):
        rec_action = (
            "Do not click any embedded link. Never provide OTP, banking PINs, or passwords. "
            "Block and report the sender immediately to the National Cybercrime Portal (1930 / cybercrime.gov.in)."
        )
    elif raw_pred == "CYBER HARASSMENT" or harassment_status != "SAFE":
        rec_action = (
            "Do NOT engage or retaliate against the aggressor. "
            "Preserve timestamped screenshots as digital evidence. "
            "Block the account across all platforms and lodge a formal cyber harassment complaint with authorities."
        )
    elif raw_pred == "SPAM":
        rec_action = (
            "Unsolicited marketing or promotional message detected. "
            "Avoid sharing personal details. Use 'Unsubscribe' or mark as spam in your messaging application."
        )
    else:
        rec_action = "Message appears safe and legitimate. Standard digital vigilance recommended."

    if not all_indicators:
        all_indicators = ["No high-risk keywords or malicious indicators detected"]

    return {
        "text": text,
        "prediction": display_pred,
        "risk_level": risk_level,
        "confidence": confidence,
        "detected_indicators": all_indicators,
        "scam_category": scam_category if raw_pred == "SCAM" else "N/A",
        "harassment_status": harassment_status,
        "harassment_severity": harassment_severity,
        "recommended_action": rec_action,
        "probabilities": prob_dict
    }


if __name__ == "__main__":
    sample = "CONGRATULATIONS! You won ₹1,00,000 lottery. Click bit.ly/claim-prize now to claim your cash reward!"
    res = detect(sample)
    print(f"Prediction: {res['prediction']} ({res['confidence']}%) | Risk: {res['risk_level']}")
    print(f"Indicators: {res['detected_indicators']}")
    print(f"Action: {res['recommended_action']}")
