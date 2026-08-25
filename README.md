# 🛡️ AI SCAM AND CYBER HARASSMENT DETECTION SYSTEM USING ML

**AI-Powered Cybersecurity Detection and Risk Assessment Platform**  
*B.Tech Computer Science and Engineering Major Project*

---

## 📌 Project Architecture

```text
scam_cyber_harassment/
│
├── app.py                             # Main Streamlit Cybersecurity Dashboard
├── train_model.py                     # ML training, evaluation & metrics export pipeline
├── detector.py                        # Core real-time detection & indicator engine
├── url_analyzer.py                    # URL heuristic & phishing link scanner
├── scam_cyber_harassment_dataset.csv  # 4-Class balanced dataset (NORMAL, SCAM, CYBER HARASSMENT, SPAM)
├── model.pkl                          # Serialized best trained ML model
├── vectorizer.pkl                     # Serialized TF-IDF feature extractor
├── detection_history.csv              # Audit log & detection session history
├── evaluation_metrics.json            # Model benchmark results & confusion matrix data
├── requirements.txt                   # Dependency specifications
└── README.md                          # Documentation & execution guide
```

---

## 🚀 Installation & Quick Start

### 1. Prerequisites
- Python 3.9 to 3.12 installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Machine Learning Models
```bash
python train_model.py
```

### 4. Launch the Cybersecurity Dashboard
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

---

## 🛡️ Target Detection Classes

1. 🟢 **NORMAL / SAFE:** Everyday personal, academic, and business communication.
2. 🟠 **SCAM:** Financial phishing, lottery scams, fake KYC, bank fraud, and crypto schemes.
3. 🔴 **CYBER HARASSMENT:** Online harassment, toxic abuse, intimidation, blackmail, and death threats.
4. 🟣 **SPAM:** Unsolicited commercial advertising and marketing promotions.

---

## 🔍 Modules & Capabilities

- **🏠 Main Dashboard:** Real-time KPI threat cards (Total Analyzed, Safe, Scam, Harassment, High Risk), threat distribution donut charts, quick scanner, and recent threat table.
- **🔍 Message Analyzer:** Real-time text analysis returning Prediction, Risk Level (`LOW`, `MEDIUM`, `HIGH`), Confidence %, Detected Indicators, and Recommended Actions.
- **🔗 URL / Phishing Analyzer:** Heuristic inspection of protocol (HTTP vs HTTPS), IP hostnames, domain patterns, shortening services, and suspicious keywords.
- **🚨 Harassment Analyzer:** Dedicated severity evaluation (`Low`, `Medium`, `High`) and digital safety response protocols.
- **🧠 Scam Indicator Scanner:** Automated keyword/regex extraction for OTPs, PINs, CVV, bank alerts, and urgent coercion phrases.
- **📊 Analytics:** Interactive Plotly charts for class distributions, risk severity, detection trends, and scam sub-categories.
- **📜 Detection History:** Filterable threat log with 1-click **CSV Download** and clear history capabilities.
- **🤖 ML Model Performance:** Algorithm comparison (Logistic Regression, Naive Bayes, Linear SVM), Confusion Matrix, and 1-click retraining.
- **⚙️ System Information:** Technical specifications and academic prototype disclosures.
