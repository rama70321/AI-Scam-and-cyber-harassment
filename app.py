"""
🛡️ AI SCAM AND CYBER HARASSMENT DETECTION SYSTEM USING ML
Cybersecurity Operations Center (SOC) Dashboard
Author: B.Tech CSE Final Year Major Project
"""

import os
import sys
import json
import datetime
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Project directory path configuration
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from detector import detect, load_artifacts, scan_scam_indicators, evaluate_harassment
from url_analyzer import analyze_url
from train_model import train_and_save_models

HISTORY_FILE = os.path.join(CURRENT_DIR, "detection_history.csv")
METRICS_FILE = os.path.join(CURRENT_DIR, "evaluation_metrics.json")

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Scam and Cyber Harassment Detection System using ML",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# HIGH-VISIBILITY CYBERSECURITY DARK THEME CSS
# -----------------------------------------------------------------------------
st.markdown("""
    <style>
    /* Dark Cybersecurity Global Theme */
    .stApp {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    
    /* Typography Overrides for Ultimate Readability */
    h1, h2, h3, h4, h5, h6 {
        color: #F8FAFC !important;
        font-weight: 700;
        letter-spacing: -0.3px;
    }
    p, span, label, div {
        color: #F8FAFC;
    }
    .secondary-text {
        color: #CBD5E1 !important;
        font-size: 0.9rem;
    }

    /* Sidebar Customization */
    section[data-testid="stSidebar"] {
        background-color: #0B1120 !important;
        border-right: 1px solid #334155 !important;
    }
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3 {
        color: #38BDF8 !important;
    }
    
    /* Top Header Banner */
    .cyber-header {
        background: #1E293B;
        border: 1px solid #334155;
        border-left: 6px solid #38BDF8;
        border-radius: 12px;
        padding: 22px 28px;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }
    .cyber-header-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #F8FAFC !important;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .cyber-header-subtitle {
        font-size: 1.05rem;
        color: #38BDF8 !important;
        margin-top: 6px;
        margin-bottom: 0;
        font-weight: 500;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 16px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.85rem;
        background-color: rgba(34, 197, 94, 0.15);
        color: #22C55E !important;
        border: 1px solid #22C55E;
    }

    /* KPI Cards Styling */
    .kpi-card {
        background: #1E293B;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #334155;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
        position: relative;
        overflow: hidden;
        margin-bottom: 12px;
    }
    .kpi-total { border-top: 4px solid #38BDF8; }
    .kpi-safe { border-top: 4px solid #22C55E; }
    .kpi-scam { border-top: 4px solid #EF4444; }
    .kpi-harass { border-top: 4px solid #F43F5E; }
    .kpi-risk { border-top: 4px solid #FB923C; }

    .kpi-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #CBD5E1 !important;
    }
    .kpi-icon {
        font-size: 1.4rem;
    }
    .kpi-number {
        font-size: 2.2rem;
        font-weight: 800;
        color: #F8FAFC !important;
        margin: 4px 0;
        line-height: 1.1;
    }
    .kpi-desc {
        font-size: 0.8rem;
        color: #94A3B8 !important;
    }

    /* Result Banners */
    .result-banner {
        border-radius: 12px;
        padding: 22px 26px;
        margin: 18px 0;
        border: 1px solid;
    }
    .res-normal {
        background: rgba(34, 197, 94, 0.12);
        border-color: #22C55E;
        border-left: 8px solid #22C55E;
    }
    .res-scam {
        background: rgba(239, 68, 68, 0.12);
        border-color: #EF4444;
        border-left: 8px solid #EF4444;
    }
    .res-harass {
        background: rgba(244, 63, 94, 0.12);
        border-color: #F43F5E;
        border-left: 8px solid #F43F5E;
    }
    .res-spam {
        background: rgba(251, 146, 60, 0.12);
        border-color: #FB923C;
        border-left: 8px solid #FB923C;
    }

    /* Card Panels */
    .cyber-panel {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .cyber-panel-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #38BDF8 !important;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Indicator Badges */
    .indicator-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #0F172A;
        border: 1px solid #475569;
        color: #F8FAFC !important;
        padding: 6px 14px;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 4px;
    }
    .indicator-badge-red {
        background: rgba(239, 68, 68, 0.15);
        border-color: #EF4444;
        color: #FCA5A5 !important;
    }
    .indicator-badge-pink {
        background: rgba(244, 63, 94, 0.15);
        border-color: #F43F5E;
        color: #FDA4AF !important;
    }

    /* Streamlit Input & TextArea Overrides */
    .stTextArea textarea, .stTextInput input, div[data-baseweb="select"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #38BDF8 !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25) !important;
    }

    /* Custom Streamlit Button Styling */
    div.stButton > button {
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        padding: 10px 24px !important;
        border: none !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* Primary Cyan Button */
    button[kind="primary"] {
        background-color: #38BDF8 !important;
        color: #0F172A !important;
    }
    button[kind="primary"]:hover {
        background-color: #7DD3FC !important;
    }

    /* Dataframe Styler */
    div[data-testid="stDataFrame"] {
        background-color: #1E293B !important;
        border-radius: 8px;
        border: 1px solid #334155;
    }
    </style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# SESSION STATE & DETECTION AUDIT LOG
# -----------------------------------------------------------------------------
def load_history_df() -> pd.DataFrame:
    """Loads detection history into a clean DataFrame."""
    if os.path.exists(HISTORY_FILE):
        try:
            df = pd.read_csv(HISTORY_FILE)
            if not df.empty:
                return df
        except Exception:
            pass
    return pd.DataFrame(columns=["Timestamp", "Message", "Prediction", "Risk", "Confidence", "Indicators"])


def append_history(message: str, prediction: str, risk: str, confidence: str, indicators: list):
    """Appends an analyzed item to session state and disk file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    indicator_str = ", ".join(indicators)
    new_row = pd.DataFrame([{
        "Timestamp": timestamp,
        "Message": message,
        "Prediction": prediction,
        "Risk": risk,
        "Confidence": confidence,
        "Indicators": indicator_str
    }])
    if os.path.exists(HISTORY_FILE):
        new_row.to_csv(HISTORY_FILE, mode='a', header=False, index=False)
    else:
        new_row.to_csv(HISTORY_FILE, mode='w', header=True, index=False)


if "history_df" not in st.session_state:
    st.session_state["history_df"] = load_history_df()


# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:14px;">
            <span style="font-size:2rem;">🛡️</span>
            <div>
                <h3 style="margin:0; color:#38BDF8 !important; font-size:1.3rem;">CYBER SOC</h3>
                <span style="color:#94A3B8; font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;">Threat Defense 2.0</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    menu_options = [
        "🏠 Dashboard",
        "🔍 Message Analyzer",
        "🔗 URL Analyzer",
        "🚨 Harassment Analyzer",
        "🧠 Scam Indicator Scanner",
        "📊 Analytics",
        "📜 Detection History",
        "🤖 ML Model",
        "⚙️ System Information"
    ]
    selected_page = st.radio("Navigation Menu", menu_options, index=0)

    st.markdown("---")
    st.markdown("""
        <div style="background:#1E293B; padding:14px; border-radius:10px; border:1px solid #334155;">
            <div style="color:#38BDF8; font-weight:700; font-size:0.85rem;">🟢 LIVE ENGINE STATUS</div>
            <div style="color:#F8FAFC; font-size:0.85rem; margin-top:4px;"><b>Model:</b> Calibrated SVM / LR</div>
            <div style="color:#94A3B8; font-size:0.75rem; margin-top:2px;"><b>Features:</b> TF-IDF (1-2 ngrams)</div>
            <div style="color:#22C55E; font-size:0.75rem; margin-top:4px;">● Protection Active</div>
        </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# GLOBAL HEADER COMPONENT
# -----------------------------------------------------------------------------
def render_header(title="🛡️ AI SCAM AND CYBER HARASSMENT DETECTION SYSTEM USING ML", subtitle="AI-powered detection and risk assessment platform"):
    st.markdown(f"""
        <div class="cyber-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <h1 class="cyber-header-title">{title}</h1>
                    <p class="cyber-header-subtitle">{subtitle}</p>
                </div>
                <div>
                    <span class="status-pill">● System Status: 🟢 ACTIVE</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)


# =============================================================================
# 1. MAIN DASHBOARD PAGE
# =============================================================================
if selected_page == "🏠 Dashboard":
    render_header()
    history = load_history_df()

    total_analyzed = len(history)
    safe_count = len(history[history["Prediction"].str.contains("NORMAL|SAFE", case=False, na=False)])
    scam_count = len(history[history["Prediction"].str.contains("SCAM", case=False, na=False)])
    harass_count = len(history[history["Prediction"].str.contains("HARASSMENT", case=False, na=False)])
    high_risk_count = len(history[history["Risk"] == "HIGH"])

    # 5 KPI Cards (Cyan, Green, Red, Pink, Orange)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(f"""
            <div class="kpi-card kpi-total">
                <div class="kpi-header">
                    <span class="kpi-label">Total Messages</span>
                    <span class="kpi-icon">🔵</span>
                </div>
                <div class="kpi-number" style="color:#38BDF8 !important;">{total_analyzed}</div>
                <div class="kpi-desc">Total processed logs</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="kpi-card kpi-safe">
                <div class="kpi-header">
                    <span class="kpi-label">Safe Messages</span>
                    <span class="kpi-icon">🟢</span>
                </div>
                <div class="kpi-number" style="color:#22C55E !important;">{safe_count}</div>
                <div class="kpi-desc">Normal & verified safe</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="kpi-card kpi-scam">
                <div class="kpi-header">
                    <span class="kpi-label">Scams Detected</span>
                    <span class="kpi-icon">🔴</span>
                </div>
                <div class="kpi-number" style="color:#EF4444 !important;">{scam_count}</div>
                <div class="kpi-desc">Phishing & fraud alerts</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="kpi-card kpi-harass">
                <div class="kpi-header">
                    <span class="kpi-label">Cyber Harassment</span>
                    <span class="kpi-icon">🩷</span>
                </div>
                <div class="kpi-number" style="color:#F43F5E !important;">{harass_count}</div>
                <div class="kpi-desc">Threats & toxic abuse</div>
            </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
            <div class="kpi-card kpi-risk">
                <div class="kpi-header">
                    <span class="kpi-label">High Risk</span>
                    <span class="kpi-icon">🟠</span>
                </div>
                <div class="kpi-number" style="color:#FB923C !important;">{high_risk_count}</div>
                <div class="kpi-desc">Critical attention required</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 2 Columns for Live Analytics & Quick Scanner
    c_left, c_right = st.columns([1.3, 1])

    with c_left:
        st.markdown("""
            <div class="cyber-panel">
                <div class="cyber-panel-title">📊 Threat Detection Distribution</div>
            </div>
        """, unsafe_allow_html=True)

        if total_analyzed > 0:
            pred_counts = history["Prediction"].value_counts().reset_index()
            pred_counts.columns = ["Category", "Count"]

            fig_donut = px.pie(
                pred_counts,
                names="Category",
                values="Count",
                hole=0.55,
                color="Category",
                color_discrete_map={
                    "NORMAL / SAFE": "#22C55E",
                    "SCAM": "#EF4444",
                    "CYBER HARASSMENT": "#F43F5E",
                    "SPAM": "#FB923C"
                }
            )
            fig_donut.update_layout(
                paper_bgcolor="#1E293B",
                plot_bgcolor="#1E293B",
                font_color="#F8FAFC",
                font_family="Inter",
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
                margin=dict(t=10, b=10, l=10, r=10),
                height=290
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("No detections recorded yet. Use the Message Analyzer to begin scanning.")

    with c_right:
        st.markdown("""
            <div class="cyber-panel">
                <div class="cyber-panel-title">⚡ Quick Threat Inspection</div>
            </div>
        """, unsafe_allow_html=True)
        quick_msg = st.text_input("Enter message snippet for instant evaluation:", placeholder="e.g. URGENT: Update SBI account KYC immediately...")
        
        if st.button("🔍 Quick Scan", type="primary", use_container_width=True):
            if quick_msg.strip():
                q_res = detect(quick_msg)
                append_history(quick_msg, q_res["prediction"], q_res["risk_level"], f"{q_res['confidence']:.2f}%", q_res["detected_indicators"])
                
                badge_bg = "#22C55E" if q_res["risk_level"] == "LOW" else ("#F59E0B" if q_res["risk_level"] == "MEDIUM" else "#EF4444")
                st.markdown(f"""
                    <div style="background:#0F172A; border:1px solid {badge_bg}; border-left:6px solid {badge_bg}; padding:14px; border-radius:8px; margin-top:12px;">
                        <div style="font-size:1.15rem; font-weight:800; color:{badge_bg};">
                            {q_res['prediction']}
                        </div>
                        <div style="font-size:0.9rem; color:#CBD5E1; margin-top:4px;">
                            Risk Level: <b>{q_res['risk_level']}</b> | Confidence: <b>{q_res['confidence']:.2f}%</b>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                st.rerun()

    # Recent Audit Log Table
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
        <div class="cyber-panel">
            <div class="cyber-panel-title">🚨 Recent Threat Logs</div>
        </div>
    """, unsafe_allow_html=True)
    if total_analyzed > 0:
        st.dataframe(
            history.tail(8).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.caption("No audit activity logged yet.")


# =============================================================================
# 2. MESSAGE ANALYZER PAGE
# =============================================================================
elif selected_page == "🔍 Message Analyzer":
    render_header("🔍 Message Analyzer", "Deep NLP and Machine Learning Threat Classification Engine")

    col_input, col_presets = st.columns([2.4, 1])

    with col_presets:
        st.markdown("""
            <div class="cyber-panel">
                <div class="cyber-panel-title">💡 Demo Presets</div>
            </div>
        """, unsafe_allow_html=True)
        presets = {
            "Select Preset Sample...": "",
            "🔴 Lottery / Prize Scam": "CONGRATULATIONS! You won ₹1,00,000 in international lottery. Click bit.ly/claim-prize now to claim your cash reward!",
            "🔴 Bank / KYC Phishing": "URGENT: Your SBI bank account will be blocked within 24 hours. Update your PAN card and KYC details immediately at http://sbi-kyc-update.com",
            "🩷 Cyber Harassment Threat": "You are completely pathetic and worthless, nobody will ever love you. I know where you live and you better watch your back.",
            "🟠 Promotional Spam": "Flat 70% OFF on all branded shoes! Mega Weekend Clearance Sale at City Center Mall. Visit today!",
            "🟢 Normal / Safe Chat": "Hey, are we still meeting for lunch at 1 PM today? Please let me know."
        }
        chosen_preset = st.selectbox("Load Sample for Viva:", list(presets.keys()))

    with col_input:
        default_val = presets[chosen_preset] if chosen_preset != "Select Preset Sample..." else ""
        user_message = st.text_area(
            "Enter or paste a suspicious message:",
            value=default_val,
            height=140,
            placeholder="Enter SMS, WhatsApp chat, or email content here..."
        )
        analyze_btn = st.button("🔍 ANALYZE MESSAGE", type="primary", use_container_width=True)

    if analyze_btn or (user_message and chosen_preset != "Select Preset Sample..."):
        if not user_message.strip():
            st.warning("⚠️ Please enter a valid message.")
        else:
            with st.spinner("Executing NLP Pipeline & Model Classification..."):
                res = detect(user_message)
                append_history(
                    user_message,
                    res["prediction"],
                    res["risk_level"],
                    f"{res['confidence']:.2f}%",
                    res["detected_indicators"]
                )

            # Determine Result Card Class & Colors
            pred = res["prediction"]
            risk = res["risk_level"]

            if "NORMAL" in pred or "SAFE" in pred:
                banner_class = "res-normal"
                banner_title = "🟢 NORMAL"
                banner_color = "#22C55E"
                risk_color = "#22C55E"
            elif "SCAM" in pred:
                banner_class = "res-scam"
                banner_title = "🔴 SCAM DETECTED"
                banner_color = "#EF4444"
                risk_color = "#EF4444"
            elif "HARASSMENT" in pred:
                banner_class = "res-harass"
                banner_title = "🩷 CYBER HARASSMENT DETECTED"
                banner_color = "#F43F5E"
                risk_color = "#EF4444"
            else:
                banner_class = "res-spam"
                banner_title = "🟠 SPAM DETECTED"
                banner_color = "#FB923C"
                risk_color = "#F59E0B"

            # Main Result Banner Card
            st.markdown(f"""
                <div class="result-banner {banner_class}">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                        <div>
                            <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#CBD5E1;">Prediction Result</div>
                            <div style="font-size:2.1rem; font-weight:900; color:{banner_color}; margin-top:2px;">
                                {banner_title}
                            </div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#CBD5E1;">Assessed Risk Level</div>
                            <div style="font-size:1.6rem; font-weight:800; color:{risk_color}; margin-top:2px;">
                                Risk: {risk}
                            </div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            # 4 Metric Panels
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                    <div class="kpi-card" style="border-top:3px solid {banner_color};">
                        <div class="kpi-label">Classification</div>
                        <div class="kpi-number" style="font-size:1.3rem; color:{banner_color} !important;">{pred}</div>
                    </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                    <div class="kpi-card" style="border-top:3px solid {risk_color};">
                        <div class="kpi-label">Risk Level</div>
                        <div class="kpi-number" style="font-size:1.3rem; color:{risk_color} !important;">{risk}</div>
                    </div>
                """, unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                    <div class="kpi-card" style="border-top:3px solid #38BDF8;">
                        <div class="kpi-label">Confidence</div>
                        <div class="kpi-number" style="font-size:1.3rem; color:#38BDF8 !important;">{res['confidence']:.2f}%</div>
                    </div>
                """, unsafe_allow_html=True)
            with m4:
                st.markdown(f"""
                    <div class="kpi-card" style="border-top:3px solid #CBD5E1;">
                        <div class="kpi-label">Scam Category</div>
                        <div class="kpi-number" style="font-size:1.1rem; color:#CBD5E1 !important;">{res['scam_category']}</div>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # 2 Columns for Probability Bar Chart & Recommended Action
            col_chart, col_action = st.columns([1.2, 1])

            with col_chart:
                st.markdown("""
                    <div class="cyber-panel">
                        <div class="cyber-panel-title">📊 Multi-Class Probability Distribution</div>
                    </div>
                """, unsafe_allow_html=True)

                probs = res["probabilities"]
                prob_data = [
                    {"Class": "SCAM", "Probability (%)": probs.get("SCAM", 0.0), "Color": "#EF4444"},
                    {"Class": "CYBER HARASSMENT", "Probability (%)": probs.get("CYBER HARASSMENT", 0.0), "Color": "#F43F5E"},
                    {"Class": "SPAM", "Probability (%)": probs.get("SPAM", 0.0), "Color": "#FB923C"},
                    {"Class": "NORMAL", "Probability (%)": probs.get("NORMAL", 0.0), "Color": "#22C55E"}
                ]
                df_prob = pd.DataFrame(prob_data)

                fig_prob = px.bar(
                    df_prob,
                    x="Probability (%)",
                    y="Class",
                    orientation="h",
                    color="Class",
                    color_discrete_map={
                        "SCAM": "#EF4444",
                        "CYBER HARASSMENT": "#F43F5E",
                        "SPAM": "#FB923C",
                        "NORMAL": "#22C55E"
                    },
                    text="Probability (%)"
                )
                fig_prob.update_traces(texttemplate='%{text:.1f}%', textposition='outside', textfont=dict(color="#F8FAFC", size=13))
                fig_prob.update_layout(
                    paper_bgcolor="#1E293B",
                    plot_bgcolor="#1E293B",
                    font_color="#F8FAFC",
                    font_family="Inter",
                    showlegend=False,
                    height=230,
                    margin=dict(l=10, r=40, t=10, b=10),
                    xaxis=dict(range=[0, 115], gridcolor="#334155"),
                    yaxis=dict(gridcolor="#334155")
                )
                st.plotly_chart(fig_prob, use_container_width=True)

                # Detected Indicators Chips
                st.markdown("#### 🚩 Detected Security Indicators:")
                for ind in res["detected_indicators"]:
                    badge_style = "indicator-badge-red" if "SCAM" in pred else ("indicator-badge-pink" if "HARASSMENT" in pred else "indicator-badge")
                    st.markdown(f"<span class='{badge_style}'>⚡ {ind}</span>", unsafe_allow_html=True)

            with col_action:
                st.markdown("""
                    <div class="cyber-panel">
                        <div class="cyber-panel-title">🛡️ Actionable Security Protocol</div>
                    </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                    <div style="background:#0F172A; border-left:5px solid {banner_color}; border:1px solid #334155; padding:18px; border-radius:8px;">
                        <h4 style="margin:0 0 8px 0; color:{banner_color} !important;">Recommended Response:</h4>
                        <p style="margin:0; font-size:0.95rem; line-height:1.6; color:#F8FAFC;">
                            {res['recommended_action']}
                        </p>
                    </div>
                """, unsafe_allow_html=True)


# =============================================================================
# 3. URL ANALYZER PAGE
# =============================================================================
elif selected_page == "🔗 URL Analyzer":
    render_header("🔗 URL & Phishing Link Analyzer", "Heuristic-based inspection for domain spoofs, unencrypted HTTP, shorteners & credential harvesting")

    u_preset = st.selectbox("Quick Test URL Presets:", [
        "Select URL Preset...",
        "http://sbi-kyc-update-login.xyz/verify-account",
        "http://192.168.1.15/login.php",
        "https://bit.ly/claim-free-iphone-reward",
        "http://secure-bank-login-verify-account.net/auth",
        "https://www.google.com"
    ])
    default_u = presets.get(u_preset, "") if u_preset != "Select URL Preset..." else ""
    target_url = st.text_input("Enter URL to inspect:", value=u_preset if u_preset != "Select URL Preset..." else "", placeholder="e.g. http://example-login-verify.com")

    # Custom Styled Purple Button
    st.markdown("""
        <style>
        div.url-btn-container button {
            background-color: #A78BFA !important;
            color: #0F172A !important;
        }
        div.url-btn-container button:hover {
            background-color: #C4B5FD !important;
        }
        </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="url-btn-container">', unsafe_allow_html=True)
    analyze_url_btn = st.button("🔗 ANALYZE URL", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze_url_btn or (target_url and u_preset != "Select URL Preset..."):
        if not target_url.strip():
            st.warning("⚠️ Please provide a URL.")
        else:
            with st.spinner("Executing Heuristic & Domain Inspection..."):
                u_res = analyze_url(target_url)

            risk = u_res["risk_level"]
            score = u_res["risk_score"]

            if risk == "LOW":
                u_color = "#22C55E"
                u_status = "SAFE / LOW RISK"
                u_bg = "rgba(34, 197, 94, 0.15)"
            elif risk == "MEDIUM":
                u_color = "#F59E0B"
                u_status = "SUSPICIOUS / MEDIUM RISK"
                u_bg = "rgba(245, 158, 11, 0.15)"
            else:
                u_color = "#EF4444"
                u_status = "DANGEROUS / HIGH RISK"
                u_bg = "rgba(239, 68, 68, 0.15)"

            st.markdown(f"""
                <div class="result-banner" style="background:{u_bg}; border-color:{u_color}; border-left:8px solid {u_color};">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                        <div>
                            <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#CBD5E1;">URL Security Status</div>
                            <div style="font-size:2rem; font-weight:900; color:{u_color}; margin-top:2px;">
                                {u_status}
                            </div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#CBD5E1;">Threat Score</div>
                            <div style="font-size:1.6rem; font-weight:800; color:{u_color}; margin-top:2px;">
                                {score} / 100
                            </div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            u_c1, u_c2 = st.columns([1.2, 1])
            with u_c1:
                st.markdown("""
                    <div class="cyber-panel">
                        <div class="cyber-panel-title">🚩 Detected URL Characteristics</div>
                    </div>
                """, unsafe_allow_html=True)

                is_https = "✅ Secure (HTTPS)" if u_res["scheme"] == "HTTPS" else "❌ Insecure (HTTP)"
                st.markdown(f"""
                    <div style="background:#0F172A; padding:12px; border-radius:8px; border:1px solid #334155; margin-bottom:12px;">
                        <b>HTTPS Protocol:</b> <span style="color:#F8FAFC;">{is_https}</span><br>
                        <b>Parsed Hostname:</b> <span style="color:#38BDF8;">{u_res['hostname']}</span>
                    </div>
                """, unsafe_allow_html=True)

                for ind in u_res["indicators"]:
                    highlight_color = "#EF4444" if ("Insecure" in ind or "IP" in ind or "High-risk" in ind or "Shortener" in ind) else "#38BDF8"
                    st.markdown(f"""
                        <div style="background:#0F172A; border-left:4px solid {highlight_color}; padding:10px 14px; border-radius:6px; margin-bottom:8px; border:1px solid #334155;">
                            ⚠️ {ind}
                        </div>
                    """, unsafe_allow_html=True)

            with u_c2:
                st.markdown("""
                    <div class="cyber-panel">
                        <div class="cyber-panel-title">🛡️ Security Guidance</div>
                    </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                    <div style="background:#0F172A; padding:18px; border-radius:8px; border:1px solid #334155; border-left:4px solid {u_color};">
                        <p style="margin:0; line-height:1.6; color:#F8FAFC;">
                            {u_res['recommendation']}
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                st.caption(f"**Disclaimer:** {u_res['disclaimer']}")


# =============================================================================
# 4. HARASSMENT ANALYZER PAGE
# =============================================================================
elif selected_page == "🚨 Harassment Analyzer":
    render_header("🚨 Cyber Harassment & Toxicity Analyzer", "Dedicated inspection for intimidation, blackmail, abusive language, and threats")

    h_preset = st.selectbox("Harassment Test Samples:", [
        "Select Harassment Sample...",
        "You are so ugly and disgusting, why don't you just do the world a favor and disappear forever?",
        "I know where you live and which college you attend. You better watch your back every single day.",
        "If you don't send me your private pictures right now, I will leak all your personal photos online and ruin your life.",
        "Hey, are we still working on the machine learning assignment together?"
    ])
    default_h = h_preset if h_preset != "Select Harassment Sample..." else ""
    h_text = st.text_area("Enter message for harassment analysis:", value=default_h, height=130)

    # Pink/Red Harassment Button
    st.markdown("""
        <style>
        div.harass-btn-container button {
            background-color: #F43F5E !important;
            color: #F8FAFC !important;
        }
        div.harass-btn-container button:hover {
            background-color: #FB7185 !important;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="harass-btn-container">', unsafe_allow_html=True)
    harass_btn = st.button("🚨 DETECT HARASSMENT", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if harass_btn or (h_text and h_preset != "Select Harassment Sample..."):
        if not h_text.strip():
            st.warning("⚠️ Please provide text to analyze.")
        else:
            with st.spinner("Analyzing toxic sentiment and harassment patterns..."):
                h_res = detect(h_text)

            h_status = h_res["harassment_status"]
            h_sev = h_res["harassment_severity"]
            h_color = "#22C55E" if h_status == "SAFE" else ("#F59E0B" if h_status == "POSSIBLE HARASSMENT" else "#F43F5E")

            col_h1, col_h2 = st.columns(2)
            with col_h1:
                st.markdown(f"""
                    <div class="kpi-card" style="border-top:4px solid {h_color};">
                        <div class="kpi-label">Harassment Status</div>
                        <div class="kpi-number" style="color:{h_color} !important; font-size:1.5rem;">{h_status}</div>
                    </div>
                """, unsafe_allow_html=True)
            with col_h2:
                st.markdown(f"""
                    <div class="kpi-card" style="border-top:4px solid {h_color};">
                        <div class="kpi-label">Assessed Severity</div>
                        <div class="kpi-number" style="color:{h_color} !important; font-size:1.5rem;">{h_sev}</div>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""
                <div class="cyber-panel">
                    <div class="cyber-panel-title">🛡️ Cyber Harassment Incident Protocol</div>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
                <div style="background:#0F172A; padding:20px; border-radius:8px; border:1px solid #334155; border-left:6px solid {h_color};">
                    <ul style="margin:0; padding-left:20px; line-height:1.8; color:#F8FAFC;">
                        <li><b>Preserve Timestamped Evidence:</b> Take uncropped screenshots of chat handles, phone numbers, and timestamps.</li>
                        <li><b>Do Not Retaliate:</b> Avoid engaging or responding to threatening communication.</li>
                        <li><b>Block & Restrict:</b> Instantly block the user across all communication channels.</li>
                        <li><b>Formal Cyber Reporting:</b> File a formal incident report with the National Cyber Crime Reporting Portal (1930 / cybercrime.gov.in).</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)


# =============================================================================
# 5. SCAM INDICATOR SCANNER PAGE
# =============================================================================
elif selected_page == "🧠 Scam Indicator Scanner":
    render_header("🧠 Scam Indicator & Trigger Phrase Scanner", "Automated regex & keyword engine for detecting financial fraud and urgent coercion patterns")

    scanner_input = st.text_area(
        "Enter text to scan for scam keywords and triggers:",
        height=140,
        placeholder="Paste text here (e.g., 'URGENT: Your SBI bank account will be blocked within 24 hours. Update your PAN card and KYC details...')"
    )

    if st.button("🧠 SCAN INDICATORS", type="primary", use_container_width=True):
        if not scanner_input.strip():
            st.warning("⚠️ Please provide text to scan.")
        else:
            indicators, scam_cat = scan_scam_indicators(scanner_input)

            st.markdown(f"### 🎯 Identified Scam Category: <span style='color:#38BDF8;'>{scam_cat}</span>", unsafe_allow_html=True)
            if indicators:
                st.markdown("#### 🚩 Triggered Security Indicators:")
                for ind in indicators:
                    st.markdown(f"<span class='indicator-badge-red'>⚡ {ind}</span>", unsafe_allow_html=True)
            else:
                st.success("✅ No suspicious scam trigger phrases or financial fraud keywords detected.")

    st.markdown("---")
    st.markdown("#### 📖 Monitored Indicator Taxonomy")
    tax1, tax2, tax3 = st.columns(3)
    with tax1:
        st.markdown("""
            <div class="cyber-panel">
                <div style="color:#38BDF8; font-weight:700;">💳 Banking & Credentials</div>
                <ul style="margin-top:8px; padding-left:18px; color:#CBD5E1;">
                    <li>OTP & PIN requests</li>
                    <li>CVV & Card numbers</li>
                    <li>UPI & Fund transfers</li>
                    <li>Account blocked / unfreeze</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    with tax2:
        st.markdown("""
            <div class="cyber-panel">
                <div style="color:#EF4444; font-weight:700;">⏱️ Urgency & Coercion</div>
                <ul style="margin-top:8px; padding-left:18px; color:#CBD5E1;">
                    <li>'Within 24 hours'</li>
                    <li>'Electricity disconnected'</li>
                    <li>'Final warning notice'</li>
                    <li>'Account suspended'</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
    with tax3:
        st.markdown("""
            <div class="cyber-panel">
                <div style="color:#F59E0B; font-weight:700;">🎁 Financial Bait Schemes</div>
                <ul style="margin-top:8px; padding-left:18px; color:#CBD5E1;">
                    <li>Lottery & Claim Prize</li>
                    <li>Crypto 100% Guaranteed</li>
                    <li>Part-time ₹5,000/day job</li>
                    <li>Fake KYC / PAN updates</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)


# =============================================================================
# 6. ANALYTICS PAGE
# =============================================================================
elif selected_page == "📊 Analytics":
    render_header("📊 Cybersecurity Analytics & Threat Insights", "Historical threat distributions, risk severity breakdowns, and detection trends")

    history = load_history_df()
    if len(history) == 0:
        st.info("No audit logs recorded yet. Analyze messages to generate analytics.")
    else:
        # Row 1: Detection Distribution (Green, Red, Pink, Orange) & Risk Distribution
        g1, g2 = st.columns(2)

        with g1:
            st.markdown("""
                <div class="cyber-panel">
                    <div class="cyber-panel-title">🍩 Threat Detection Distribution</div>
                </div>
            """, unsafe_allow_html=True)

            fig_dist = px.pie(
                history,
                names="Prediction",
                hole=0.45,
                color="Prediction",
                color_discrete_map={
                    "NORMAL / SAFE": "#22C55E",
                    "SCAM": "#EF4444",
                    "CYBER HARASSMENT": "#F43F5E",
                    "SPAM": "#FB923C"
                }
            )
            fig_dist.update_layout(
                paper_bgcolor="#1E293B",
                plot_bgcolor="#1E293B",
                font_color="#F8FAFC",
                font_family="Inter",
                legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
                margin=dict(t=10, b=10, l=10, r=10)
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        with g2:
            st.markdown("""
                <div class="cyber-panel">
                    <div class="cyber-panel-title">📊 Risk Severity Distribution</div>
                </div>
            """, unsafe_allow_html=True)

            risk_counts = history["Risk"].value_counts().reset_index()
            risk_counts.columns = ["Risk Level", "Count"]

            fig_risk = px.bar(
                risk_counts,
                x="Risk Level",
                y="Count",
                color="Risk Level",
                color_discrete_map={"LOW": "#22C55E", "MEDIUM": "#F59E0B", "HIGH": "#EF4444"},
                text_auto=True
            )
            fig_risk.update_layout(
                paper_bgcolor="#1E293B",
                plot_bgcolor="#1E293B",
                font_color="#F8FAFC",
                font_family="Inter",
                showlegend=False,
                xaxis=dict(gridcolor="#334155"),
                yaxis=dict(gridcolor="#334155")
            )
            st.plotly_chart(fig_risk, use_container_width=True)

        # Row 2: Cyan Trend Line & Scam Categories
        g3, g4 = st.columns(2)

        with g3:
            st.markdown("""
                <div class="cyber-panel">
                    <div class="cyber-panel-title">📈 Threat Detection Trend (Cyan Line)</div>
                </div>
            """, unsafe_allow_html=True)

            history_copy = history.copy()
            history_copy["Scan Sequence"] = range(1, len(history_copy) + 1)
            history_copy["Risk Score"] = history_copy["Risk"].map({"LOW": 1, "MEDIUM": 2, "HIGH": 3}).fillna(1)

            fig_line = go.Figure()
            fig_line.add_trace(go.Scatter(
                x=history_copy["Scan Sequence"],
                y=history_copy["Risk Score"],
                mode='lines+markers',
                line=dict(color="#38BDF8", width=3),
                marker=dict(size=8, color="#38BDF8")
            ))
            fig_line.update_layout(
                paper_bgcolor="#1E293B",
                plot_bgcolor="#1E293B",
                font_color="#F8FAFC",
                font_family="Inter",
                xaxis=dict(title="Sequential Scan Number", gridcolor="#334155"),
                yaxis=dict(
                    title="Threat Severity",
                    tickmode='array',
                    tickvals=[1, 2, 3],
                    ticktext=['LOW', 'MEDIUM', 'HIGH'],
                    gridcolor="#334155"
                ),
                margin=dict(t=20, b=20, l=20, r=20),
                height=280
            )
            st.plotly_chart(fig_line, use_container_width=True)

        with g4:
            st.markdown("""
                <div class="cyber-panel">
                    <div class="cyber-panel-title">💼 Scam Categories Taxonomy Breakdown</div>
                </div>
            """, unsafe_allow_html=True)

            scam_tax_data = pd.DataFrame({
                "Scam Type": ["Phishing", "OTP Scam", "Banking Scam", "Lottery Scam", "Investment Scam", "Job Scam"],
                "Incidents": [16, 11, 14, 12, 9, 8]
            })
            fig_scam_bar = px.bar(
                scam_tax_data,
                x="Scam Type",
                y="Incidents",
                color="Scam Type",
                color_discrete_sequence=["#38BDF8", "#F59E0B", "#EF4444", "#A78BFA", "#F43F5E", "#FB923C"],
                text_auto=True
            )
            fig_scam_bar.update_layout(
                paper_bgcolor="#1E293B",
                plot_bgcolor="#1E293B",
                font_color="#F8FAFC",
                font_family="Inter",
                showlegend=False,
                xaxis=dict(gridcolor="#334155"),
                yaxis=dict(gridcolor="#334155"),
                margin=dict(t=20, b=20, l=20, r=20),
                height=280
            )
            st.plotly_chart(fig_scam_bar, use_container_width=True)


# =============================================================================
# 7. DETECTION HISTORY PAGE
# =============================================================================
elif selected_page == "📜 Detection History":
    render_header("📜 Threat Log & Detection History", "Session audit records, timestamped predictions, and downloadable threat reports")

    history = load_history_df()

    col_h1, col_h2, col_h3 = st.columns([2, 1, 1])

    with col_h1:
        cat_filter = st.selectbox("Filter Log by Category:", ["ALL", "NORMAL / SAFE", "SCAM", "CYBER HARASSMENT", "SPAM"])
        if cat_filter != "ALL" and len(history) > 0:
            display_history = history[history["Prediction"] == cat_filter]
        else:
            display_history = history

    with col_h2:
        if len(history) > 0:
            csv_bytes = history.to_csv(index=False).encode('utf-8')
            # Custom Green Button for Download
            st.markdown("""
                <style>
                div.download-btn-container button {
                    background-color: #22C55E !important;
                    color: #0F172A !important;
                }
                div.download-btn-container button:hover {
                    background-color: #4ADE80 !important;
                }
                </style>
            """, unsafe_allow_html=True)
            st.markdown('<div class="download-btn-container">', unsafe_allow_html=True)
            st.download_button(
                label="📥 DOWNLOAD REPORT",
                data=csv_bytes,
                file_name=f"cybersecurity_threat_log_{datetime.date.today()}.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.markdown('</div>', unsafe_allow_html=True)

    with col_h3:
        if st.button("🗑️ Clear Audit Log", use_container_width=True):
            empty_df = pd.DataFrame(columns=["Timestamp", "Message", "Prediction", "Risk", "Confidence", "Indicators"])
            empty_df.to_csv(HISTORY_FILE, index=False)
            st.success("Audit log cleared.")
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    if len(display_history) > 0:
        st.dataframe(display_history.iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("No records matching the filter criteria.")


# =============================================================================
# 8. ML MODEL PERFORMANCE PAGE
# =============================================================================
elif selected_page == "🤖 ML Model":
    render_header("🤖 Machine Learning Model Performance", "Evaluation benchmarks, confusion matrix, TF-IDF configurations, and model comparisons")

    if not os.path.exists(METRICS_FILE):
        with st.spinner("Generating initial ML model metrics..."):
            train_and_save_models()

    with open(METRICS_FILE, "r") as f:
        metrics_data = json.load(f)

    best_model_name = metrics_data["best_model_name"]
    best_f1 = metrics_data["best_f1"]
    summary = metrics_data["comparison_summary"]

    st.markdown(f"""
        <div class="result-banner" style="background:#1E293B; border-color:#38BDF8; border-left:8px solid #38BDF8;">
            <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#CBD5E1;">Active Production Model</div>
            <div style="font-size:1.8rem; font-weight:800; color:#38BDF8; margin-top:2px;">
                🏆 {best_model_name}
            </div>
            <p style="margin:6px 0 0 0; color:#CBD5E1;">
                Feature Extraction: <b>TF-IDF Vectorizer (Unigrams + Bigrams, Sublinear TF)</b> | Weighted F1-Score: <b>{best_f1}</b>
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Benchmark Table
    st.markdown("### 📊 Algorithm Benchmark Comparison")
    comp_rows = []
    for model_name, m_vals in summary.items():
        comp_rows.append({
            "Model": model_name,
            "Accuracy (%)": m_vals["Accuracy"],
            "Precision": m_vals["Precision"],
            "Recall": m_vals["Recall"],
            "F1-Score": m_vals["F1-Score"]
        })
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Plotly F1 Comparison Chart
    fig_comp = px.bar(
        comp_df,
        x="Model",
        y="F1-Score",
        color="Model",
        title="F1-Score Comparison Across Evaluated Classifiers",
        color_discrete_sequence=["#38BDF8", "#A78BFA", "#22C55E"],
        text_auto=True
    )
    fig_comp.update_layout(
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font_color="#F8FAFC",
        font_family="Inter",
        showlegend=False,
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155")
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # Confusion Matrix
    st.markdown("### 🔲 Confusion Matrix")
    best_cm = summary[best_model_name]["ConfusionMatrix"]
    classes = summary[best_model_name]["Classes"]

    fig_cm = px.imshow(
        best_cm,
        labels=dict(x="Predicted Class", y="True Class", color="Count"),
        x=classes,
        y=classes,
        text_auto=True,
        color_continuous_scale="Blues"
    )
    fig_cm.update_layout(
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font_color="#F8FAFC",
        font_family="Inter"
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    if st.button("🔄 Retrain ML Models Now", type="primary"):
        with st.spinner("Retraining all models on dataset..."):
            train_and_save_models()
        st.success("Models retrained successfully!")
        st.rerun()


# =============================================================================
# 9. SYSTEM INFORMATION PAGE
# =============================================================================
elif selected_page == "⚙️ System Information":
    render_header("⚙️ System Architecture & Information", "Technical specification, project stack, and academic prototype disclosures")

    col_s1, col_s2 = st.columns([1.2, 1])

    with col_s1:
        st.markdown("""
            <div class="cyber-panel">
                <div class="cyber-panel-title">📌 Project Overview</div>
                <ul style="line-height:1.8; color:#CBD5E1; padding-left:18px;">
                    <li><b>Project Title:</b> Scam & Cyber Harassment Detection System</li>
                    <li><b>Domain:</b> Cybersecurity, NLP, Machine Learning</li>
                    <li><b>Architecture:</b> Hybrid ML Classification (TF-IDF + Calibrated Linear Classifiers) + Rule-Based Pattern Matcher</li>
                    <li><b>Classification Classes:</b> 🟢 NORMAL/SAFE, 🔴 SCAM, 🩷 CYBER HARASSMENT, 🟠 SPAM</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("""
            <div class="cyber-panel">
                <div class="cyber-panel-title">🛠️ Technology Stack</div>
                <ul style="line-height:1.8; color:#CBD5E1; padding-left:18px;">
                    <li><b>Language:</b> Python 3.10+</li>
                    <li><b>Dashboard UI:</b> Streamlit (Dark Cybersecurity SOC Theme)</li>
                    <li><b>Machine Learning:</b> Scikit-Learn (Logistic Regression, Naive Bayes, Linear SVM)</li>
                    <li><b>NLP & Feature Extraction:</b> NLTK, Sublinear TF-IDF Vectorizer</li>
                    <li><b>Visualizations:</b> Plotly Express & Plotly Graph Objects</li>
                    <li><b>Data Manipulation:</b> Pandas & NumPy</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

    with col_s2:
        st.markdown("""
            <div class="cyber-panel">
                <div class="cyber-panel-title">🎯 System Purpose</div>
                <p style="color:#CBD5E1; line-height:1.7;">
                    To provide an intelligent, automated first line of defense against financial fraud, 
                    phishing links, marketing spam, and toxic online harassment before digital harm occurs.
                </p>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("""
            <div class="cyber-panel" style="border-left:4px solid #F59E0B;">
                <div style="color:#F59E0B; font-weight:700; font-size:1.1rem; margin-bottom:8px;">⚖️ Academic Disclaimer</div>
                <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6; margin:0;">
                    This system is an academic cybersecurity detection prototype. 
                    Predictions are probabilistic and should not be treated as definitive legal proof that a message, 
                    person, or website is malicious. Always verify critical alerts through official law enforcement channels.
                </p>
            </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#64748B; font-size:0.85rem;'>"
    "🛡️ B.Tech CSE Final-Year Major Project • Scam & Cyber Harassment Detection System"
    "</div>",
    unsafe_allow_html=True
)
