import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import joblib
import os
import io
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from transformers import pipeline
from dotenv import load_dotenv
from firebase_auth import sign_in, sign_up, send_password_reset

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY = True
except ImportError:
    PLOTLY = False

from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# ─────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    layout="wide",
    page_title="NexaHR | Workforce Intelligence",
    page_icon=":material/corporate_fare:",
    initial_sidebar_state="expanded"
)
load_dotenv()

# ─────────────────────────────────────────────────────────────
# DESIGN SYSTEM — CSS
# ─────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* ── RESET & BASE ── */
*, *::before, *::after { box-sizing: border-box; }
:root {
    --nx-ease: cubic-bezier(.22,.61,.36,1);
    --nx-shadow: 0 1px 2px rgba(0,0,0,.04), 0 8px 30px rgba(0,0,0,.06);
    --nx-shadow-lift: 0 2px 6px rgba(0,0,0,.06), 0 18px 50px rgba(0,0,0,.10);
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    font-family: -apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important;
    background: #f5f5f7 !important;
    color: #424245;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}
#MainMenu, footer { visibility: hidden; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }

/* Hide native sidebar — replaced by a light top header bar */
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }

/* ── MAIN CONTENT ── */
.main .block-container, .stMainBlockContainer, .block-container {
    max-width: 1320px !important;
    padding: 1.1rem 2.5rem 3rem !important;
}

/* ── TYPOGRAPHY ── */
h1 { font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; font-weight:600 !important; color:#1d1d1f !important; letter-spacing:-0.035em !important; font-size:1.7rem !important; line-height:1.1 !important; margin-bottom:0 !important; }
h2 { font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; font-weight:600 !important; color:#1d1d1f !important; font-size:1.15rem !important; letter-spacing:-0.3px !important; }
h3 { font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; font-weight:600 !important; color:#1d1d1f !important; font-size:1rem !important; letter-spacing:-0.2px !important; }
h4 { font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; font-weight:600 !important; color:#1d1d1f !important; font-size:0.9rem !important; }
p, li { color:#6e6e73 !important; }
/* accent-blue exception: the global p rule above would flatten inline accents.
   Streamlit re-serialises style attrs to rgb() form, so match both spellings. */
p[style*="#0071e3"], span[style*="#0071e3"],
p[style*="rgb(0, 113, 227)"], span[style*="rgb(0, 113, 227)"] { color:#0071e3 !important; }
strong { color:#1d1d1f !important; }
code { font-family:'JetBrains Mono',monospace !important; background:#ececf0 !important; padding:1px 5px !important; border-radius:5px !important; font-size:0.85em !important; color:#424245 !important; }

/* ── BUTTONS ── */
[data-testid="stButton"] button { visibility:visible !important; opacity:1 !important; min-height:42px !important; font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; transition:all .25s var(--nx-ease) !important; letter-spacing:-0.01em !important; }
[data-testid="stButton"] button:active { transform:scale(.97) !important; }
button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background:#1d1d1f !important; color:#fff !important; border:1px solid #1d1d1f !important; border-radius:12px !important;
    font-weight:500 !important; font-size:0.85rem !important; box-shadow:0 1px 2px rgba(0,0,0,0.08) !important;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { background:#3a3a3c !important; border-color:#3a3a3c !important; box-shadow:var(--nx-shadow-lift) !important; transform:translateY(-1px) !important; }
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
    background:#fff !important; border:1px solid rgba(0,0,0,.09) !important; color:#1d1d1f !important; border-radius:12px !important;
    font-weight:400 !important; font-size:0.85rem !important;
}
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover { border-color:rgba(0,0,0,.09) !important; color:#1d1d1f !important; background:#fff !important; box-shadow:var(--nx-shadow) !important; transform:translateY(-1px) !important; }
button[kind="tertiary"] { background:transparent !important; border:1px solid rgba(0,0,0,.09) !important; color:#6e6e73 !important; border-radius:11px !important; font-size:0.82rem !important; }
button[kind="tertiary"]:hover { background:#fff !important; color:#1d1d1f !important; box-shadow:var(--nx-shadow) !important; }
/* Popover, download & file-uploader buttons render under different test-ids and were missing the
   smooth hover animation the other buttons have — give them the same transition. */
[data-testid="stPopoverButton"], [data-testid="stDownloadButton"] button, [data-testid="stFileUploaderDropzone"] button { transition:all .25s var(--nx-ease) !important; }
[data-testid="stDownloadButton"] button:hover { border-color:rgba(0,0,0,.09) !important; color:#1d1d1f !important; background:#fff !important; box-shadow:var(--nx-shadow) !important; transform:translateY(-1px) !important; }
/* Button labels render as <p>, which the global "p,li { color }" rule pins gray and stops the
   font from ever changing colour. Re-assert label colour per state so the text responds:
   white on dark buttons, and a clear darken on hover. */
button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { color:#fff !important; }
button[kind="secondary"] p, [data-testid="stBaseButton-secondary"] p, [data-testid="stPopoverButton"] p { color:#424245 !important; }
button[kind="primary"]:hover p, [data-testid="stBaseButton-primary"]:hover p { color:#fff !important; }
button[kind="secondary"]:hover p, [data-testid="stBaseButton-secondary"]:hover p, [data-testid="stPopoverButton"]:hover p, [data-testid="stDownloadButton"] button:hover p { color:#1d1d1f !important; }

/* ── INPUTS ── */
input, textarea, select { border-radius:11px !important; border:1px solid rgba(0,0,0,.09) !important; font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; font-size:0.9rem !important; color:#1d1d1f !important; background:#fff !important; transition:border-color .25s var(--nx-ease), box-shadow .25s var(--nx-ease) !important; }
input:focus, textarea:focus { border-color:rgba(0,113,227,.4) !important; box-shadow:0 0 0 3px rgba(0,113,227,.10) !important; outline:none !important; background:#fff !important; }
[data-baseweb="base-input"]:focus-within { border-color:rgba(0,113,227,.4) !important; box-shadow:0 0 0 3px rgba(0,113,227,.10) !important; }
[data-testid="stNumberInput"] input { border-radius:11px !important; }
[data-testid="stSelectbox"] > div > div, [data-testid="stMultiSelect"] > div > div { border-radius:11px !important; border:1px solid rgba(0,0,0,.09) !important; background:#fff !important; }
/* select-only dropdowns: no visible caret, pointer cursor (typing blocked in JS) */
[data-baseweb="select"] input { caret-color:transparent !important; cursor:pointer !important; }
label, [data-testid="stWidgetLabel"] p { font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; color:#6e6e73 !important; }

/* ── FILE UPLOADER ── */
[data-testid="stFileUploaderDropzone"] { background:rgba(0,0,0,.015) !important; border:1.5px dashed rgba(0,0,0,.16) !important; border-radius:18px !important; padding:2rem !important; transition:all .25s var(--nx-ease) !important; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:rgba(0,113,227,.45) !important; background:rgba(0,113,227,.03) !important; }

/* ── DATA TABLE ── */
[data-testid="stDataFrame"] { border-radius:16px !important; border:1px solid rgba(0,0,0,.05) !important; overflow:hidden !important; box-shadow:var(--nx-shadow) !important; }

/* ── ALERTS ── */
[data-testid="stAlert"] { border-radius:14px !important; border:1px solid rgba(0,0,0,.05) !important; font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; }

/* ── CHAT ── */
[data-testid="stChatMessage"] { border:1px solid rgba(0,0,0,.05) !important; border-radius:18px !important; margin-bottom:0.75rem !important; background:#fff !important; box-shadow:var(--nx-shadow) !important; }
[data-testid="stChatInput"] > div { border-radius:14px !important; border:1px solid rgba(0,0,0,.09) !important; background:#fff !important; box-shadow:var(--nx-shadow) !important; }
[data-testid="stChatInput"] > div:focus-within { border-color:rgba(0,113,227,.4) !important; box-shadow:0 0 0 3px rgba(0,113,227,.10) !important; }
/* The global input/textarea rule above also styles the textarea INSIDE the chat
   input, drawing a second border+background inside the wrapper's — kill the inner
   one so the composer reads as a single box. */
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] { border:none !important; background:transparent !important; box-shadow:none !important; }
/* Pinned bottom bar: blend with the page and align to the content column width */
[data-testid="stBottom"] { background:transparent !important; }
[data-testid="stBottom"] > div { background:transparent !important; }
[data-testid="stBottomBlockContainer"] { max-width:1320px !important; padding:0.6rem 2.5rem 1.1rem !important; background:transparent !important; }

/* ── TABS ── */
button[data-baseweb="tab"] { font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; font-weight:500 !important; font-size:0.88rem !important; }
button[data-baseweb="tab"][aria-selected="true"] { color:#1d1d1f !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { background-color:#1d1d1f !important; }

/* ── EXPANDER ── */
details { border:1px solid rgba(0,0,0,.05) !important; border-radius:16px !important; overflow:hidden !important; margin-bottom:0.75rem !important; background:#fff !important; box-shadow:var(--nx-shadow) !important; }
summary { background:#fff !important; padding:0.8rem 1.2rem !important; font-weight:500 !important; font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; color:#424245 !important; cursor:pointer !important; font-size:0.88rem !important; }

/* ── PROGRESS ── */
[data-testid="stProgressBar"] > div > div { background:#1d1d1f !important; border-radius:99px !important; }

/* ── METRIC (fallback) ── */
[data-testid="stMetric"], [data-testid="metric-container"] { background:#fff !important; border-radius:16px !important; padding:1.1rem 1.3rem !important; border:1px solid #e3e3e8 !important; box-shadow:0 1px 3px rgba(0,0,0,0.04) !important; }
[data-testid="stMetricLabel"] { font-family:'JetBrains Mono',monospace !important; font-size:0.66rem !important; font-weight:700 !important; text-transform:uppercase !important; letter-spacing:0.08em !important; color:#a1a1a6 !important; }
[data-testid="stMetricValue"] { font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; font-size:2rem !important; font-weight:300 !important; color:#1d1d1f !important; }
[data-testid="stMetricDelta"] { font-size:0.76rem !important; font-weight:500 !important; }

/* ── SPINNER ── */
.stSpinner > div { border-top-color:#1d1d1f !important; }

/* ── DIVIDER ── */
hr { border:none !important; border-top:1px solid #e3e3e8 !important; margin:1.25rem 0 !important; }

/* ── SCROLL ── */
[data-testid="stMain"] { overflow-y:visible !important; overflow-x:hidden !important; height:auto !important; min-height:100vh !important; }
[data-testid="stAppViewContainer"] { overflow-y:auto !important; overflow-x:hidden !important; height:100vh !important; }
::-webkit-scrollbar { width:6px; height:6px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:#d9d9de; border-radius:99px; }
::-webkit-scrollbar-thumb:hover { background:#c7c7cc; }

/* ── NEXAHR UTILITY CLASSES ── */
.nx-mono { font-family:'JetBrains Mono',monospace; text-transform:uppercase; letter-spacing:0.08em; }
.nx-card { background:#fff; border:1px solid rgba(0,0,0,.05); border-radius:22px; box-shadow:var(--nx-shadow); transition:transform .4s var(--nx-ease), box-shadow .4s var(--nx-ease); }
.nx-card:hover { transform:translateY(-2px); box-shadow:var(--nx-shadow-lift); }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────
_DEFAULTS = {
    "logged_in": False,
    "username": "",
    "user_uid": "",
    "id_token": "",
    "results_df": None,
    "messages": [],
    "last_file_name": None,
    "critical_threshold": 60,
    "warning_threshold": 40,
    "current_nav": "Dashboard",
    "menu_open": False,
    # Individual Analysis widget state (pre-seeded so the widgets are driven purely
    # by session_state — avoids Streamlit's "default value + session_state" warning
    # when we prefill them from a selected employee).
    "ia_age": 32, "ia_years": 3, "ia_hours": 45,
    "ia_gender": "Male", "ia_dept": "Engineering", "ia_remote": "Hybrid",
    "ia_stress": 3, "ia_sleep": 3, "ia_wlb": 3, "ia_anxiety": 3, "ia_overwhelmed": 3,
    "ia_feedback": "",
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# Dev-only bypass for local UI work: NEXAHR_DEV_AUTOLOGIN=1 skips the Firebase
# sign-in so the console can be inspected without credentials. Never set in prod.
if os.getenv("NEXAHR_DEV_AUTOLOGIN") == "1" and not st.session_state.logged_in:
    st.session_state.logged_in = True
    st.session_state.username = "dev@nexahr.local"

# ─────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_all_models():
    tabular_model = joblib.load("models/mental_health_model.pkl")
    model_cols    = joblib.load("models/model_columns.pkl")
    # Prefer the locally fine-tuned, domain-adapted sentiment model if present
    # (produced by scripts/finetune_sentiment.py); otherwise fall back to the
    # generic off-the-shelf SST-2 model so the app still runs out of the box.
    _ft_dir = "models/nexahr_sentiment_model"
    sentiment_ckpt = _ft_dir if os.path.isdir(_ft_dir) else \
        "distilbert-base-uncased-finetuned-sst-2-english"
    # Pin to CPU (device=-1): for these short survey texts it is fast, and —
    # unlike the MPS/GPU backend — batched inference is bit-identical to
    # single-text calls, so the dashboard, Individual Analysis, and the AI
    # tool all return consistent, reproducible sentiment scores.
    nlp_model     = pipeline("sentiment-analysis", model=sentiment_ckpt, device=-1)
    return tabular_model, model_cols, nlp_model

try:
    tabular_model, model_cols, nlp_model = load_all_models()
except FileNotFoundError:
    st.error("Critical model files (.pkl) are missing. Run `trainingDemo.py` first to generate them.",
             icon=":material/error:")
    st.stop()

# ─────────────────────────────────────────────────────────────
# CORE RISK ENGINE
# ─────────────────────────────────────────────────────────────
def calculate_risk(
    age: int,
    hours_worked: int,
    feedback_text: str,
    years_at_company: int = 3,
    stress_level: int = 3,
    sleep_quality: int = 3,
    wlb: int = 3,
    anxiety: int = 3,
    overwhelmed: int = 3,
    gender: str = "Male",
    department: str = "Engineering",
    remote_status: str = "Hybrid",
) -> dict:
    user_input = {
        "Age": age,
        "Work_Hours_Per_Week": hours_worked,
        "Years_at_Company": years_at_company,
        "Screening_Stress_Level": stress_level,
        "Screening_Sleep_Quality": sleep_quality,
        "Screening_Work_Life_Balance": wlb,
        "Screening_Anxiety_Frequency": anxiety,
        "Screening_Overwhelmed_Frequency": overwhelmed,
        "Gender": gender,
        "Department": department,
        "Remote_Status": remote_status,
    }
    input_df = pd.DataFrame([user_input])
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=model_cols, fill_value=0)
    tabular_prob = tabular_model.predict_proba(input_df)[0][1]

    text = str(feedback_text).strip()
    if not text or text.lower() in ("nan", "none", ""):
        nlp_result = {"label": "POSITIVE", "score": 0.5}
    else:
        nlp_result = nlp_model(text[:512])[0]

    if nlp_result["label"] == "NEGATIVE":
        unified = (tabular_prob * 0.4) + (nlp_result["score"] * 0.6)
    else:
        unified = (tabular_prob * 0.5) + ((1 - nlp_result["score"]) * 0.5)

    score = round(unified * 100, 1)
    crit  = st.session_state.critical_threshold
    warn  = st.session_state.warning_threshold

    if score >= crit:
        status = "Critical"
    elif score >= warn:
        status = "Warning"
    else:
        status = "Stable"

    return {
        "Risk_Score":       score,
        "Tabular_Prob":     round(tabular_prob * 100, 1),
        "Sentiment":        nlp_result["label"],
        "Sentiment_Score":  round(nlp_result["score"] * 100, 1),
        "Status":           status,
    }


def _safe_int(val, default):
    """Coerce a CSV cell to int, falling back to a default for blanks/NaN/bad values."""
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def calculate_risk_batch(df: pd.DataFrame, progress_cb=None) -> list:
    """Vectorised version of calculate_risk for a whole CSV.

    Produces results identical to calling calculate_risk() row-by-row, but runs
    the tabular model on the full frame at once and the DistilBERT pipeline in
    batches instead of one inference per employee — dramatically faster on large
    uploads. progress_cb(done, total) is called as NLP batches complete.
    """
    n = len(df)

    # ── 1. Tabular model — one vectorised pass over every row ──────────────
    tab_input = pd.DataFrame({
        "Age":                            [_safe_int(v, 30) for v in df.get("Age", [None] * n)],
        "Work_Hours_Per_Week":            [_safe_int(v, 40) for v in df.get("Work_Hours_Per_Week", [None] * n)],
        "Years_at_Company":               [_safe_int(v, 3)  for v in df.get("Years_at_Company", [None] * n)],
        "Screening_Stress_Level":         [_safe_int(v, 3)  for v in df.get("Screening_Stress_Level", [None] * n)],
        "Screening_Sleep_Quality":        [_safe_int(v, 3)  for v in df.get("Screening_Sleep_Quality", [None] * n)],
        "Screening_Work_Life_Balance":    [_safe_int(v, 3)  for v in df.get("Screening_Work_Life_Balance", [None] * n)],
        "Screening_Anxiety_Frequency":    [_safe_int(v, 3)  for v in df.get("Screening_Anxiety_Frequency", [None] * n)],
        "Screening_Overwhelmed_Frequency":[_safe_int(v, 3)  for v in df.get("Screening_Overwhelmed_Frequency", [None] * n)],
        "Gender":        [str(v) if pd.notna(v) else "Male"        for v in df.get("Gender", [None] * n)],
        "Department":    [str(v) if pd.notna(v) else "Engineering" for v in df.get("Department", [None] * n)],
        "Remote_Status": [str(v) if pd.notna(v) else "Hybrid"      for v in df.get("Remote_Status", [None] * n)],
    })
    tab_input = pd.get_dummies(tab_input).reindex(columns=model_cols, fill_value=0)
    tabular_probs = tabular_model.predict_proba(tab_input)[:, 1]

    # ── 2. NLP sentiment — batched inference ──────────────────────────────
    feedback_col = df.get("Feedback_Text", df.get("Feedback", pd.Series([""] * n)))
    texts = [str(t).strip() for t in feedback_col]

    nlp_results = [None] * n
    valid_idx, valid_texts = [], []
    for i, t in enumerate(texts):
        if not t or t.lower() in ("nan", "none"):
            nlp_results[i] = {"label": "POSITIVE", "score": 0.5}
        else:
            valid_idx.append(i)
            valid_texts.append(t[:512])

    CHUNK = 64
    done = 0
    for start in range(0, len(valid_texts), CHUNK):
        chunk = valid_texts[start:start + CHUNK]
        outs  = nlp_model(chunk, batch_size=min(CHUNK, len(chunk)))
        for j, out in enumerate(outs):
            nlp_results[valid_idx[start + j]] = out
        done += len(chunk)
        if progress_cb:
            progress_cb(done, max(len(valid_texts), 1))
    if progress_cb:
        progress_cb(len(valid_texts), max(len(valid_texts), 1))

    # ── 3. Fuse scores (same logic as calculate_risk) ─────────────────────
    crit = st.session_state.critical_threshold
    warn = st.session_state.warning_threshold
    out_rows = []
    for i in range(n):
        tabular_prob = tabular_probs[i]
        nlp = nlp_results[i]
        if nlp["label"] == "NEGATIVE":
            unified = (tabular_prob * 0.4) + (nlp["score"] * 0.6)
        else:
            unified = (tabular_prob * 0.5) + ((1 - nlp["score"]) * 0.5)
        score = round(unified * 100, 1)
        status = "Critical" if score >= crit else "Warning" if score >= warn else "Stable"
        out_rows.append({
            "Risk_Score":      score,
            "Tabular_Prob":    round(tabular_prob * 100, 1),
            "Sentiment":       nlp["label"],
            "Sentiment_Score": round(nlp["score"] * 100, 1),
            "Status":          status,
        })
    return out_rows


# ─────────────────────────────────────────────────────────────
# CSV SCHEMA VALIDATION
# ─────────────────────────────────────────────────────────────
# Columns the scoring engine reads, with the silent fallback each one would use
# if it is absent. Surfacing these to the user prevents a "confident but wrong"
# dashboard built on default values for missing/misnamed columns.
_NUMERIC_COLS = {
    "Age": 30, "Work_Hours_Per_Week": 40, "Years_at_Company": 3,
    "Screening_Stress_Level": 3, "Screening_Sleep_Quality": 3,
    "Screening_Work_Life_Balance": 3, "Screening_Anxiety_Frequency": 3,
    "Screening_Overwhelmed_Frequency": 3,
}
_CATEGORICAL_COLS = {"Gender": "Male", "Department": "Engineering", "Remote_Status": "Hybrid"}


def _norm_col(s: str) -> str:
    """Normalise a column name for case-/spacing-insensitive matching."""
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def validate_survey_columns(df: pd.DataFrame) -> dict:
    """Check an uploaded survey CSV against the columns the model expects.

    Returns present/missing lists (each missing field with its silent default and
    a case-insensitive 'did you mean' hint) plus feedback-column status, so the
    UI can warn the user instead of quietly scoring on defaults.
    """
    norm_map = {_norm_col(c): c for c in df.columns}
    expected = {**_NUMERIC_COLS, **_CATEGORICAL_COLS}

    present, missing = [], []
    for col, default in expected.items():
        if col in df.columns:
            present.append(col)
        else:
            missing.append({"col": col, "default": default,
                            "hint": norm_map.get(_norm_col(col))})

    has_feedback = ("Feedback_Text" in df.columns) or ("Feedback" in df.columns)
    feedback_hint = None
    if not has_feedback:
        for cand in ("Feedback_Text", "Feedback", "Comments", "Notes", "Remarks"):
            if norm_map.get(_norm_col(cand)):
                feedback_hint = norm_map[_norm_col(cand)]
                break

    return {
        "present": present,
        "missing": missing,
        "has_feedback": has_feedback,
        "feedback_hint": feedback_hint,
        "total_expected": len(expected),
    }


# ─────────────────────────────────────────────────────────────
# LANGCHAIN AGENT
# ─────────────────────────────────────────────────────────────
@tool
def calculate_burnout_risk_tool(age: int, hours_worked: int, feedback_text: str) -> str:
    """Calculates employee burnout risk given age, weekly hours worked, and free-text feedback."""
    r = calculate_risk(age, hours_worked, feedback_text)
    lines = [
        f"Risk Score: {r['Risk_Score']:.1f}% | Status: {r['Status']}",
        f"Tabular Model: {r['Tabular_Prob']:.1f}% | NLP Sentiment: {r['Sentiment']} ({r['Sentiment_Score']:.0f}% confidence)",
    ]
    if r["Status"] == "Critical":
        lines.append("Immediate HR intervention recommended.")
    elif r["Status"] == "Warning":
        lines.append("Schedule a check-in within the next two weeks.")
    return " | ".join(lines)


@tool
def workforce_data_tool(query: str = "") -> str:
    """Returns aggregate statistics about the workforce dataset the user has already
    analysed on the Dashboard (totals, risk breakdown, department averages, and the
    highest-risk employees). Use this whenever the user asks about "the data", "the
    workforce", "our employees", departments, or any company-wide / aggregate question."""
    res = st.session_state.get("results_df")
    if res is None or len(res) == 0:
        return ("No workforce data has been analysed yet. Ask the user to upload a CSV "
                "and click 'Run Workforce Analysis' on the Dashboard first.")
    total = len(res)
    crit  = int((res["Status"] == "Critical").sum())
    warn  = int((res["Status"] == "Warning").sum())
    stab  = int((res["Status"] == "Stable").sum())
    avg_r = res["Risk_Score"].mean()
    neg   = int((res["Sentiment"] == "NEGATIVE").sum()) if "Sentiment" in res.columns else 0
    out = [
        f"Workforce dataset: {total} employees analysed"
        + (f" (source file: {st.session_state.get('last_file_name')})" if st.session_state.get("last_file_name") else "") + ".",
        f"Risk breakdown — Critical: {crit} ({crit/total*100:.0f}%), Warning: {warn} ({warn/total*100:.0f}%), Stable: {stab} ({stab/total*100:.0f}%).",
        f"Average risk score: {avg_r:.0f}%. Employees with NEGATIVE feedback sentiment: {neg}.",
    ]
    if "Department" in res.columns:
        dept = res.groupby("Department")["Risk_Score"].mean().sort_values(ascending=False)
        out.append("Average risk by department (highest first): "
                   + ", ".join(f"{d} {v:.0f}%" for d, v in dept.items()) + ".")
    top = res.nlargest(min(5, total), "Risk_Score")
    top_desc = []
    for _, r in top.iterrows():
        eid = r.get("Employee_ID", "?")
        dpt = r.get("Department", "?")
        top_desc.append(f"{eid} ({dpt}, {r['Risk_Score']:.0f}%, {r.get('Sentiment','?')}, {r['Status']})")
    out.append("Highest-risk employees: " + "; ".join(top_desc) + ".")
    return "\n".join(out)


def get_agent():
    llm   = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    tools = [calculate_burnout_risk_tool, workforce_data_tool]
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are NexaHR's enterprise AI assistant specialising in workforce wellbeing. "
            "Use the calculate_burnout_risk_tool when evaluating a specific employee. "
            "Use the workforce_data_tool whenever the user asks about the uploaded dataset, "
            "the workforce as a whole, departments, or any aggregate/company-wide question "
            "(e.g. 'which department is most at risk?', 'how many are critical?'). "
            "Structure your responses with: (1) Risk Assessment headline, (2) Score breakdown, "
            "(3) Evidence-based reasoning, (4) Concrete, actionable HR recommendations. "
            "Be concise, professional, and empathetic. Use markdown for clarity."
        )),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    agent    = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

    # Modern memory: one in-memory history object lives in this session's
    # closure, so conversation state is never shared across users (replaces the
    # deprecated ConversationBufferMemory / AgentExecutor.memory pattern).
    history = InMemoryChatMessageHistory()
    return RunnableWithMessageHistory(
        executor,
        lambda session_id: history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="output",
    )

# Build one agent per user session so conversation memory is never shared
# across users (a single cached agent would leak chat history between sessions).
if "agent_executor" not in st.session_state:
    st.session_state.agent_executor = get_agent()

# RunnableWithMessageHistory requires a session id; one fixed value is fine
# because each Streamlit session already holds its own private history object.
_AGENT_CFG = {"configurable": {"session_id": "nexahr"}}

# ─────────────────────────────────────────────────────────────
# HELPER UI COMPONENTS
# ─────────────────────────────────────────────────────────────
_STATUS_STYLES = {
    "Critical": ("background:#faf0ee;color:#c0392b;border:1.5px solid #ecc7c0", "#c0392b"),
    "Warning":  ("background:#faf5e8;color:#9a6a00;border:1.5px solid #e8d5a8", "#9a6a00"),
    "Stable":   ("background:#eaf3ef;color:#1a7f5a;border:1.5px solid #bcd9cc", "#1a7f5a"),
}

def status_badge(status: str) -> str:
    style, dot = _STATUS_STYLES.get(status, ("background:#ececf0;color:#6e6e73;border:1px solid #e3e3e8", "#a1a1a6"))
    return (
        f'<span style="display:inline-flex;align-items:center;gap:6px;padding:3px 12px;border-radius:99px;'
        f'font-size:0.78rem;font-weight:700;letter-spacing:0.03em;{style}">'
        f'<span style="width:7px;height:7px;border-radius:99px;background:{dot};display:inline-block;"></span>'
        f'{status}</span>'
    )


def risk_gauge_html(score: float) -> str:
    """SVG circular gauge for the risk score."""
    crit = st.session_state.critical_threshold
    warn = st.session_state.warning_threshold
    if score >= crit:
        color, bg = "#c0392b", "#faf0ee"
        label = "CRITICAL"
    elif score >= warn:
        color, bg = "#b9820a", "#faf5e8"
        label = "WARNING"
    else:
        color, bg = "#1a7f5a", "#eaf3ef"
        label = "STABLE"

    r       = 48
    circ    = 2 * 3.14159265 * r
    pct     = min(score / 100.0, 1.0)
    dash    = circ * pct
    gap     = circ - dash

    return f"""
    <div style="text-align:center;padding:1.25rem 0 0.75rem;">
      <svg width="148" height="148" viewBox="0 0 120 120">
        <circle cx="60" cy="60" r="{r}" fill="{bg}" stroke="#ececf0" stroke-width="9"/>
        <circle cx="60" cy="60" r="{r}" fill="none" stroke="{color}" stroke-width="9"
          stroke-dasharray="{dash:.2f} {gap:.2f}" stroke-linecap="round"
          transform="rotate(-90 60 60)"/>
        <text x="60" y="55" text-anchor="middle" font-family="-apple-system,BlinkMacSystemFont,SF Pro Display,Inter,sans-serif"
          font-size="21" font-weight="400" fill="#1d1d1f">{score:.0f}%</text>
        <text x="60" y="68" text-anchor="middle" font-family="JetBrains Mono,monospace"
          font-size="7" fill="#a1a1a6" font-weight="700" letter-spacing="1.2">RISK SCORE</text>
        <text x="60" y="80" text-anchor="middle" font-family="JetBrains Mono,monospace"
          font-size="8" font-weight="700" fill="{color}" letter-spacing="0.8">{label}</text>
      </svg>
    </div>"""


def mini_bar_html(label: str, value: float, max_val: float = 100.0, color: str = "#1d1d1f") -> str:
    pct = min(value / max_val * 100, 100)
    return f"""
    <div style="margin-bottom:0.65rem;">
      <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
        <span style="font-size:0.8rem;color:#6e6e73;font-weight:500;">{label}</span>
        <span style="font-size:0.8rem;color:#1d1d1f;font-weight:700;font-family:'JetBrains Mono',monospace;">{value:.1f}%</span>
      </div>
      <div style="background:#ececf0;border-radius:99px;height:6px;">
        <div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:99px;transition:width 0.5s ease;"></div>
      </div>
    </div>"""


def kpi_card_html(label: str, value: str, icon_svg: str, accent: str = "#1d1d1f",
                  bar_pct: float = None, caption: str = "") -> str:
    """Inspiration-style metric card: mono label + line icon, large light number, thin bar."""
    bar = ""
    if bar_pct is not None:
        bar = (
            f'<div style="margin-top:0.85rem;background:#ececf0;border-radius:99px;height:3px;">'
            f'<div style="width:{min(max(bar_pct,0),100):.0f}%;height:100%;background:{accent};border-radius:99px;"></div></div>'
        )
    cap = (f'<p style="margin:0.55rem 0 0;font-size:0.68rem;color:#a1a1a6;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">{caption}</p>'
           if caption else "")
    return f"""
    <div class="nx-card" style="padding:1.15rem 1.25rem;height:100%;">
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.6rem;">
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;font-weight:700;text-transform:uppercase;letter-spacing:0.09em;color:#a1a1a6;">{label}</span>
        <span style="color:#a1a1a6;display:flex;">{icon_svg}</span>
      </div>
      <span style="font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;font-size:2.1rem;font-weight:300;letter-spacing:-1px;color:{accent};line-height:1;font-variant-numeric:tabular-nums;">{value}</span>
      {bar}{cap}
    </div>"""


def create_excel_report(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Risk Analysis")
        try:
            from openpyxl.styles import PatternFill, Font, Alignment
            ws = writer.sheets["Risk Analysis"]
            hdr_fill = PatternFill(start_color="1D1D1F", end_color="1D1D1F", fill_type="solid")
            hdr_font = Font(color="FFFFFF", bold=True, name="Calibri", size=11)
            for cell in ws[1]:
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            status_col_idx = None
            for i, col in enumerate(df.columns, 1):
                if col == "Status":
                    status_col_idx = i
            row_fills = {
                "Critical": PatternFill(start_color="FAF0EE", end_color="FAF0EE", fill_type="solid"),
                "Warning":  PatternFill(start_color="FAF5E8", end_color="FAF5E8", fill_type="solid"),
                "Stable":   PatternFill(start_color="EAF3EF", end_color="EAF3EF", fill_type="solid"),
            }
            if status_col_idx:
                for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
                    status_val = row[status_col_idx - 1].value
                    if status_val in row_fills:
                        for cell in row:
                            cell.fill = row_fills[status_val]
            for col in ws.columns:
                max_len = max((len(str(c.value or "")) for c in col), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 38)
        except Exception:
            pass
    return buf.getvalue()


def risk_drivers(hours, years, stress, sleep, wlb, anxiety, overwhelmed,
                 sentiment, sentiment_score):
    """Transparent, rule-based explanation of what pushes an employee's risk up.

    Each factor maps to the same signals the models read, so the explanation stays
    faithful to the score. Screening scales are 1-5: for stress/anxiety/overwhelmed
    higher = worse; for sleep/work-life-balance higher = better (so inverted).
    Returns factors sorted by contribution (strongest risk driver first), each with
    a 0-100 contribution used for the bar and a High/Moderate/Low severity.
    """
    factors = [
        ("Stress level",        (stress - 1) / 4 * 100,      f"Rated {stress}/5"),
        ("Anxiety frequency",   (anxiety - 1) / 4 * 100,     f"Rated {anxiety}/5"),
        ("Feeling overwhelmed", (overwhelmed - 1) / 4 * 100, f"Rated {overwhelmed}/5"),
        ("Poor sleep quality",  (5 - sleep) / 4 * 100,       f"Rated {sleep}/5 (low = poor)"),
        ("Weak work-life balance", (5 - wlb) / 4 * 100,      f"Rated {wlb}/5 (low = poor)"),
        ("Long working hours",  min(max((hours - 40) / 20, 0), 1) * 100, f"{hours} hrs/week"),
    ]
    if years < 1:
        factors.append(("Very short tenure", 45.0, f"{years} yr at company"))
    if str(sentiment).upper() == "NEGATIVE":
        factors.append(("Negative feedback tone", float(sentiment_score),
                        f"NLP confidence {sentiment_score:.0f}%"))

    drivers = []
    for label, contrib, detail in factors:
        contrib = round(max(0.0, min(contrib, 100.0)), 1)
        level = "High" if contrib >= 66 else "Moderate" if contrib >= 33 else "Low"
        drivers.append({"label": label, "contrib": contrib, "detail": detail, "level": level})
    drivers.sort(key=lambda d: d["contrib"], reverse=True)
    return drivers


def create_pdf_report(df: pd.DataFrame, file_name: str = None) -> bytes:
    """Generate a polished one-page PDF summary of an analysis run for management."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, Image)

    NAVY = colors.HexColor("#1d1d1f")
    GREY = colors.HexColor("#6e6e73")
    LINE = colors.HexColor("#e3e3e8")
    crit_th = st.session_state.get("critical_threshold", 60)
    warn_th = st.session_state.get("warning_threshold", 40)

    def band(v):
        return colors.HexColor("#c0392b") if v >= crit_th else \
               colors.HexColor("#b9820a") if v >= warn_th else colors.HexColor("#1a7f5a")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="NexaHR Workforce Risk Report")
    styles = getSampleStyleSheet()
    h1  = ParagraphStyle("nh1", parent=styles["Title"], textColor=NAVY, fontSize=20, alignment=0, spaceAfter=2)
    sub = ParagraphStyle("nsub", parent=styles["Normal"], textColor=GREY, fontSize=9, spaceAfter=10)
    h2  = ParagraphStyle("nh2", parent=styles["Heading2"], textColor=NAVY, fontSize=12, spaceBefore=14, spaceAfter=6)
    foot = ParagraphStyle("nfoot", parent=styles["Normal"], textColor=GREY, fontSize=7.5, spaceBefore=14)
    story = []

    total = len(df)
    crit  = int((df["Status"] == "Critical").sum())
    warn  = int((df["Status"] == "Warning").sum())
    stab  = int((df["Status"] == "Stable").sum())
    avg_r = df["Risk_Score"].mean() if total else 0
    neg   = int((df["Sentiment"] == "NEGATIVE").sum()) if "Sentiment" in df.columns else 0

    story.append(Paragraph("NexaHR Workforce Risk Report", h1))
    gen = datetime.now().strftime("%d %b %Y, %H:%M")
    src = f" &nbsp;&middot;&nbsp; Source: {file_name}" if file_name else ""
    story.append(Paragraph(f"Generated {gen}{src} &nbsp;&middot;&nbsp; {total:,} employees analysed", sub))

    # ── Summary KPI strip ──
    story.append(Paragraph("Summary", h2))
    kpi = [["Total", "Critical", "Warning", "Stable", "Avg Risk", "Negative Sentiment"],
           [f"{total:,}", str(crit), str(warn), str(stab), f"{avg_r:.0f}%", str(neg)]]
    kt = Table(kpi, colWidths=[doc.width / 6] * 6)
    kt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.5, LINE),
        ("TEXTCOLOR", (1, 1), (1, 1), colors.HexColor("#c0392b")),
        ("TEXTCOLOR", (2, 1), (2, 1), colors.HexColor("#b9820a")),
        ("TEXTCOLOR", (3, 1), (3, 1), colors.HexColor("#1a7f5a")),
    ]))
    story.append(kt)

    # ── Department breakdown chart (matplotlib, optional) ──
    if "Department" in df.columns and df["Department"].notna().any():
        dept = df.groupby("Department")["Risk_Score"].mean().sort_values()
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6.6, max(1.6, 0.45 * len(dept))))
            ax.barh(dept.index, dept.values,
                    color=["#1a7f5a" if v < warn_th else "#b9820a" if v < crit_th else "#c0392b"
                           for v in dept.values])
            ax.set_xlabel("Avg Risk Score (%)", fontsize=9, color="#424245")
            ax.set_xlim(0, 100)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=8, colors="#424245")
            for i, v in enumerate(dept.values):
                ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=8, color="#424245")
            fig.tight_layout()
            cbuf = io.BytesIO()
            fig.savefig(cbuf, format="png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            cbuf.seek(0)
            story.append(Paragraph("Average Risk by Department", h2))
            story.append(Image(cbuf, width=doc.width, height=doc.width * (fig.get_figheight() / fig.get_figwidth())))
        except Exception:
            pass

    # ── Top flagged employees ──
    flagged = df[df["Status"].isin(["Critical", "Warning"])].nlargest(
        min(12, total), "Risk_Score") if total else df.head(0)
    if len(flagged):
        story.append(Paragraph("Highest-Risk Employees", h2))
        cols = [c for c in ["Employee_ID", "Department", "Risk_Score", "Sentiment", "Status"] if c in flagged.columns]
        head = [c.replace("_", " ") for c in cols]
        rows = [head]
        for _, r in flagged.iterrows():
            rows.append([f"{r[c]:.0f}%" if c == "Risk_Score" else str(r[c]) for c in cols])
        ft = Table(rows, colWidths=[doc.width / len(cols)] * len(cols))
        tstyle = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("GRID", (0, 0), (-1, -1), 0.5, LINE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f9")]),
        ]
        if "Status" in cols:
            sidx = cols.index("Status")
            for ri in range(1, len(rows)):
                sval = rows[ri][sidx]
                col = colors.HexColor("#c0392b") if sval == "Critical" else colors.HexColor("#b9820a")
                tstyle.append(("TEXTCOLOR", (sidx, ri), (sidx, ri), col))
                tstyle.append(("FONTNAME", (sidx, ri), (sidx, ri), "Helvetica-Bold"))
        ft.setStyle(TableStyle(tstyle))
        story.append(ft)

    story.append(Paragraph(
        "Generated by NexaHR Workforce Intelligence &mdash; Random Forest + DistilBERT NLP fusion model. "
        "Academic project; results are decision-support only and not a clinical diagnosis.", foot))

    doc.build(story)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────
# CINEMATIC INTRO — anime.js overlay injected into the PARENT document on first
# page load, then dissolves while lifting the login into view (seamless hand-off).
# Mirrors the standalone demo/futuristic_splash.html aesthetic.
# ─────────────────────────────────────────────────────────────
SPLASH_INTRO = """
<script type="text/plain" id="_nx_splash_code">
import { animate, createTimeline, createTimer, stagger, svg, text, utils } from 'https://cdn.jsdelivr.net/npm/animejs/+esm';
const p = document;   // this module is injected into & RUNS IN the parent realm, so document IS the app document
// Respect the OS "reduce motion" setting: skip the cinematic intro entirely.
const _nxReduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if (!_nxReduceMotion && !p.getElementById('_nx_splash')) {
  if (!p.getElementById('_nx_splash_fonts')) {
    const f = p.createElement('link'); f.id='_nx_splash_fonts'; f.rel='stylesheet';
    f.href='https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap';
    p.head.appendChild(f);
  }
  const stl = p.createElement('style'); stl.id='_nx_splash_style';
  stl.textContent = `
#_nx_splash{position:fixed;inset:0;z-index:2147483000;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;text-align:center;
  background:#f5f5f7;background-image:radial-gradient(circle at 50% 36%, rgba(0,113,227,.07), rgba(26,127,90,.03) 45%, transparent 70%);
  font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;will-change:opacity,transform;}
#_nx_splash .boot{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:0.14em;color:#a1a1a6;min-height:16px;}
#_nx_splash .logo-wrap{width:64px;height:64px;opacity:0;}
#_nx_splash .logo-wrap svg{width:100%;height:100%;overflow:visible;}
#_nx_splash .brand{font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;font-size:clamp(34px,6vw,58px);font-weight:600;letter-spacing:-1px;color:#1d1d1f;margin:0;}
#_nx_splash .brand span{display:inline-block;will-change:transform,opacity;}
#_nx_splash .tag{font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:600;letter-spacing:0.16em;text-transform:uppercase;color:#a1a1a6;opacity:0;}
#_nx_splash .card{background:#fff;border:1px solid #e3e3e8;border-radius:18px;box-shadow:0 1px 3px rgba(0,0,0,0.04),0 4px 20px rgba(0,0,0,0.03);}
#_nx_splash .hero-panel{display:flex;gap:22px;align-items:stretch;flex-wrap:wrap;justify-content:center;margin-top:26px;}
#_nx_splash .gauge-card{width:280px;padding:24px;display:flex;flex-direction:column;align-items:center;opacity:0;}
#_nx_splash .gauge-card .label{align-self:flex-start;}
#_nx_splash .label{font-family:'JetBrains Mono',monospace;font-size:0.66rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#a1a1a6;}
#_nx_splash .gauge{position:relative;width:190px;height:190px;margin-top:8px;}
#_nx_splash .gauge svg{transform:rotate(-90deg);}
#_nx_splash .gauge .readout{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;}
#_nx_splash .gauge .readout .num{font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;font-weight:300;font-size:3rem;color:#9a6a00;line-height:1;}
#_nx_splash .gauge .readout .cap{font-family:'JetBrains Mono',monospace;font-size:0.6rem;letter-spacing:0.1em;color:#a1a1a6;text-transform:uppercase;margin-top:4px;}
#_nx_splash .kpis{display:flex;flex-direction:column;gap:16px;}
#_nx_splash .kpi{width:220px;padding:16px 20px;opacity:0;}
#_nx_splash .kpi .value{font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;font-weight:300;font-size:2rem;color:#1d1d1f;margin-top:6px;line-height:1;}
#_nx_splash .kpi .value .unit{font-size:1.05rem;opacity:.7;}
#_nx_splash .kpi .value.green{color:#059669;} #_nx_splash .kpi .value.blue{color:#2563eb;}
#_nx_splash .bar{margin-top:12px;height:6px;border-radius:99px;background:#ececf0;overflow:hidden;}
#_nx_splash .bar>i{display:block;height:100%;width:0;border-radius:99px;}
#_nx_splash .bar>i.amber{background:#9a6a00;} #_nx_splash .bar>i.green{background:#059669;} #_nx_splash .bar>i.blue{background:#2563eb;}
#_nx_splash .skip{position:fixed;bottom:22px;left:50%;transform:translateX(-50%);font-family:'JetBrains Mono',monospace;font-size:10px;letter-spacing:0.18em;text-transform:uppercase;color:#B6BCC6;opacity:0;cursor:pointer;}
  `;
  p.head.appendChild(stl);

  const ov = p.createElement('div'); ov.id='_nx_splash';
  ov.innerHTML = `
    <div class="boot" id="_nx_boot">&nbsp;</div>
    <div class="logo-wrap">
      <svg viewBox="0 0 100 100" fill="none" stroke="#1d1d1f" stroke-width="4" stroke-linecap="round" stroke-linejoin="round">
        <polygon class="draw" points="50,6 90,28 90,72 50,94 10,72 10,28"/>
        <path class="draw" d="M30 68 V40 L50 60 L70 40 V68"/>
      </svg>
    </div>
    <h1 class="brand" id="_nx_brand">NexaHR.</h1>
    <div class="tag" id="_nx_tag">Workforce Mental-Health Intelligence</div>
    <div class="hero-panel">
      <div class="card gauge-card">
        <div class="label">Overall Risk Index</div>
        <div class="gauge">
          <svg viewBox="0 0 200 200">
            <circle cx="100" cy="100" r="84" fill="none" stroke="#ececf0" stroke-width="16"/>
            <circle id="_nx_arc" cx="100" cy="100" r="84" fill="none" stroke="#9a6a00" stroke-width="16" stroke-linecap="round"/>
          </svg>
          <div class="readout"><div class="num"><span class="count" data-to="44">0</span>%</div><div class="cap">Moderate</div></div>
        </div>
      </div>
      <div class="kpis">
        <div class="card kpi"><div class="label">Employees Scanned</div><div class="value blue"><span class="count" data-to="1259">0</span></div><div class="bar"><i class="blue" data-fill="100"></i></div></div>
        <div class="card kpi"><div class="label">Critical Cases</div><div class="value"><span class="count" data-to="86">0</span></div><div class="bar"><i class="amber" data-fill="34"></i></div></div>
        <div class="card kpi"><div class="label">Model Accuracy</div><div class="value green"><span class="count" data-to="91" data-dec="1">0</span><span class="unit">%</span></div><div class="bar"><i class="green" data-fill="91"></i></div></div>
      </div>
    </div>
    <div class="skip" id="_nx_skip">Click anywhere to skip</div>
  `;
  p.body.appendChild(ov);

  const boot = ov.querySelector('#_nx_boot');
  const brandEl = ov.querySelector('#_nx_brand');
  const arc = ov.querySelector('#_nx_arc');
  const arcLen = 2 * Math.PI * 84;
  utils.set(arc, { strokeDasharray: `0 ${arcLen}` });

  function countUp(scope){
    scope.querySelectorAll('.count').forEach(el=>{
      const to=parseFloat(el.dataset.to); const dec=parseInt(el.dataset.dec||'0',10);
      animate(el, { innerHTML:[0,to], duration:1500, ease:'out(4)', modifier:utils.round(dec) });
    });
  }
  function fillBars(scope){
    scope.querySelectorAll('.bar > i').forEach(el=>
      animate(el, { width:['0%', el.dataset.fill+'%'], duration:1300, ease:'inOut(3)' }));
  }

  let finished=false;
  function dissolve(){
    if(finished) return; finished=true;
    // hand-off: lift the whole login page up as the veil fades
    const cont = p.querySelector('.block-container') || p.querySelector('[data-testid="stMainBlockContainer"]');
    if(cont){
      animate(cont, { opacity:[0,1], y:[28,0], duration:820, ease:'out(3)' });
      setTimeout(()=>{ cont.style.opacity=''; cont.style.transform=''; }, 1700);  // fail-safe
    }
    animate(ov, { opacity:[1,0], scale:[1,1.04], duration:700, ease:'inOut(2)',
      onComplete:()=>{ try{ov.remove();}catch(e){} try{stl.remove();}catch(e){} } });
  }

  function hero(){
    const { chars } = text.splitText(brandEl, { chars:true });
    if (chars.length) chars[chars.length-1].style.color = '#0071e3';  // brand dot accent
    utils.set(chars, { opacity:0 });
    const drawables = svg.createDrawable(ov.querySelectorAll('.draw'));
    const tl = createTimeline({ defaults:{ ease:'out(3)' }, onComplete:()=>setTimeout(dissolve,650) });
    tl
      .add(drawables, { draw:['0 0','0 1'], duration:950, ease:'inOut(2)' }, 0)
      .add(ov.querySelector('.logo-wrap'), { opacity:[0,1], scale:[0.7,1], duration:650, ease:'outBack' }, 0)
      .add(chars, { opacity:[0,1], y:[22,0], duration:560, delay:stagger(42,{from:'center'}) }, 420)
      .add(ov.querySelector('#_nx_tag'), { opacity:[0,1], y:[8,0], duration:500 }, '-=180')
      .add(ov.querySelector('.gauge-card'), { opacity:[0,1], y:[26,0], duration:600 }, '-=200')
      .add(ov.querySelectorAll('.kpi'), { opacity:[0,1], y:[26,0], duration:600, delay:stagger(110) }, '<')
      .add(arc, { strokeDasharray:[`0 ${arcLen}`, `${arcLen*0.44} ${arcLen}`], duration:1400, ease:'inOut(3)' }, '-=250')
      .call(()=>{ countUp(ov); fillBars(ov); }, '<')
      .add(ov.querySelector('#_nx_skip'), { opacity:[0,0.85], duration:500 }, '-=900');
  }

  ov.addEventListener('click', dissolve);
  setTimeout(dissolve, 8000);   // fail-safe: never block the login indefinitely

  (function bootLine(txt){
    const glyphs='ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#%>/';
    createTimer({ duration:1000, onUpdate:self=>{
      const r=Math.floor(self.progress*txt.length); let o='';
      for(let i=0;i<txt.length;i++) o += i<r ? txt[i] : glyphs[utils.random(0,glyphs.length-1)];
      boot.textContent=o;
    }, onComplete:()=>{ boot.textContent=txt; hero(); }});
  })('INITIALIZING WORKFORCE INTELLIGENCE');
}
</script>
<script>
// Bootstrap: the code above is inert (text/plain). Inject it as a module into the
// PARENT document so anime.js runs in the same realm as the elements it animates
// (avoids cross-realm getComputedStyle errors that broke the SVG draw + made it janky).
(function(){
  var pd = window.parent.document;
  if (pd.getElementById('_nx_splash_boot')) return;
  var code = document.getElementById('_nx_splash_code').textContent;
  var s = pd.createElement('script');
  s.type = 'module'; s.id = '_nx_splash_boot';
  s.textContent = code;
  (pd.head || pd.documentElement).appendChild(s);
})();
</script>
"""

# ─────────────────────────────────────────────────────────────
# LOGIN / SIGNUP PAGE
# ─────────────────────────────────────────────────────────────
if not st.session_state.logged_in:
    if "login_mode" not in st.session_state:
        st.session_state.login_mode = "signin"

    st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: #f5f5f7 !important; font-family: -apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; }
.stMainBlockContainer, .block-container { padding-top: 0 !important; padding-bottom: 2rem !important; max-width: 1060px !important; }
[data-testid="stMain"] { background-image: radial-gradient(600px 480px at 50% 12%, rgba(0,113,227,.06), rgba(26,127,90,.025) 55%, transparent 75%) !important; background-repeat: no-repeat !important; }
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stStatusWidget"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="InputInstructions"] { display: none !important; }
@keyframes lfu { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
.lf  { animation: lfu 0.45s cubic-bezier(0.16,1,0.3,1) forwards; }
.lfd { animation: lfu 0.45s cubic-bezier(0.16,1,0.3,1) 0.08s forwards; opacity: 0; }
[data-testid="stForm"] { background: white !important; border: 1px solid #e3e3e8 !important; border-radius: 24px !important; padding: 26px 28px !important; box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 20px rgba(0,0,0,0.04) !important; }
[data-testid="stTextInput"] label p, [data-testid="stTextInput"] label { font-family: 'JetBrains Mono', monospace !important; font-size: 0.67rem !important; font-weight: 700 !important; text-transform: uppercase !important; letter-spacing: 0.08em !important; color: #a1a1a6 !important; }
[data-testid="stTextInput"] input { background: #f7f7f9 !important; border: 1px solid #e3e3e8 !important; border-radius: 12px !important; font-size: 0.84rem !important; color: #1d1d1f !important; font-family: -apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif !important; height: 44px !important; transition: all 0.15s !important; }
[data-baseweb="base-input"]:focus-within { border-color: #1d1d1f !important; box-shadow: 0 0 0 3px rgba(29,29,31,0.07) !important; background: white !important; }
input:focus { outline: none !important; box-shadow: none !important; }
button[kind="primaryFormSubmit"], [data-testid="stBaseButton-primaryFormSubmit"] { background: #1d1d1f !important; border: none !important; border-radius: 12px !important; font-size: 0.84rem !important; font-weight: 600 !important; height: 46px !important; box-shadow: 0 1px 2px rgba(0,0,0,0.08) !important; }
button[kind="primaryFormSubmit"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { background: #424245 !important; box-shadow: 0 6px 18px rgba(29,29,31,0.30) !important; transform: translateY(-2px) !important; }
[data-testid="stBaseButton-secondary"], button[kind="secondary"] { background: transparent !important; border: none !important; box-shadow: none !important; color: #6e6e73 !important; font-size: 0.75rem !important; text-decoration: underline !important; padding: 2px 0 !important; min-height: unset !important; height: auto !important; }
[data-testid="stBaseButton-secondary"]:hover, button[kind="secondary"]:hover { color: #1d1d1f !important; background: transparent !important; transform: none !important; box-shadow: none !important; }
/* Labels render as <p>, pinned gray by the global "p,li { color }" rule — re-assert so the font responds */
button[kind="primaryFormSubmit"] p, [data-testid="stBaseButton-primaryFormSubmit"] p { color: #fff !important; }
[data-testid="stBaseButton-secondary"] p, button[kind="secondary"] p { color: #6e6e73 !important; }
[data-testid="stBaseButton-secondary"]:hover p, button[kind="secondary"]:hover p { color: #1d1d1f !important; }
</style>""", unsafe_allow_html=True)

    # Cinematic intro — play once per page load, then dissolve into the login.
    if not st.session_state.get("_nx_splash_done"):
        st.session_state["_nx_splash_done"] = True
        components.html(SPLASH_INTRO, height=0)

    components.html("""
<script>
(function(){
  var p = window.parent.document;
  // Inject styles + overlay once; they persist in the parent DOM across reruns.
  if(!p.getElementById('_nx_style')){
    var s = p.createElement('style'); s.id = '_nx_style';
    s.textContent = '@keyframes _nxSpin{to{transform:rotate(360deg)}}'
      + '#_nx_overlay{display:none;position:fixed;top:0;left:0;width:100vw;height:100vh;'
      + 'background:rgba(245,245,247,0.9);backdrop-filter:saturate(180%) blur(20px);-webkit-backdrop-filter:saturate(180%) blur(20px);'
      + 'z-index:999999;align-items:center;justify-content:center;}'
      + '#_nx_card{background:#fff;padding:36px 52px;border-radius:20px;border:1px solid #e3e3e8;'
      + 'box-shadow:0 8px 40px rgba(0,0,0,0.1);display:flex;flex-direction:column;align-items:center;gap:14px;}'
      + '#_nx_ring{width:28px;height:28px;border:2.5px solid #e3e3e8;border-top-color:#1d1d1f;'
      + 'border-radius:50%;animation:_nxSpin 0.7s linear infinite;}'
      + '#_nx_label{font-family:Inter,sans-serif;font-size:0.84rem;color:#424245;font-weight:500;margin:0;}';
    p.head.appendChild(s);
  }
  if(!p.getElementById('_nx_overlay')){
    var o = p.createElement('div'); o.id = '_nx_overlay';
    o.innerHTML = '<div id="_nx_card"><div id="_nx_ring"></div><p id="_nx_label">Validating credentials…</p></div>';
    p.body.appendChild(o);
  }
  var overlay = p.getElementById('_nx_overlay');

  function show(t){ overlay.style.display='flex'; p.getElementById('_nx_label').textContent = t||'Processing…';
    if(p._nxTo) clearTimeout(p._nxTo); p._nxTo = setTimeout(hide, 6000); }   // fail-safe: never spin forever
  function hide(){ overlay.style.display='none'; if(p._nxTo){ clearTimeout(p._nxTo); p._nxTo=null; } }

  function maybeShow(){
    // Only show the overlay when every form field is filled. Empty fields take the
    // st.error branch (no spinner) which would otherwise leave the overlay stuck.
    var ins = p.querySelectorAll('[data-testid="stForm"] input');
    var empty = ins.length === 0;
    ins.forEach(function(i){ if(!i.value.trim()) empty = true; });
    if(empty){ hide(); return; }
    show('Validating credentials…');
  }
  function wire(){
    var btn = p.querySelector('[data-testid="stBaseButton-primaryFormSubmit"]');
    if(btn && !btn._nx){
      btn._nx = true;
      btn.addEventListener('click', maybeShow);
    }
    // Also trigger on Enter inside a form field — pressing Enter submits the form
    // without firing the button's click event, so the animation was being skipped.
    p.querySelectorAll('[data-testid="stForm"] input').forEach(function(i){
      if(i._nxEnter) return;
      i._nxEnter = true;
      i.addEventListener('keydown', function(e){ if(e.key === 'Enter') maybeShow(); });
    });
  }

  // Re-create the observer each run (the previous iframe's context is torn down on rerun).
  if(p._nxObs){ try{ p._nxObs.disconnect(); }catch(e){} }
  var prev = false;
  p._nxObs = new MutationObserver(function(){
    var running = !!p.querySelector('[data-testid="stSpinner"]');
    var errored = !!p.querySelector('[data-testid="stAlert"]');
    // hide when the validation spinner finishes, OR when a validation error is shown
    if((prev && !running) || (errored && !running)) hide();
    prev = running;
    wire();
  });
  p._nxObs.observe(p.body, {childList:true, subtree:true});
  wire();
})();
</script>
""", height=0)

    # ── BRAND BADGE ──────────────────────────────────────────
    st.markdown('<div class="lf" style="text-align:center;padding:2.5rem 0 1.5rem;"><div style="width:48px;height:48px;background:#1d1d1f;border-radius:14px;display:inline-flex;align-items:center;justify-content:center;box-shadow:0 6px 18px rgba(29,29,31,0.22);margin-bottom:0.9rem;"><svg width="22" height="22" viewBox="0 0 24 24" fill="none"><path d="M3 9L12 2L21 9V20C21 20.55 20.78 21.04 20.41 21.41C20.04 21.79 19.55 22 19 22H5C4.45 22 3.96 21.79 3.59 21.41C3.21 21.04 3 20.55 3 20V9Z" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/><path d="M9 22V12H15V22" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></div><h2 style="font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;font-size:1.3rem;font-weight:600;color:#1d1d1f;margin:0 0 0.3rem;letter-spacing:-0.3px;">NexaHR<span style="color:#0071e3;">.</span> <span style="font-size:0.6rem;padding:2px 7px;border-radius:5px;background:rgba(29,29,31,0.08);color:#424245;font-family:\'JetBrains Mono\',monospace;font-weight:700;letter-spacing:0.07em;text-transform:uppercase;">Enterprise</span></h2><p style="font-size:0.77rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">AI-driven workforce intelligence &amp; sentiment analytics</p></div>', unsafe_allow_html=True)

    # ── TWO-PANEL LAYOUT ─────────────────────────────────────
    left_col, right_col = st.columns([5, 7], gap="large")

    # LEFT — Info / platform overview (pure HTML, no blank lines between elements)
    with left_col:
        st.markdown('<div class="lf" style="background:white;border:1px solid #e3e3e8;border-radius:24px;padding:26px 28px;box-shadow:0 1px 3px rgba(0,0,0,0.04),0 4px 20px rgba(0,0,0,0.04);display:flex;flex-direction:column;gap:18px;height:100%;"><div><div style="display:flex;align-items:center;gap:7px;margin-bottom:8px;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" stroke="#424245" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg><span style="font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;font-size:0.82rem;font-weight:600;color:#1d1d1f;">Authorized Access Portal</span></div><p style="font-size:0.74rem;color:#6e6e73;line-height:1.7;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">Sign in to access real-time workforce mood diagnostics, AI-powered sentiment screening, and confidential HR analytics for your organization.</p></div><div><p style="font-family:\'JetBrains Mono\',monospace;font-size:0.63rem;font-weight:700;letter-spacing:0.09em;text-transform:uppercase;color:#0071e3;margin:0 0 8px;">Platform Capabilities</p><div style="background:#f7f7f9;border:1px solid #ececf0;border-radius:12px;padding:11px 13px;margin-bottom:7px;"><div style="display:flex;align-items:center;gap:6px;margin:0 0 2px;"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" style="flex-shrink:0;"><path d="M3 12h4l3 8 4-16 3 8h4" stroke="#424245" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg><span style="font-size:0.75rem;font-weight:600;color:#1d1d1f;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">AI Mental Health Screening</span></div><p style="font-size:0.69rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">Random Forest + DistilBERT NLP fusion model</p></div><div style="background:#f7f7f9;border:1px solid #ececf0;border-radius:12px;padding:11px 13px;margin-bottom:7px;"><div style="display:flex;align-items:center;gap:6px;margin:0 0 2px;"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" style="flex-shrink:0;"><path d="M3 20h18M6 20v-6M12 20V7M18 20v-9" stroke="#424245" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg><span style="font-size:0.75rem;font-weight:600;color:#1d1d1f;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">Workforce Risk Dashboard</span></div><p style="font-size:0.69rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">Burnout indicators &amp; department risk heatmaps</p></div><div style="background:#f7f7f9;border:1px solid #ececf0;border-radius:12px;padding:11px 13px;"><div style="display:flex;align-items:center;gap:6px;margin:0 0 2px;"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" style="flex-shrink:0;"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" stroke="#424245" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg><span style="font-size:0.75rem;font-weight:600;color:#1d1d1f;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">Gemini AI Co-Pilot</span></div><p style="font-size:0.69rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">LangChain-powered conversational HR analysis</p></div></div><div style="margin-top:auto;padding:11px 13px;background:#f7f7f9;border:1px solid #e3e3e8;border-radius:12px;"><div style="display:flex;align-items:center;gap:6px;"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" style="flex-shrink:0;"><circle cx="12" cy="12" r="9" stroke="#a1a1a6" stroke-width="1.8"/><path d="M12 11v5" stroke="#a1a1a6" stroke-width="1.8" stroke-linecap="round"/><circle cx="12" cy="7.5" r="1" fill="#a1a1a6"/></svg><p style="font-family:\'JetBrains Mono\',monospace;font-size:0.62rem;color:#a1a1a6;margin:0;line-height:1.65;">Academic project — uses sample data for demonstration purposes only.</p></div></div></div>', unsafe_allow_html=True)

    # RIGHT — Auth form
    with right_col:
        mode = st.session_state.login_mode
        titles = {
            "signin": ("Secure Portal Access",    "Sign in to your active evaluation console."),
            "signup": ("New Employee Enrollment",  "Register your credentials with the NexaHR system."),
            "reset":  ("Access Key Recovery",      "We'll send a recovery link to your corporate email."),
        }
        title_text, sub_text = titles[mode]

        # ── SIGN IN ──────────────────────────────────────────
        if mode == "signin":
            with st.form("login_form", clear_on_submit=False):
                st.markdown(f'<div style="border-bottom:1px solid #ececf0;padding-bottom:14px;margin-bottom:18px;"><h3 style="font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;font-size:0.88rem;font-weight:600;color:#1d1d1f;margin:0 0 3px;">{title_text}</h3><p style="font-size:0.72rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">{sub_text}</p></div>', unsafe_allow_html=True)
                email_in  = st.text_input("Corporate email address", placeholder="you@company.com", key="li_email")
                st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.67rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#a1a1a6;margin:0 0 4px;">Access Protocol Key</p>', unsafe_allow_html=True)
                pwd_in    = st.text_input("Password", type="password", placeholder="Enter your password", key="li_pwd", label_visibility="collapsed")
                login_btn = st.form_submit_button("Validate Credentials", use_container_width=True, type="primary")
            tog_c, fgt_c = st.columns(2)
            with tog_c:
                if st.button("Enroll new account →", key="to_signup"):
                    st.session_state.login_mode = "signup"; st.rerun()
            with fgt_c:
                if st.button("Forgot access key?", key="to_reset"):
                    st.session_state.login_mode = "reset"; st.rerun()
            if login_btn:
                if not email_in or not pwd_in:
                    st.error("Please enter your email and password.")
                else:
                    with st.spinner("Validating credentials…"):
                        try:
                            user = sign_in(email_in.strip(), pwd_in)
                            st.session_state.logged_in = True
                            st.session_state.username  = user.get("email", email_in)
                            st.session_state.user_uid  = user.get("localId", "")
                            st.session_state.id_token  = user.get("idToken", "")
                            st.rerun()
                        except ValueError as e:
                            st.error(str(e))

        # ── SIGN UP ──────────────────────────────────────────
        elif mode == "signup":
            with st.form("signup_form", clear_on_submit=True):
                st.markdown(f'<div style="border-bottom:1px solid #ececf0;padding-bottom:14px;margin-bottom:18px;"><h3 style="font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;font-size:0.88rem;font-weight:600;color:#1d1d1f;margin:0 0 3px;">{title_text}</h3><p style="font-size:0.72rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">{sub_text}</p></div>', unsafe_allow_html=True)
                email_up   = st.text_input("Corporate email address", placeholder="you@company.com", key="su_email")
                pwd_up     = st.text_input("Access protocol key", type="password", placeholder="Minimum 6 characters", key="su_pwd")
                pwd_up2    = st.text_input("Confirm access key", type="password", placeholder="Repeat your password", key="su_pwd2")
                signup_btn = st.form_submit_button("Enroll & Request Access", use_container_width=True, type="primary")
            if st.button("← Back to sign in", key="to_signin"):
                st.session_state.login_mode = "signin"; st.rerun()
            if signup_btn:
                if not email_up or not pwd_up:
                    st.error("Please fill in all fields.")
                elif pwd_up != pwd_up2:
                    st.error("Passwords do not match.")
                elif len(pwd_up) < 6:
                    st.error("Password must be at least 6 characters.")
                else:
                    with st.spinner("Creating your account…"):
                        try:
                            user = sign_up(email_up.strip(), pwd_up)
                            st.session_state.logged_in = True
                            st.session_state.username  = user.get("email", email_up)
                            st.session_state.user_uid  = user.get("localId", "")
                            st.session_state.id_token  = user.get("idToken", "")
                            st.rerun()
                        except ValueError as e:
                            st.error(str(e))

        # ── PASSWORD RESET ────────────────────────────────────
        else:
            with st.form("reset_form", clear_on_submit=True):
                st.markdown(f'<div style="border-bottom:1px solid #ececf0;padding-bottom:14px;margin-bottom:18px;"><h3 style="font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;font-size:0.88rem;font-weight:600;color:#1d1d1f;margin:0 0 3px;">{title_text}</h3><p style="font-size:0.72rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">{sub_text}</p></div>', unsafe_allow_html=True)
                email_rst = st.text_input("Corporate email address", placeholder="you@company.com", key="rst_email")
                reset_btn = st.form_submit_button("Send Recovery Link", use_container_width=True, type="primary")
            if st.button("← Back to sign in", key="to_signin_r"):
                st.session_state.login_mode = "signin"; st.rerun()
            if reset_btn:
                if not email_rst:
                    st.error("Please enter your email address.")
                else:
                    with st.spinner("Sending recovery link…"):
                        try:
                            send_password_reset(email_rst.strip())
                            st.success("Recovery link sent — check your inbox.")
                        except ValueError as e:
                            st.error(str(e))

        # Security / support footer
        st.markdown('<div style="border-top:1px solid #ececf0;padding-top:16px;margin-top:8px;display:grid;grid-template-columns:1fr 1fr;gap:16px;"><div><p style="font-size:0.75rem;font-weight:600;color:#1d1d1f;margin:0 0 3px;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">★ Account Security</p><p style="font-size:0.69rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;line-height:1.55;">Sign-in is handled through Firebase Authentication.</p></div><div><p style="font-size:0.75rem;font-weight:600;color:#1d1d1f;margin:0 0 3px;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;">Need Assistance?</p><p style="font-size:0.69rem;color:#6e6e73;margin:0;font-family:-apple-system,BlinkMacSystemFont,\'SF Pro Display\',\'SF Pro Text\',\'Inter\',\'Helvetica Neue\',sans-serif;line-height:1.55;">Contact <span style="color:#1d1d1f;font-weight:500;">support@nexahr.ai</span> for account access.</p></div></div>', unsafe_allow_html=True)

    # ── FOOTER ───────────────────────────────────────────────
    st.markdown(f'<p style="text-align:center;color:#a1a1a6;font-size:0.64rem;margin-top:1.5rem;font-family:\'JetBrains Mono\',monospace;letter-spacing:0.06em;text-transform:uppercase;">© {datetime.now().year} NexaHR · AI-Powered Workforce Intelligence</p>', unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────
# AUTHENTICATED APP
# ─────────────────────────────────────────────────────────────

# ── AUTHENTICATED SHELL (light header bar) ───────────────────
# Remove the login "Validating credentials…" overlay if it leaked into the
# parent document (the login iframe that normally hides it is gone after rerun).
components.html("""
<script>
(function(){
  var p = window.parent.document;
  var o = p.getElementById('_nx_overlay');
  if (o) { o.remove(); }
})();
</script>
""", height=0)

nav = st.session_state.current_nav

# Friendly display name from the signed-in email
_user = str(st.session_state.get("username", "user")).split("@")[0].capitalize()

# Live system date for the header chip
_sys_date = datetime.now().strftime("%Y-%m-%d")

# Company risk index for the header chip (from loaded results, if any)
if st.session_state.results_df is not None and len(st.session_state.results_df):
    _res_h = st.session_state.results_df
    _avg_h = _res_h["Risk_Score"].mean()
    _idx_label = f"{_avg_h:.0f}%"
    _idx_dot = ("#c0392b" if _avg_h >= st.session_state.critical_threshold
                else "#b9820a" if _avg_h >= st.session_state.warning_threshold
                else "#1a7f5a")
else:
    _idx_label, _idx_dot = "\u2014", "#a1a1a6"

# Top header bar
st.markdown(f"""
<div style="display:flex;align-items:center;justify-content:space-between;gap:1rem;
     background:rgba(255,255,255,0.72);backdrop-filter:saturate(180%) blur(20px);-webkit-backdrop-filter:saturate(180%) blur(20px);
     border:1px solid rgba(0,0,0,.06);
     border-radius:18px;padding:0.7rem 1.15rem;margin-bottom:0.85rem;box-shadow:0 1px 2px rgba(0,0,0,.04), 0 8px 30px rgba(0,0,0,.05);">
  <div style="display:flex;align-items:center;gap:0.7rem;">
    <div style="width:38px;height:38px;background:#1d1d1f;border-radius:11px;display:flex;align-items:center;justify-content:center;box-shadow:0 4px 12px rgba(29,29,31,0.22);">
      <svg width="19" height="19" viewBox="0 0 24 24" fill="none"><path d="M3 9L12 2L21 9V20C21 20.55 20.78 21.04 20.41 21.41C20.04 21.79 19.55 22 19 22H5C4.45 22 3.96 21.79 3.59 21.41C3.21 21.04 3 20.55 3 20V9Z" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/><path d="M9 22V12H15V22" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>
    <div>
      <p style="margin:0;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;font-weight:600;color:#1d1d1f;font-size:1.05rem;line-height:1.1;letter-spacing:-0.3px;">NexaHR<span style="color:#0071e3;">.</span> <span style="font-size:0.55rem;padding:2px 6px;border-radius:5px;background:rgba(29,29,31,0.08);color:#424245;font-family:'JetBrains Mono',monospace;font-weight:700;letter-spacing:0.07em;vertical-align:middle;">ENTERPRISE</span></p>
      <p style="margin:0;color:#a1a1a6;font-size:0.68rem;">Workforce intelligence &amp; sentiment analytics</p>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:1.1rem;">
    <div style="display:flex;align-items:center;gap:0.5rem;background:#f7f7f9;border:1px solid #e3e3e8;border-radius:99px;padding:0.35rem 0.85rem;">
      <span style="width:8px;height:8px;border-radius:50%;background:{_idx_dot};box-shadow:0 0 0 3px {_idx_dot}22;"></span>
      <span style="font-family:'JetBrains Mono',monospace;font-size:0.6rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6e6e73;">Risk Index</span>
      <span style="font-family:'JetBrains Mono',monospace;font-size:0.82rem;font-weight:700;color:#1d1d1f;">{_idx_label}</span>
    </div>
    <div style="text-align:right;">
      <p style="margin:0;font-family:'JetBrains Mono',monospace;font-size:0.56rem;color:#a1a1a6;letter-spacing:0.08em;">SYSTEM DATE</p>
      <p style="margin:0;font-family:'JetBrains Mono',monospace;font-size:0.72rem;font-weight:600;color:#1d1d1f;">{_sys_date}</p>
    </div>
    <div style="display:flex;align-items:center;gap:0.5rem;padding-left:0.9rem;border-left:1px solid #e3e3e8;">
      <div style="width:32px;height:32px;border-radius:50%;background:#1d1d1f;color:#fff;display:flex;align-items:center;justify-content:center;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;font-weight:600;font-size:0.8rem;">{_user[:1]}</div>
      <span style="font-size:0.8rem;color:#424245;font-weight:500;">{_user}</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Top-nav styling: de-emojified, icon-led segmented control ──
# Monoline SVG icons injected via CSS masks so they inherit the label colour
# (white on the active/primary tab, slate-grey on inactive tabs).
st.markdown("""<style>
/* Apple segmented-control: transparent inactive tabs, floating white active pill */
.st-key-nav_dash button, .st-key-nav_indiv button, .st-key-nav_copilot button {
  border-radius:11px !important; font-weight:500 !important; letter-spacing:-0.01em !important;
  border:none !important; background:transparent !important; box-shadow:none !important;
  color:#6e6e73 !important; min-height:40px !important;
  transition:all .25s var(--nx-ease) !important;
}
.st-key-nav_dash button:hover, .st-key-nav_indiv button:hover, .st-key-nav_copilot button:hover {
  background:rgba(0,0,0,.045) !important; color:#1d1d1f !important;
  transform:none !important; box-shadow:none !important;
}
.st-key-nav_dash button[kind="primary"], .st-key-nav_indiv button[kind="primary"], .st-key-nav_copilot button[kind="primary"] {
  background:#fff !important; color:#1d1d1f !important; font-weight:600 !important;
  box-shadow:0 1px 3px rgba(0,0,0,.08), 0 6px 18px rgba(0,0,0,.06) !important;
}
.st-key-nav_dash button[kind="primary"]:hover, .st-key-nav_indiv button[kind="primary"]:hover, .st-key-nav_copilot button[kind="primary"]:hover {
  background:#fff !important; box-shadow:0 1px 3px rgba(0,0,0,.08), 0 6px 18px rgba(0,0,0,.06) !important;
}
.st-key-nav_dash button p, .st-key-nav_indiv button p, .st-key-nav_copilot button p { color:inherit !important; }
.st-key-nav_dash button[kind="primary"] p, .st-key-nav_indiv button[kind="primary"] p, .st-key-nav_copilot button[kind="primary"] p { color:#1d1d1f !important; }
.st-key-nav_dash button p, .st-key-nav_indiv button p, .st-key-nav_copilot button p,
[data-testid="stPopoverButton"] p { display:inline-flex !important; align-items:center; }
.st-key-nav_dash button p::before, .st-key-nav_indiv button p::before,
.st-key-nav_copilot button p::before, [data-testid="stPopoverButton"] p::before {
  content:""; display:inline-block; width:15px; height:15px; margin-right:8px; flex:0 0 auto;
  background-color:currentColor;
  -webkit-mask-repeat:no-repeat; mask-repeat:no-repeat;
  -webkit-mask-position:center; mask-position:center;
  -webkit-mask-size:contain; mask-size:contain;
}
.st-key-nav_dash button p::before {
  -webkit-mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><rect x='3' y='3' width='7' height='9' rx='1'/><rect x='14' y='3' width='7' height='5' rx='1'/><rect x='14' y='12' width='7' height='9' rx='1'/><rect x='3' y='16' width='7' height='5' rx='1'/></svg>");
  mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><rect x='3' y='3' width='7' height='9' rx='1'/><rect x='14' y='3' width='7' height='5' rx='1'/><rect x='14' y='12' width='7' height='9' rx='1'/><rect x='3' y='16' width='7' height='5' rx='1'/></svg>");
}
.st-key-nav_indiv button p::before {
  -webkit-mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2'/><circle cx='12' cy='7' r='4'/></svg>");
  mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2'/><circle cx='12' cy='7' r='4'/></svg>");
}
.st-key-nav_copilot button p::before {
  -webkit-mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M12 3l1.6 4.4L18 9l-4.4 1.6L12 15l-1.6-4.4L6 9l4.4-1.6z'/><path d='M19 13l.7 1.9 1.9.7-1.9.7-.7 1.9-.7-1.9-1.9-.7 1.9-.7z'/></svg>");
  mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><path d='M12 3l1.6 4.4L18 9l-4.4 1.6L12 15l-1.6-4.4L6 9l4.4-1.6z'/><path d='M19 13l.7 1.9 1.9.7-1.9.7-.7 1.9-.7-1.9-1.9-.7 1.9-.7z'/></svg>");
}
[data-testid="stPopoverButton"] p::before {
  width:14px; height:14px;
  -webkit-mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='3'/><path d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/></svg>");
  mask-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'><circle cx='12' cy='12' r='3'/><path d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/></svg>");
}
</style>""", unsafe_allow_html=True)

# Tab navigation + actions
_n1, _n2, _n3, _nsp, _nset, _nout = st.columns([1.15, 1.55, 1.2, 1.7, 1.05, 0.9])
for _col, (_lbl, _key) in zip(
    (_n1, _n2, _n3),
    [("Dashboard", "nav_dash"),
     ("Individual Analysis", "nav_indiv"),
     ("AI Co-Pilot", "nav_copilot")],
):
    with _col:
        if st.button(_lbl, key=_key, use_container_width=True,
                     type=("primary" if nav == _lbl else "secondary")):
            st.session_state.current_nav = _lbl
            st.rerun()

with _nset:
    with st.popover("Settings", use_container_width=True):
        st.markdown("**Risk thresholds**")
        _crit_set = st.slider(
            "Critical (\u2265%)", 40, 90, st.session_state.critical_threshold, 5)
        st.session_state.critical_threshold = _crit_set
        # Warning must stay below Critical, so cap its range at Critical - 5.
        _warn_max = _crit_set - 5
        _warn_set = st.slider(
            "Warning (\u2265%)", 20, _warn_max,
            min(st.session_state.warning_threshold, _warn_max), 5)
        st.session_state.warning_threshold = _warn_set
        st.caption(
            f"Labels each employee's risk score: **\u2265{_crit_set}% Critical**, "
            f"**\u2265{_warn_set}% Warning**, below that **Stable**. Adjusting these "
            "re-classifies the whole dashboard instantly \u2014 no need to re-run.")
        st.caption(f"Signed in as **{_user}** \u00b7 Administrator \u00b7 NexaHR")

with _nout:
    if st.button("Sign out", key="sign_out", use_container_width=True):
        for _k in list(st.session_state.keys()):
            del st.session_state[_k]
        st.rerun()

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# (Page-transition animation is injected at the END of the script — see the
# components.html call at the bottom of this file. It must run after the view
# content has rendered; firing it here animated the OLD view and finished
# before the new elements ever streamed in, so tab switches looked instant.)


# ═════════════════════════════════════════════════════════════
# VIEW 1 — DASHBOARD
# ═════════════════════════════════════════════════════════════
if nav == "Dashboard":

    st.markdown("""
    <div style="margin-bottom:1.25rem;">
      <p style="font-family:'JetBrains Mono',monospace;font-size:0.64rem;font-weight:700;letter-spacing:0.11em;text-transform:uppercase;color:#0071e3;margin:0 0 0.5rem;">Workforce Intelligence</p>
      <h1>Enterprise Dashboard</h1>
      <p style="color:#6e6e73;margin:0.3rem 0 0;font-size:0.92rem;">
        Upload workforce survey data for AI-driven burnout &amp; sentiment analysis.
      </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop HR survey CSV here, or click to browse",
        type="csv",
        help="CSV should include: Age, Work_Hours_Per_Week, Department, and Feedback / Feedback_Text columns.",
    )

    # Resolve the data source: a real upload always wins; otherwise the bundled
    # sample (loaded from the empty state below) lets a first-time user try the
    # full pipeline without hunting for a CSV.
    _SAMPLE_CSV = "data/nexahr_real_osmi.csv"
    df_raw, _src_name = None, None
    if uploaded is not None:
        df_raw, _src_name = pd.read_csv(uploaded), uploaded.name
        st.session_state.pop("use_sample", None)
    elif st.session_state.get("use_sample") and os.path.exists(_SAMPLE_CSV):
        df_raw, _src_name = pd.read_csv(_SAMPLE_CSV), "sample_workforce.csv"

    # ── First-run empty state ─────────────────────────────────
    if df_raw is None and st.session_state.results_df is None:
        st.markdown("""
        <div class="nx-card" style="padding:2.4rem 2rem;text-align:center;margin-top:0.4rem;">
          <div style="width:44px;height:44px;border-radius:13px;background:#ececf0;display:inline-flex;
               align-items:center;justify-content:center;margin-bottom:0.9rem;">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6e6e73" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>
          </div>
          <h3 style="margin:0 0 0.35rem;">No analysis yet</h3>
          <p style="margin:0 auto;max-width:520px;font-size:0.88rem;">
            Upload an HR survey CSV above, or load the bundled sample dataset to see the full
            burnout &amp; sentiment pipeline in action — KPIs, department charts, and the employee ledger.
          </p>
        </div>
        """, unsafe_allow_html=True)
        _es1, _es2, _es3 = st.columns([1.35, 1.3, 1.35])
        with _es2:
            if os.path.exists(_SAMPLE_CSV):
                if st.button("Load sample dataset", key="load_sample", icon=":material/dataset:",
                             use_container_width=True,
                             help="1,259 anonymised OSMI survey responses bundled with the project."):
                    st.session_state.use_sample = True
                    st.rerun()

    if df_raw is not None:
        st.session_state.last_file_name = _src_name

        with st.expander(f"Preview — {_src_name}  ({len(df_raw):,} rows)", expanded=False,
                         icon=":material/table_view:"):
            st.dataframe(df_raw.head(8), use_container_width=True, hide_index=True)

        # ── Validate columns so silent defaulting is visible to the user ──
        _v = validate_survey_columns(df_raw)
        _n_present = len(_v["present"])

        if _n_present == 0 and not _v["has_feedback"]:
            st.error(
                "**No expected columns were found in this file.** Every score would be "
                "based on default values, so the results would be meaningless. Please "
                "check you uploaded the right HR survey CSV.\n\n"
                "Expected columns: `Age`, `Work_Hours_Per_Week`, `Years_at_Company`, "
                "the five `Screening_*` scores, `Gender`, `Department`, `Remote_Status`, "
                "and `Feedback_Text` (or `Feedback`)."
            )
        elif _v["missing"] or not _v["has_feedback"]:
            _lines = []
            for _m in _v["missing"]:
                if _m["hint"]:
                    _lines.append(
                        f"- **{_m['col']}** — not found, but your file has **`{_m['hint']}`**. "
                        f"Rename it to match; using default `{_m['default']}` until then.")
                else:
                    _lines.append(
                        f"- **{_m['col']}** — missing → using default `{_m['default']}` for every row.")
            if not _v["has_feedback"]:
                if _v["feedback_hint"]:
                    _lines.append(
                        f"- **Feedback_Text** — not found, but your file has **`{_v['feedback_hint']}`**. "
                        "Rename it; sentiment analysis is skipped until then.")
                else:
                    _lines.append(
                        "- **Feedback_Text / Feedback** — no free-text feedback column → NLP "
                        "sentiment analysis is skipped (every employee treated as neutral).")
            # Tailor the header so it stays accurate: only mention "defaults" when
            # tabular columns are actually missing. When every expected column is
            # present and only the (optional) feedback column is absent, say so
            # plainly instead of the misleading "filled with defaults" wording.
            if _v["missing"]:
                _header = (
                    f"**{_n_present}/{_v['total_expected']} expected columns found.** "
                    "Missing fields are filled with defaults, which can skew the results:"
                )
            else:
                _header = (
                    f"**All {_v['total_expected']} expected columns found**, but no free-text "
                    "feedback column was detected:"
                )
            st.warning(_header + "\n\n" + "\n".join(_lines))
        else:
            st.success(
                f"All {_v['total_expected']} expected columns found"
                + (" · feedback column detected." if _v["has_feedback"] else ".")
            )

        if st.button("Run Workforce Analysis", type="primary", key="run_batch",
                     icon=":material/bolt:"):
            prog  = st.progress(0, text="Initialising AI engine…")
            total = len(df_raw)

            def _on_progress(done, tot):
                prog.progress(min(done / tot, 1.0),
                              text=f"Scoring sentiment · {done} / {tot} comments…")

            calc_rows = calculate_risk_batch(df_raw, progress_cb=_on_progress)
            results   = df_raw.reset_index(drop=True).copy()
            for col in ("Risk_Score", "Tabular_Prob", "Sentiment", "Sentiment_Score", "Status"):
                results[col] = [r[col] for r in calc_rows]
            prog.empty()
            st.session_state.results_df = results
            st.rerun()

    # ── Results ──────────────────────────────────────────────
    if st.session_state.results_df is not None:
        # Work on a copy and re-derive Status from the stored scores using the
        # CURRENT thresholds, so changing them in Settings re-classifies the whole
        # dashboard instantly without needing to re-run the analysis.
        res = st.session_state.results_df.copy()
        _crit_t = st.session_state.critical_threshold
        _warn_t = st.session_state.warning_threshold
        res["Status"] = res["Risk_Score"].map(
            lambda s: "Critical" if s >= _crit_t else "Warning" if s >= _warn_t else "Stable")
        crit_n = int((res["Status"] == "Critical").sum())
        warn_n = int((res["Status"] == "Warning").sum())
        stab_n = int((res["Status"] == "Stable").sum())
        avg_r  = res["Risk_Score"].mean()
        neg_n  = int((res["Sentiment"] == "NEGATIVE").sum())
        total  = len(res)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # ── KPI metric cards (inspiration style) ──────────────
        _ic_users  = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
        _ic_alert  = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
        _ic_clock  = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
        _ic_gauge  = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 1 18 0"/><line x1="12" y1="12" x2="16" y2="9"/></svg>'
        _ic_chat   = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>'

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(kpi_card_html("Total Analysed", f"{total:,}", _ic_users,
                        caption="Employees scored"), unsafe_allow_html=True)
        with k2:
            st.markdown(kpi_card_html("Critical Risk", str(crit_n), _ic_alert, accent="#c0392b",
                        bar_pct=crit_n/total*100, caption=f"{crit_n/total*100:.0f}% of workforce"), unsafe_allow_html=True)
        with k3:
            st.markdown(kpi_card_html("At Warning", str(warn_n), _ic_clock, accent="#b9820a",
                        bar_pct=warn_n/total*100, caption=f"{warn_n/total*100:.0f}% of workforce"), unsafe_allow_html=True)
        with k4:
            st.markdown(kpi_card_html("Avg Risk Score", f"{avg_r:.0f}%", _ic_gauge,
                        bar_pct=avg_r, caption="Across all employees"), unsafe_allow_html=True)
        with k5:
            st.markdown(kpi_card_html("Negative Sentiment", str(neg_n), _ic_chat, accent="#c0392b",
                        bar_pct=neg_n/total*100, caption=f"{neg_n/total*100:.0f}% flagged negative"), unsafe_allow_html=True)

        st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)

        # ── Charts row ───────────────────────────────────────
        if PLOTLY:
            c1, c2, c3 = st.columns([1, 1.15, 1.25])

            with c1:
                fig = go.Figure(go.Pie(
                    labels=["Critical", "Warning", "Stable"],
                    values=[crit_n, warn_n, stab_n],
                    hole=0.66,
                    marker_colors=["#c0392b", "#b9820a", "#1a7f5a"],
                    textinfo="percent",
                    textfont_size=12,
                    hovertemplate="%{label}: %{value} employees<extra></extra>",
                ))
                fig.update_layout(
                    title=dict(text="Risk Distribution", font=dict(family="SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif", size=14, color="#1d1d1f"), x=0.5),
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.22,
                                xanchor="center", x=0.5, font=dict(family="SF Pro Text, -apple-system, Helvetica Neue, Arial, sans-serif", size=11)),
                    margin=dict(t=48, b=10, l=10, r=10), height=290,
                    paper_bgcolor="white", plot_bgcolor="white",
                    annotations=[dict(text=f"<b>{total}</b><br><span style='font-size:10px'>total</span>",
                                      x=0.5, y=0.5, showarrow=False,
                                      font=dict(family="SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif", size=15, color="#1d1d1f"))]
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            with c2:
                if "Department" in res.columns:
                    dept_risk = res.groupby("Department")["Risk_Score"].mean().sort_values()
                    fig2 = px.bar(
                        x=dept_risk.values, y=dept_risk.index, orientation="h",
                        title="Avg Risk by Department",
                        labels={"x": "Avg Risk (%)", "y": ""},
                        color=dept_risk.values,
                        color_continuous_scale=[[0,"#1a7f5a"],[0.4,"#b9820a"],[1,"#c0392b"]],
                        color_continuous_midpoint=st.session_state.warning_threshold,
                    )
                    fig2.update_layout(
                        title=dict(font=dict(family="SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif", size=14, color="#1d1d1f"), x=0.5),
                        coloraxis_showscale=False,
                        margin=dict(t=48, b=10, l=10, r=10), height=290,
                        paper_bgcolor="white", plot_bgcolor="white",
                        font=dict(family="SF Pro Text, -apple-system, Helvetica Neue, Arial, sans-serif"),
                        xaxis=dict(gridcolor="#ececf0"),
                        yaxis=dict(gridcolor="#ececf0"),
                    )
                    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.info("Add a **Department** column to see the department breakdown chart.")

            with c3:
                if "Work_Hours_Per_Week" in res.columns:
                    hover_data = {k: True for k in ["Department", "Age", "Sentiment"]
                                  if k in res.columns}
                    hover_data["Risk_Score"] = True
                    fig3 = px.scatter(
                        res, x="Work_Hours_Per_Week", y="Risk_Score",
                        color="Status",
                        color_discrete_map={"Critical": "#c0392b", "Warning": "#b9820a", "Stable": "#1a7f5a"},
                        title="Work Hours vs Risk Score",
                        labels={"Work_Hours_Per_Week": "Hours / Week", "Risk_Score": "Risk Score (%)"},
                        opacity=0.75,
                        hover_data=hover_data,
                    )
                    fig3.update_traces(marker=dict(size=7, line=dict(width=0.5, color="white")))
                    fig3.update_layout(
                        title=dict(font=dict(family="SF Pro Display, -apple-system, Helvetica Neue, Arial, sans-serif", size=14, color="#1d1d1f"), x=0.5),
                        margin=dict(t=48, b=10, l=10, r=10), height=290,
                        paper_bgcolor="white", plot_bgcolor="white",
                        font=dict(family="SF Pro Text, -apple-system, Helvetica Neue, Arial, sans-serif"),
                        legend=dict(font=dict(family="SF Pro Text, -apple-system, Helvetica Neue, Arial, sans-serif", size=10),
                                    orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
                        xaxis=dict(gridcolor="#ececf0"),
                        yaxis=dict(gridcolor="#ececf0"),
                    )
                    st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})
        else:
            # Fallback: native Streamlit charts
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Risk Distribution**")
                st.bar_chart({"Critical": crit_n, "Warning": warn_n, "Stable": stab_n})
            with col_b:
                if "Department" in res.columns:
                    st.markdown("**Avg Risk by Department**")
                    st.bar_chart(res.groupby("Department")["Risk_Score"].mean())

        st.markdown("---")

        # ── Critical Alerts Panel ─────────────────────────────
        if crit_n > 0:
            st.markdown("<h3 style='margin-bottom:0.75rem;'>Critical Risk Alerts</h3>", unsafe_allow_html=True)
            top_critical = res[res["Status"] == "Critical"].nlargest(min(5, crit_n), "Risk_Score")
            alert_cols   = st.columns(len(top_critical))
            for col, (_, emp) in zip(alert_cols, top_critical.iterrows()):
                emp_id = emp.get("Employee_ID", "—")
                dept   = emp.get("Department", "—")
                score  = emp["Risk_Score"]
                sent   = emp.get("Sentiment", "—")
                with col:
                    st.markdown(f"""
                    <div style="background:#faf0ee;border-radius:16px;padding:1.1rem 0.85rem;
                         border:1px solid #ecc7c0;text-align:center;">
                      <p style="margin:0;font-family:'JetBrains Mono',monospace;font-size:0.62rem;color:#a1a1a6;letter-spacing:0.08em;text-transform:uppercase;">{dept}</p>
                      <p style="margin:0.3rem 0;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;font-weight:600;
                           color:#1d1d1f;font-size:0.88rem;">{emp_id}</p>
                      <p style="margin:0;font-size:1.85rem;font-weight:300;color:#c0392b;
                           font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;line-height:1;letter-spacing:-1px;">{score:.0f}%</p>
                      <p style="margin:0.35rem 0 0;font-family:'JetBrains Mono',monospace;font-size:0.6rem;color:#c0392b;
                           font-weight:700;letter-spacing:0.06em;">CRITICAL · {sent}</p>
                    </div>
                    """, unsafe_allow_html=True)
            st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)

        # ── Filter + Table ────────────────────────────────────
        st.markdown("<h3 style='margin-bottom:0.75rem;'>Employee Ledger</h3>", unsafe_allow_html=True)

        search = st.text_input(
            "Search ledger", key="ledger_search", label_visibility="collapsed",
            placeholder="Search by Employee ID, department, or any value…",
        )

        f1, f2, f3, f4, f5 = st.columns([1.3, 1.2, 1.05, 1.0, 0.95])
        with f1:
            status_filter = st.multiselect(
                "Status", ["Critical", "Warning", "Stable"],
                default=["Critical", "Warning", "Stable"],
                label_visibility="collapsed", placeholder="Filter by status",
            )
        with f2:
            dept_options = sorted(res["Department"].dropna().unique()) if "Department" in res.columns else []
            dept_filter  = st.multiselect("Dept", dept_options, label_visibility="collapsed",
                                           placeholder="All departments")
        with f3:
            sort_options = [c for c in ["Risk_Score", "Age", "Work_Hours_Per_Week"] if c in res.columns]
            sort_by = st.selectbox("Sort by", sort_options, label_visibility="collapsed")
        with f4:
            sent_filter = st.selectbox("Sentiment", ["All", "POSITIVE", "NEGATIVE"],
                                        label_visibility="collapsed")
        with f5:
            sort_dir = st.selectbox("Order", ["High → Low", "Low → High"],
                                     label_visibility="collapsed")

        mask = res["Status"].isin(status_filter or ["Critical", "Warning", "Stable"])
        if dept_filter:
            mask &= res["Department"].isin(dept_filter)
        if sent_filter != "All":
            mask &= res["Sentiment"] == sent_filter
        if search and search.strip():
            q = search.strip().lower()
            mask &= res.astype(str).apply(
                lambda row: q in " ".join(row.values).lower(), axis=1)
        filtered = res[mask].sort_values(sort_by, ascending=(sort_dir == "Low → High"))

        disp_cols = ["Employee_ID", "Department", "Age", "Work_Hours_Per_Week",
                     "Risk_Score", "Tabular_Prob", "Sentiment", "Status"]
        disp_cols = [c for c in disp_cols if c in filtered.columns]

        st.caption(f"Showing {len(filtered):,} of {total:,} employees")
        st.dataframe(
            filtered[disp_cols], use_container_width=True, height=420, hide_index=True,
            column_config={
                "Employee_ID":         st.column_config.TextColumn("Employee", pinned=True),
                "Department":          st.column_config.TextColumn("Department"),
                "Age":                 st.column_config.NumberColumn("Age", width="small"),
                "Work_Hours_Per_Week": st.column_config.NumberColumn("Hrs / Wk", width="small",
                                                                     help="Reported working hours per week"),
                "Risk_Score":          st.column_config.ProgressColumn(
                    "Risk Score", format="%.0f%%", min_value=0, max_value=100,
                    help="Unified burnout risk (tabular model + NLP sentiment)"),
                "Tabular_Prob":        st.column_config.ProgressColumn(
                    "Tabular Model", format="%.0f%%", min_value=0, max_value=100,
                    help="Random-forest probability from survey fields alone"),
                "Sentiment":           st.column_config.TextColumn("Sentiment", width="small"),
                "Status":              st.column_config.TextColumn("Status", width="small"),
            },
        )

        dl1, dl2, dl3, _ = st.columns([1, 1, 1, 2])
        with dl1:
            st.download_button(
                "Download CSV", icon=":material/download:",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name=f"nexahr_{st.session_state.last_file_name or 'report'}.csv",
                mime="text/csv", use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download Excel", icon=":material/table:",
                data=create_excel_report(filtered),
                file_name=f"nexahr_{st.session_state.last_file_name or 'report'}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with dl3:
            st.download_button(
                "Download PDF", icon=":material/picture_as_pdf:",
                data=create_pdf_report(res, st.session_state.last_file_name),
                file_name=f"nexahr_{(st.session_state.last_file_name or 'report').rsplit('.',1)[0]}.pdf",
                mime="application/pdf", use_container_width=True,
                help="One-page management summary of the full analysis run.",
            )


# ═════════════════════════════════════════════════════════════
# VIEW 2 — INDIVIDUAL ANALYSIS (NEW)
# ═════════════════════════════════════════════════════════════
elif nav == "Individual Analysis":

    st.markdown("""
    <div style="margin-bottom:1.1rem;">
      <p style="font-family:'JetBrains Mono',monospace;font-size:0.64rem;font-weight:700;letter-spacing:0.11em;text-transform:uppercase;color:#0071e3;margin:0 0 0.5rem;">Employee Deep-Dive</p>
      <h1>Individual Employee Analysis</h1>
      <p style="color:#6e6e73;margin:0.3rem 0 0;font-size:0.92rem;">
        Drill into a real employee from your dataset, benchmark them against their team, and
        simulate "what-if" changes to see how their risk would respond.
      </p>
    </div>
    """, unsafe_allow_html=True)

    _res = st.session_state.get("results_df")
    _has_data = _res is not None and len(_res) > 0
    _MANUAL  = "Manual / custom profile"
    _DEPTS   = ["Engineering", "Sales", "HR", "Finance", "Marketing", "Operations"]
    _GENDERS = ["Male", "Female", "Non-binary"]
    _REMOTES = ["Hybrid", "On-site", "Full-time Remote"]

    if _has_data and "Employee_ID" in _res.columns:
        _ids = _res["Employee_ID"].astype(str).tolist()
    elif _has_data:
        _ids = [f"Row {i+1}" for i in range(len(_res))]
    else:
        _ids = []
    _options = _ids + [_MANUAL]

    def _emp_row(s):
        if not _has_data:
            return None
        if "Employee_ID" in _res.columns:
            sub = _res[_res["Employee_ID"].astype(str) == s]
            return sub.iloc[0] if len(sub) else None
        try:
            return _res.iloc[_ids.index(s)]
        except (ValueError, IndexError):
            return None

    def _clamp(v, lo, hi, d):
        try:
            v = int(float(v))
        except (TypeError, ValueError):
            return d
        return max(lo, min(hi, v))

    sel_col, reset_col = st.columns([3, 1])
    with sel_col:
        sel = st.selectbox("Select employee", _options, key="ia_select",
                           label_visibility="collapsed",
                           help="Pick an employee from your analysed dataset, or choose manual entry.")
    with reset_col:
        _reset = st.button("Reset to actual", icon=":material/history:", use_container_width=True,
                           disabled=(sel == _MANUAL),
                           help="Discard what-if edits and reload this employee's real values.")
    if not _has_data:
        st.caption("Tip: run an analysis on the **Dashboard** to drill into real employees. "
                   "For now you can build a custom profile manually below.")
    if _reset:
        st.session_state._ia_last_sel = None

    # On selection change (or reset), prefill the form from the chosen employee
    if st.session_state.get("_ia_last_sel") != sel:
        st.session_state._ia_last_sel = sel
        row = _emp_row(sel) if sel != _MANUAL else None
        if row is not None:
            _g = row.get("Gender"); _d = row.get("Department"); _rm = row.get("Remote_Status")
            st.session_state.ia_age    = _clamp(row.get("Age"), 18, 65, 32)
            st.session_state.ia_years  = _clamp(row.get("Years_at_Company"), 0, 40, 3)
            st.session_state.ia_hours  = _clamp(row.get("Work_Hours_Per_Week"), 20, 84, 45)
            st.session_state.ia_gender = _g if _g in _GENDERS else "Male"
            st.session_state.ia_dept   = _d if _d in _DEPTS else "Engineering"
            st.session_state.ia_remote = _rm if _rm in _REMOTES else "Hybrid"
            st.session_state.ia_stress      = _clamp(row.get("Screening_Stress_Level"), 1, 5, 3)
            st.session_state.ia_sleep       = _clamp(row.get("Screening_Sleep_Quality"), 1, 5, 3)
            st.session_state.ia_wlb         = _clamp(row.get("Screening_Work_Life_Balance"), 1, 5, 3)
            st.session_state.ia_anxiety     = _clamp(row.get("Screening_Anxiety_Frequency"), 1, 5, 3)
            st.session_state.ia_overwhelmed = _clamp(row.get("Screening_Overwhelmed_Frequency"), 1, 5, 3)
            _fb = row.get("Feedback_Text", row.get("Feedback", ""))
            st.session_state.ia_feedback = "" if pd.isna(_fb) else str(_fb)
        st.rerun()

    # The employee's stored score is the baseline the what-if simulation compares against
    _row = _emp_row(sel) if sel != _MANUAL else None
    _baseline = (float(_row["Risk_Score"]) if _row is not None and "Risk_Score" in _row
                 and pd.notna(_row["Risk_Score"]) else None)

    form_col, result_col = st.columns([1.5, 1], gap="large")

    with form_col:
        st.markdown(f"#### {'Employee Profile' if sel == _MANUAL else 'Profile — ' + sel}")
        if sel != _MANUAL:
            st.caption("Adjust any field to **simulate a what-if change** · use **Reset to actual** to restore.")

        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            age    = st.number_input("Age", 18, 65, key="ia_age")
            gender = st.selectbox("Gender", _GENDERS, key="ia_gender")
        with r1c2:
            years  = st.number_input("Years at Company", 0, 40, key="ia_years")
            dept   = st.selectbox("Department", _DEPTS, key="ia_dept")
        with r1c3:
            hours  = st.number_input("Work Hours / Week", 20, 84, key="ia_hours")
            remote = st.selectbox("Work Type", _REMOTES, key="ia_remote")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.markdown("#### Screening Scores")
        st.caption("Rate each dimension: **1 = Very Low / Excellent** · **5 = Very High / Poor**")

        sc1, sc2 = st.columns(2)
        with sc1:
            stress      = st.slider("Stress Level",          1, 5, key="ia_stress")
            sleep       = st.slider("Sleep Quality",         1, 5, key="ia_sleep",
                                     help="1 = Poor sleep · 5 = Excellent sleep")
            wlb         = st.slider("Work-Life Balance",     1, 5, key="ia_wlb",
                                     help="1 = Poor balance · 5 = Excellent balance")
        with sc2:
            anxiety     = st.slider("Anxiety Frequency",     1, 5, key="ia_anxiety")
            overwhelmed = st.slider("Overwhelmed Frequency", 1, 5, key="ia_overwhelmed")

        st.markdown("#### Written Feedback")
        feedback = st.text_area(
            "Paste employee comments, interview notes, or survey text:",
            height=110, key="ia_feedback",
            placeholder="e.g. 'I've been struggling lately. The deadlines are unrealistic…'",
        )

    # ── Live multi-modal scoring (drives both the deep-dive and the what-if sim) ──
    result = calculate_risk(
        age, hours, feedback,
        years, stress, sleep, wlb, anxiety, overwhelmed,
        gender, dept, remote,
    )

    with result_col:
        # Gauge + status
        st.markdown(risk_gauge_html(result["Risk_Score"]), unsafe_allow_html=True)
        st.markdown(
            f'<div style="text-align:center;margin-bottom:0.6rem;">'
            f'{status_badge(result["Status"])}</div>',
            unsafe_allow_html=True,
        )

        # What-if delta vs the employee's actual baseline
        if _baseline is not None and abs(result["Risk_Score"] - _baseline) >= 0.1:
            _delta = result["Risk_Score"] - _baseline
            _down  = _delta < 0
            _dcol  = "#1a7f5a" if _down else "#c0392b"
            _arrow = "▼" if _down else "▲"
            st.markdown(
                f'<div style="text-align:center;margin-bottom:0.9rem;font-size:0.82rem;color:#6e6e73;">'
                f'Simulated · actual <strong style="color:#1d1d1f;">{_baseline:.0f}%</strong> → '
                f'<strong style="color:{_dcol};">{result["Risk_Score"]:.0f}%</strong> '
                f'<span style="color:{_dcol};font-weight:700;">{_arrow} {abs(_delta):.0f} pts</span></div>',
                unsafe_allow_html=True,
            )

        # Benchmark vs department & company
        if _has_data:
            _company = _res["Risk_Score"].mean()
            _deptavg = None
            if "Department" in _res.columns:
                _dsub = _res[_res["Department"] == dept]
                _deptavg = _dsub["Risk_Score"].mean() if len(_dsub) else None
            _self_color = ("#c0392b" if result["Status"] == "Critical"
                           else "#b9820a" if result["Status"] == "Warning" else "#1a7f5a")
            # Build the card as ONE markdown string: Streamlit auto-closes unclosed
            # tags per st.markdown call, so a div opened in one call never wraps the next.
            _bench_html = (
                '<div class="nx-card" style="padding:1.2rem 1.25rem 1rem;margin-bottom:0.75rem;">'
                '<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.64rem;font-weight:700;'
                'text-transform:uppercase;letter-spacing:0.08em;color:#a1a1a6;margin:0 0 0.9rem;">Benchmark</p>'
                + mini_bar_html("This profile" if sel == _MANUAL else "This employee",
                                result["Risk_Score"], color=_self_color)
                + (mini_bar_html(f"{dept} average", _deptavg, color="#a1a1a6") if _deptavg is not None else "")
                + mini_bar_html("Company average", _company, color="#a1a1a6")
                + "</div>"
            )
            st.markdown(_bench_html, unsafe_allow_html=True)

        # Score breakdown bars — single markdown string so the card actually wraps them
        sent_color = "#c0392b" if result["Sentiment"] == "NEGATIVE" else "#1a7f5a"
        _breakdown_html = (
            '<div class="nx-card" style="padding:1.2rem 1.25rem 1rem;margin-bottom:0.75rem;">'
            '<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.64rem;font-weight:700;'
            'text-transform:uppercase;letter-spacing:0.08em;color:#a1a1a6;margin:0 0 0.9rem;">Score Breakdown</p>'
            + mini_bar_html("Tabular ML Risk", result["Tabular_Prob"], color="#1d1d1f")
            + mini_bar_html("NLP Confidence", result["Sentiment_Score"], color="#a1a1a6")
            + mini_bar_html("Unified Risk Score", result["Risk_Score"], color=(
                "#c0392b" if result["Status"] == "Critical"
                else "#b9820a" if result["Status"] == "Warning"
                else "#1a7f5a"))
            + f'<p style="font-size:0.82rem;color:#6e6e73;margin:0.25rem 0 0;">'
              f'NLP detected: <strong style="color:{sent_color};">{result["Sentiment"]}</strong> sentiment</p>'
            + "</div>"
        )
        st.markdown(_breakdown_html, unsafe_allow_html=True)

        # ── Explainable risk drivers (why this score?) ──────
        drivers = risk_drivers(hours, years, stress, sleep, wlb, anxiety,
                               overwhelmed, result["Sentiment"], result["Sentiment_Score"])
        _lvl_color = {"High": "#c0392b", "Moderate": "#b9820a", "Low": "#1a7f5a"}
        _good_label = {
            "Stress level": "Low stress", "Anxiety frequency": "Low anxiety",
            "Feeling overwhelmed": "Rarely overwhelmed", "Poor sleep quality": "Healthy sleep",
            "Weak work-life balance": "Good work-life balance", "Long working hours": "Manageable hours",
            "Very short tenure": "Established tenure", "Negative feedback tone": "Positive feedback tone",
        }
        top = [d for d in drivers if d["contrib"] > 0][:4]
        _drivers_html = (
            '<div class="nx-card" style="padding:1.2rem 1.25rem 1rem;margin-bottom:0.75rem;">'
            '<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.64rem;font-weight:700;'
            'text-transform:uppercase;letter-spacing:0.08em;color:#a1a1a6;margin:0 0 0.9rem;">'
            'Top Risk Drivers — why this score?</p>'
        )
        if top:
            _drivers_html += "".join(
                mini_bar_html(f"{d['label']} · {d['detail']}", d["contrib"],
                              color=_lvl_color[d["level"]])
                for d in top)
        else:
            _drivers_html += ('<p style="font-size:0.82rem;color:#6e6e73;margin:0;">'
                              'No elevated risk factors detected.</p>')
        protective = [d for d in reversed(drivers) if d["contrib"] <= 25][:3]
        if protective:
            chips = " ".join(
                f'<span style="display:inline-block;background:#eaf3ef;color:#1a7f5a;border:1px solid #bcd9cc;'
                f'border-radius:99px;padding:2px 10px;font-size:0.72rem;font-weight:600;margin:3px 4px 0 0;">'
                f'✓ {_good_label.get(d["label"], d["label"])}</span>'
                for d in protective)
            _drivers_html += ('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.6rem;font-weight:700;'
                              'text-transform:uppercase;letter-spacing:0.08em;color:#a1a1a6;margin:0.85rem 0 0.2rem;">'
                              f'Protective factors</p>{chips}')
        _drivers_html += "</div>"
        st.markdown(_drivers_html, unsafe_allow_html=True)

        # Recommendation
        if result["Status"] == "Critical":
            st.error(
                "**Immediate Action Required**\n\n"
                "Schedule an urgent 1:1 with HR. Consider referring to an Employee "
                "Assistance Programme (EAP). Conduct an urgent workload audit.",
                icon=":material/emergency:",
            )
        elif result["Status"] == "Warning":
            st.warning(
                "**Monitor Closely**\n\n"
                "Schedule a wellbeing check-in within two weeks. Review workload "
                "distribution and leadership support structures.",
                icon=":material/warning:",
            )
        else:
            st.success(
                "**Stable Profile**\n\n"
                "Employee appears well-supported. Maintain current engagement "
                "cadence with periodic pulse checks.",
                icon=":material/check_circle:",
            )


# ═════════════════════════════════════════════════════════════
# VIEW 3 — AI CO-PILOT
# ═════════════════════════════════════════════════════════════
elif nav == "AI Co-Pilot":

    st.markdown("""
    <div style="margin-bottom:1rem;">
      <p style="font-family:'JetBrains Mono',monospace;font-size:0.64rem;font-weight:700;letter-spacing:0.11em;text-transform:uppercase;color:#0071e3;margin:0 0 0.5rem;">Conversational Analysis</p>
      <h1>HR AI Co-Pilot</h1>
      <p style="color:#6e6e73;margin:0.3rem 0 0;font-size:0.92rem;">
        Powered by <strong>Google Gemini 2.5 Flash</strong> · Conversational workforce risk analysis.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # How-to banner
    st.markdown("""
    <div style="background:#f7f7f9;border:1px solid #e3e3e8;border-left:3px solid #1d1d1f;
         border-radius:0 14px 14px 0;padding:0.9rem 1.2rem;margin-bottom:1rem;">
      <p style="margin:0;font-weight:600;color:#1d1d1f;font-size:0.88rem;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text','Inter','Helvetica Neue',sans-serif;">How to use</p>
      <p style="margin:0.3rem 0 0;color:#6e6e73;font-size:0.85rem;">
        Describe an employee's situation — their <strong>age</strong>, <strong>weekly hours</strong>,
        and any <strong>feedback or concerns</strong>. The AI will calculate a burnout risk score and
        provide structured, evidence-based HR recommendations.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Data-awareness status — the Co-Pilot can query an analysed dataset
    _res = st.session_state.get("results_df")
    if _res is not None and len(_res):
        _n = len(_res)
        _c = int((_res["Status"] == "Critical").sum())
        st.markdown(f"""
        <div style="background:#eaf3ef;border:1px solid #bcd9cc;border-radius:12px;padding:0.7rem 1.1rem;margin-bottom:1rem;">
          <p style="margin:0;color:#1a7f5a;font-size:0.83rem;font-weight:600;">
            ✓ Connected to your analysed workforce data — {_n:,} employees ({_c} critical). Ask e.g.
            <em>"which department is most at risk?"</em> or <em>"summarise the critical employees."</em>
          </p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:#f7f7f9;border:1px solid #e3e3e8;border-radius:12px;padding:0.7rem 1.1rem;margin-bottom:1rem;">
          <p style="margin:0;color:#6e6e73;font-size:0.83rem;">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#a1a1a6" stroke-width="2" stroke-linecap="round" style="vertical-align:-2px;margin-right:2px;"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
            Tip: run an analysis on the <strong>Dashboard</strong> first — the Co-Pilot can then answer
            questions about your actual workforce (departments, critical employees, averages).
          </p>
        </div>""", unsafe_allow_html=True)

    # Quick templates
    st.markdown("<p style=\"font-family:'JetBrains Mono',monospace;font-size:0.64rem;font-weight:700;color:#0071e3;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.5rem;\">Quick Templates</p>", unsafe_allow_html=True)

    TEMPLATES = [
        ("Critical Burnout", ":material/local_fire_department:", 42, 62, "I'm completely burned out. The deadlines are impossible and I haven't slept properly in weeks. I'm close to quitting."),
        ("Healthy Check",    ":material/check_circle:",          29, 38, "Work is going well. Good team balance, my manager is supportive and deadlines are realistic."),
        ("Borderline Case",  ":material/warning:",               44, 54, "Some pressure lately but managing. Would benefit from more leadership communication and clearer priorities."),
        ("New Hire",         ":material/person_add:",            24, 43, "Still finding my feet. The onboarding was a bit overwhelming but I'm excited about the role."),
    ]

    tmpl_cols = st.columns(4)
    for col, (label, icon_t, age_t, hrs_t, fbk_t) in zip(tmpl_cols, TEMPLATES):
        with col:
            if st.button(label, key=f"t_{label}", icon=icon_t, use_container_width=True):
                prompt_t = (
                    f"Analyse this employee: Age {age_t}, working {hrs_t} hours per week. "
                    f'Feedback: "{fbk_t}"'
                )
                st.session_state.messages.append({"role": "user", "content": prompt_t})
                with st.spinner("Analysing…"):
                    try:
                        resp = st.session_state.agent_executor.invoke({"input": prompt_t}, config=_AGENT_CFG)
                        reply = resp["output"]
                    except Exception as e:
                        reply = f"Analysis error: {e}"
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()

    st.markdown("---")

    # Controls row
    ctl1, ctl2, ctl3, _ = st.columns([1, 1, 1, 3])
    with ctl1:
        if st.button("Clear Chat", icon=":material/delete:", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with ctl2:
        if st.session_state.messages:
            transcript = "\n\n".join(
                f"[{m['role'].upper()}]\n{m['content']}"
                for m in st.session_state.messages
            )
            st.download_button(
                "Export Chat", icon=":material/download:",
                data=transcript.encode(), file_name="nexahr_copilot_session.txt",
                mime="text/plain", use_container_width=True,
            )
    with ctl3:
        msg_count = len([m for m in st.session_state.messages if m["role"] == "user"])
        st.markdown(
            f'<p style="font-size:0.8rem;color:#a1a1a6;padding:0.5rem 0;margin:0;">'
            f'{msg_count} message{"s" if msg_count!=1 else ""} sent this session</p>',
            unsafe_allow_html=True,
        )

    # Initialise conversation
    if not st.session_state.messages:
        st.session_state.messages = [{
            "role": "assistant",
            "content": (
                "Hello! I'm your **NexaHR AI Co-Pilot**.\n\n"
                "Describe an employee's situation — their age, weekly hours, and any feedback "
                "or concerns — and I'll provide a detailed burnout risk analysis with actionable recommendations.\n\n"
                "**Tip:** Use the Quick Templates above to get started instantly."
            ),
        }]

    # Chat history
    for msg in st.session_state.messages:
        icon = ":material/smart_toy:" if msg["role"] == "assistant" else ":material/person:"
        with st.chat_message(msg["role"], avatar=icon):
            st.markdown(msg["content"])

    # User input
    if user_input := st.chat_input(
        "Describe an employee case (e.g. 'Sarah, 38, 60 hrs/week, says she's burned out…')"
    ):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            with st.spinner("Analysing employee profile…"):
                try:
                    resp  = st.session_state.agent_executor.invoke({"input": user_input}, config=_AGENT_CFG)
                    reply = resp["output"]
                except Exception as e:
                    reply = f"Analysis error: {e}"
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})


# ─────────────────────────────────────────────────────────────
# PAGE-TRANSITION ANIMATION (must stay the LAST element)
# ─────────────────────────────────────────────────────────────
# Runs after the active view has rendered, so the cascade animates the NEW
# content. Gated on window.__nxNav so it only plays when the view changes
# (not on sliders/reruns), and skipped entirely under prefers-reduced-motion.
components.html(f"""
<script>
(function(){{
  var p = window.parent, d = p.document;
  // Selectboxes are searchable comboboxes by default, so the value text looks
  // editable/deletable. Block text entry at the event level; arrow keys/Enter/
  // Escape/Tab still work for keyboard selection. IMPORTANT: the handlers must
  // live in the PARENT realm (injected <script>) — this iframe is destroyed on
  // every Streamlit rerun and listeners from a dead realm are detached with it.
  if (!p.__nxSelRO) {{
    p.__nxSelRO = true;
    var s = d.createElement('script');
    s.textContent = "(function(){{" +
      "var inSel=function(t){{return t&&t.tagName==='INPUT'&&t.closest&&t.closest('[data-baseweb=\\"select\\"]');}};" +
      "var NAV=['ArrowDown','ArrowUp','Enter','Escape','Tab','Home','End'];" +
      "document.addEventListener('keydown',function(e){{if(inSel(e.target)&&NAV.indexOf(e.key)===-1){{e.preventDefault();e.stopPropagation();}}}},true);" +
      "document.addEventListener('beforeinput',function(e){{if(inSel(e.target)){{e.preventDefault();e.stopPropagation();}}}},true);" +
      "document.addEventListener('paste',function(e){{if(inSel(e.target)){{e.preventDefault();e.stopPropagation();}}}},true);" +
      "}})();";
    d.head.appendChild(s);
  }}
  if (p.__nxNav === "{nav}") return;
  var first = (p.__nxNav === undefined);
  p.__nxNav = "{nav}";
  if (p.matchMedia && p.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  var root = d.querySelector('[data-testid=stMainBlockContainer] [data-testid=stVerticalBlock]');
  var kids = root ? Array.prototype.slice.call(root.children, 0, 10) : [];
  if (kids.length && !first) {{
    kids.forEach(function(el, i){{
      if (!el.animate) return;
      el.animate(
        [{{opacity:0, transform:'translateY(16px)'}}, {{opacity:1, transform:'none'}}],
        {{duration:420, delay:i*45, easing:'cubic-bezier(.16,1,.3,1)', fill:'backwards'}});
    }});
  }} else {{
    var el = d.querySelector('[data-testid=stMainBlockContainer]');
    if (el && el.animate) el.animate(
      [{{opacity:0, transform:'translateY(14px)'}}, {{opacity:1, transform:'none'}}],
      {{duration:440, easing:'cubic-bezier(.16,1,.3,1)'}});
  }}
}})();
</script>
""", height=0)
