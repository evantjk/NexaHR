"""Run once to produce NexaHR_Documentation.docx"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

doc = Document()

# ── Page margins ────────────────────────────────────────────────────────────
for section in doc.sections:
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(3)
    section.right_margin  = Cm(3)

# ── Helper functions ─────────────────────────────────────────────────────────
def heading(text, level=1):
    p = doc.add_heading(text, level=level)
    run = p.runs[0] if p.runs else p.add_run(text)
    if level == 1:
        run.font.color.rgb = RGBColor(0x1e, 0x29, 0x3b)
        run.font.size = Pt(18)
    elif level == 2:
        run.font.color.rgb = RGBColor(0x63, 0x66, 0xf1)
        run.font.size = Pt(14)
    else:
        run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        run.font.size = Pt(12)
    return p

def para(text, bold_parts=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    parts = text if isinstance(text, list) else (bold_parts or None)
    if parts:
        for chunk, is_bold in parts:
            run = p.add_run(chunk)
            run.bold = is_bold
            run.font.size = Pt(11)
    else:
        run = p.add_run(text)
        run.font.size = Pt(11)
    return p

def bullet(text, indent=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Inches(0.25 * (indent + 1))
    run = p.add_run(text)
    run.font.size = Pt(11)
    return p

def code_block(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent  = Inches(0.4)
    p.paragraph_format.space_after  = Pt(4)
    p.paragraph_format.space_before = Pt(4)
    run = p.add_run(text)
    run.font.name = "Courier New"
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor(0x4f, 0x46, 0xe5)
    # light grey shading
    rPr = run._r.get_or_add_rPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F1F5F9")
    rPr.append(shd)
    return p

def divider():
    doc.add_paragraph("─" * 72)

# ════════════════════════════════════════════════════════════════════════════
# COVER
# ════════════════════════════════════════════════════════════════════════════
title_p = doc.add_paragraph()
title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
title_run = title_p.add_run("NexaHR | Workforce Intelligence")
title_run.bold = True
title_run.font.size = Pt(26)
title_run.font.color.rgb = RGBColor(0x1e, 0x29, 0x3b)

sub_p = doc.add_paragraph()
sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub_run = sub_p.add_run("Technical Documentation — AI Models, Risk Scoring & Firebase Integration")
sub_run.font.size = Pt(13)
sub_run.font.color.rgb = RGBColor(0x63, 0x66, 0xf1)
sub_run.bold = True

doc.add_paragraph()
meta = doc.add_paragraph()
meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
meta.add_run("Capstone 2 Project  ·  Prepared for: Evan Teong  ·  Version 1.0").font.size = Pt(10)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# TABLE OF CONTENTS (manual)
# ════════════════════════════════════════════════════════════════════════════
heading("Table of Contents", 1)
toc_items = [
    "1.  Project Overview",
    "2.  System Architecture",
    "3.  Training Data — DataDemo.csv",
    "4.  The Tabular ML Model (Random Forest)",
    "5.  The NLP Model (DistilBERT Sentiment)",
    "6.  Unified Risk Score — How the % is Calculated",
    "7.  Risk Status Thresholds",
    "8.  Firebase Authentication — How It Is Connected",
    "9.  Google Gemini AI Co-Pilot (LangChain Agent)",
    "10. Dashboard Charts Explained",
    "11. Glossary",
]
for item in toc_items:
    bullet(item)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 1. PROJECT OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
heading("1. Project Overview", 1)
para("NexaHR Workforce Intelligence is a Capstone 2 AI system built to help HR professionals "
     "identify employees at risk of burnout and mental health deterioration. It combines "
     "classical Machine Learning, NLP deep learning, and a conversational AI chatbot powered "
     "by Google Gemini.")

para("The application is built with Streamlit and runs locally on your machine. "
     "User authentication is handled through Google Firebase. "
     "All AI inference happens in real time when you click Analyse Employee or Run Workforce Analysis.")

heading("Key capabilities", 3)
bullet("Batch analysis: upload a CSV of 200+ employees and get a risk score for every row in seconds.")
bullet("Individual analysis: manually enter one employee's profile and receive an instant deep-dive assessment.")
bullet("AI Co-Pilot: conversational HR advisor powered by Google Gemini 2.5 Flash.")
bullet("Visual dashboard: donut chart, department bar chart, scatter plot, and a filterable employee ledger.")
bullet("Excel/CSV export: download colour-coded reports for stakeholder presentations.")

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 2. SYSTEM ARCHITECTURE
# ════════════════════════════════════════════════════════════════════════════
heading("2. System Architecture", 1)
para("The following files make up the project:")

rows = [
    ("trainingDemo.py",   "Trains the Random Forest model on DataDemo.csv and saves the .pkl files."),
    ("chat_app.py",       "Main Streamlit app — authentication, dashboard, individual analysis, AI Co-Pilot."),
    ("firebase_auth.py",  "Firebase REST helper — sign in, sign up, password reset via HTTP."),
    ("app.py",            "Simpler/earlier Streamlit prototype (not the main app)."),
    ("nlp_screener.py",   "Standalone DistilBERT test script."),
    ("patch_data.py",     "Utility to patch/clean DataDemo.csv."),
    ("DataDemo.csv",      "Training dataset — 200 synthetic employees with HR survey responses."),
    ("mental_health_model.pkl", "Serialised trained Random Forest classifier."),
    ("model_columns.pkl", "Serialised list of feature column names used during training."),
    (".env",              "API keys: GOOGLE_API_KEY, FIREBASE_WEB_API_KEY."),
]
table = doc.add_table(rows=1 + len(rows), cols=2)
table.style = "Light Shading Accent 1"
hdr = table.rows[0].cells
hdr[0].text = "File"
hdr[1].text = "Purpose"
for i, (f, d) in enumerate(rows, 1):
    table.rows[i].cells[0].text = f
    table.rows[i].cells[1].text = d

doc.add_paragraph()
heading("Data flow (simplified)", 3)
bullet("User uploads CSV  →  each row passes through calculate_risk()  →  results stored in session state.")
bullet("calculate_risk() calls the Random Forest model for a tabular probability score.")
bullet("calculate_risk() also calls DistilBERT on the Feedback_Text column for sentiment.")
bullet("Both scores are fused into one Unified Risk Score (%).")
bullet("The Gemini Agent also calls calculate_risk() internally via a LangChain tool when you chat with it.")

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 3. TRAINING DATA
# ════════════════════════════════════════════════════════════════════════════
heading("3. Training Data — DataDemo.csv", 1)
para("DataDemo.csv contains 200 rows, one per synthetic employee. "
     "Each row has the following columns:")

cols = [
    ("Employee_ID",                  "Unique identifier, e.g. EMP_001. Dropped before training."),
    ("Age",                          "Employee age (integer, 18–65)."),
    ("Years_at_Company",             "Tenure in years."),
    ("Work_Hours_Per_Week",          "Average weekly working hours."),
    ("Screening_Stress_Level",       "Self-reported stress, scale 1 (low) to 5 (high)."),
    ("Screening_Sleep_Quality",      "Self-reported sleep quality, scale 1 (poor) to 5 (excellent)."),
    ("Screening_Work_Life_Balance",  "Self-reported work-life balance, scale 1 (poor) to 5 (excellent)."),
    ("Screening_Anxiety_Frequency",  "How often anxiety is felt, scale 1 (rarely) to 5 (constantly)."),
    ("Screening_Overwhelmed_Frequency","How often the employee feels overwhelmed, scale 1–5."),
    ("Gender",                       "Male / Female / Non-binary. One-hot encoded for the model."),
    ("Department",                   "Engineering, Sales, HR, Finance, Marketing, Operations."),
    ("Remote_Status",                "On-site / Hybrid / Full-time Remote."),
    ("Feedback_Text",                "Free-text survey comments. Used by the NLP model only."),
    ("Requires_Intervention",        "Target label: 1 = employee needs HR intervention, 0 = stable."),
]
table2 = doc.add_table(rows=1 + len(cols), cols=2)
table2.style = "Light Shading Accent 1"
table2.rows[0].cells[0].text = "Column"
table2.rows[0].cells[1].text = "Description"
for i, (c, d) in enumerate(cols, 1):
    table2.rows[i].cells[0].text = c
    table2.rows[i].cells[1].text = d

doc.add_paragraph()
para([("Important: ", True),
      ("Employee_ID and Requires_Intervention are stripped before the model sees the data. "
       "All categorical text columns (Gender, Department, Remote_Status) are converted to "
       "binary 0/1 columns via one-hot encoding.", False)])

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 4. RANDOM FOREST MODEL
# ════════════════════════════════════════════════════════════════════════════
heading("4. The Tabular ML Model — Random Forest Classifier", 1)

heading("4.1  What is a Random Forest?", 2)
para("A Random Forest is an ensemble machine learning algorithm. It builds many individual "
     "decision trees (100 trees in this project), each trained on a random subset of the data "
     "and a random subset of the features. At prediction time, every tree independently votes, "
     "and the final output is the majority vote (for classification) or average probability.")

para("Think of it like asking 100 different HR consultants to review the same employee file "
     "independently and then averaging their assessments — the combined answer is more reliable "
     "than any single consultant's opinion.")

heading("4.2  Training process (trainingDemo.py)", 2)
bullet("Step 1 — Load DataDemo.csv.")
bullet("Step 2 — Drop Employee_ID and separate the target column (Requires_Intervention).")
bullet("Step 3 — One-hot encode categorical columns (Gender, Department, Remote_Status).")
bullet("Step 4 — Split 80% training / 20% test using train_test_split (random_state=42).")
bullet("Step 5 — Train RandomForestClassifier(n_estimators=100, random_state=42).")
bullet("Step 6 — Evaluate on the test set (accuracy + classification report).")
bullet("Step 7 — Save the trained model as mental_health_model.pkl and the column list as model_columns.pkl.")

heading("4.3  What the model outputs", 2)
para("When you pass an employee's details to the model, it outputs a probability between 0 and 1 "
     "via predict_proba(). This is the model's confidence that the employee Requires_Intervention.")
para([("Example: ", True), ("predict_proba returns [0.35, 0.65] → the model says there is a 65% chance "
      "this employee needs intervention. This value is what is called the ", False),
     ("Tabular_Prob", True), (" in the app.", False)])

heading("4.4  Why Random Forest was chosen", 2)
bullet("Works well on small-to-medium tabular datasets (200 rows is small, but sufficient for a demo).")
bullet("Handles mixed features (numbers + one-hot categories) without scaling.")
bullet("Resistant to overfitting compared to a single decision tree.")
bullet("Fast to train and predict.")
bullet("Provides feature importance scores to explain which HR factors matter most.")

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 5. DISTILBERT NLP MODEL
# ════════════════════════════════════════════════════════════════════════════
heading("5. The NLP Model — DistilBERT Sentiment Analysis", 1)

heading("5.1  What is DistilBERT?", 2)
para("DistilBERT is a smaller, faster version of BERT (Bidirectional Encoder Representations "
     "from Transformers), developed by Hugging Face. It is a deep learning language model trained "
     "on massive amounts of text. The version used here — distilbert-base-uncased-finetuned-sst-2-english "
     "— has been fine-tuned specifically for binary sentiment classification (POSITIVE vs NEGATIVE) "
     "on the SST-2 movie review dataset.")

heading("5.2  How it is used in NexaHR", 2)
para("The model reads the Feedback_Text column (or the written feedback in Individual Analysis) "
     "and classifies the employee's written comments as either POSITIVE or NEGATIVE, along with "
     "a confidence score (0–100%).")
para("For example:")
bullet('Input: "I am completely burned out and cannot keep up with deadlines."')
bullet("Output: NEGATIVE, 98% confidence")
bullet('Input: "Great team, supportive manager, I enjoy coming to work."')
bullet("Output: POSITIVE, 97% confidence")

para("If no feedback text is provided, the model defaults to POSITIVE with 50% confidence "
     "(neutral — no penalty applied).")

heading("5.3  Why this model?", 2)
bullet("Pre-trained — no custom training needed on your own data.")
bullet("Runs locally — no API call required, no cost per inference.")
bullet("Fast enough to process 200 employees in under 10 seconds on CPU.")
bullet("High accuracy on English sentiment tasks.")

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 6. UNIFIED RISK SCORE
# ════════════════════════════════════════════════════════════════════════════
heading("6. Unified Risk Score — How the % is Calculated", 1)

para("The final Risk Score % shown in the app is a fusion of both models. "
     "The exact formula depends on whether the NLP model detected negative sentiment:")

heading("6.1  Formula — When sentiment is NEGATIVE", 2)
code_block("Unified Score = (Tabular_Prob × 0.40) + (NLP_Confidence × 0.60)")
para("When the employee's own words show distress, the NLP model is trusted more heavily (60% weight). "
     "The textual evidence of burnout is a strong signal.")

heading("6.2  Formula — When sentiment is POSITIVE", 2)
code_block("Unified Score = (Tabular_Prob × 0.50) + ((1 - NLP_Confidence) × 0.50)")
para("When the feedback is positive, the NLP confidence is inverted — high confidence in positivity "
     "reduces the risk score. Both models share equal weight.")

heading("6.3  Worked example", 2)
para("Employee: Age 42, 62 hrs/week, stress 5/5, feedback: 'I am burned out, close to quitting.'")
bullet("Random Forest → Tabular_Prob = 0.72 (72%)")
bullet("DistilBERT → NEGATIVE, 98% confidence (0.98)")
bullet("Formula (NEGATIVE path): (0.72 × 0.40) + (0.98 × 0.60) = 0.288 + 0.588 = 0.876")
code_block("Risk Score = round(0.876 × 100, 1) = 87.6%  →  Status: CRITICAL")

heading("6.4  Why fusion?", 2)
para("Neither model alone is sufficient:")
bullet("The tabular model knows about hours, stress scores, age — structured data. "
       "It cannot read the meaning of words.")
bullet("The NLP model understands language but knows nothing about how many hours someone works.")
bullet("Fusing both gives a more complete picture of the employee's situation.")

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 7. RISK THRESHOLDS
# ════════════════════════════════════════════════════════════════════════════
heading("7. Risk Status Thresholds", 1)
para("After the Unified Risk Score is calculated, it is classified into one of three statuses:")

tbl3 = doc.add_table(rows=4, cols=3)
tbl3.style = "Light Shading Accent 1"
headers = ["Status", "Default Threshold", "Meaning"]
for i, h in enumerate(headers):
    tbl3.rows[0].cells[i].text = h
data3 = [
    ("🔴 Critical", "≥ 60%",  "Immediate HR action required. Schedule urgent 1-on-1, consider EAP referral."),
    ("🟡 Warning",  "≥ 40%",  "Monitor closely. Schedule a wellbeing check-in within two weeks."),
    ("🟢 Stable",   "< 40%",  "Employee appears well. Maintain normal engagement cadence."),
]
for i, (s, t, m) in enumerate(data3, 1):
    tbl3.rows[i].cells[0].text = s
    tbl3.rows[i].cells[1].text = t
    tbl3.rows[i].cells[2].text = m

doc.add_paragraph()
para([("Note: ", True),
      ("Thresholds are adjustable in the sidebar under ⚙️ Risk Thresholds. "
       "You can lower the Critical threshold to catch more borderline cases, or raise it "
       "to reduce false positives depending on your organisation's policy.", False)])

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 8. FIREBASE AUTHENTICATION
# ════════════════════════════════════════════════════════════════════════════
heading("8. Firebase Authentication — How It Is Connected", 1)

heading("8.1  What is Firebase?", 2)
para("Firebase is Google's cloud platform. NexaHR uses only one Firebase service: "
     "Firebase Authentication — a secure user account system that handles email/password "
     "sign-up, sign-in, and password reset.")

heading("8.2  How it is implemented in this project", 2)
para("The project does NOT use the Firebase Admin SDK or any server-side SDK. "
     "Instead, firebase_auth.py makes direct HTTP POST requests to Firebase's "
     "Identity Toolkit REST API using the Python requests library.")

para("The three endpoints used:")
tbl4 = doc.add_table(rows=4, cols=3)
tbl4.style = "Light Shading Accent 1"
tbl4.rows[0].cells[0].text = "Function"
tbl4.rows[0].cells[1].text = "Firebase Endpoint"
tbl4.rows[0].cells[2].text = "What it does"
fb_rows = [
    ("sign_up(email, password)",          ":signUp",              "Creates a new Firebase user account. Returns idToken + localId."),
    ("sign_in(email, password)",          ":signInWithPassword",  "Validates credentials. Returns idToken + localId on success."),
    ("send_password_reset(email)",        ":sendOobCode",         "Sends a password reset email via Firebase to the user's inbox."),
]
for i, (fn, ep, desc) in enumerate(fb_rows, 1):
    tbl4.rows[i].cells[0].text = fn
    tbl4.rows[i].cells[1].text = ep
    tbl4.rows[i].cells[2].text = desc

doc.add_paragraph()
heading("8.3  The API key", 2)
para("All three calls require FIREBASE_WEB_API_KEY, stored in your .env file. "
     "This is the Web API Key from your Firebase project settings "
     "(Firebase Console → Project Settings → General). It is NOT a private key — "
     "it is the same key that is embedded in any Firebase web app.")

heading("8.4  Session flow inside Streamlit", 2)
bullet("On successful sign_in(), Firebase returns an idToken (a JWT) and localId (UID).")
bullet("These are stored in Streamlit's st.session_state (logged_in, id_token, user_uid, username).")
bullet("Session state persists only while the browser tab is open. Refreshing the page resets it.")
bullet("Clicking Sign Out clears all session_state keys and reruns the app back to the login screen.")

heading("8.5  What Firebase does NOT do in this project", 2)
bullet("There is no Firestore database — employee data is never sent to Firebase.")
bullet("There is no Firebase Storage — all files stay local.")
bullet("There is no server. NexaHR runs entirely on your laptop.")
bullet("The idToken is stored in session_state but never used to call any protected backend.")

code_block(
    "# Simplified flow in chat_app.py (login)\n"
    "user = sign_in(email, password)          # HTTP POST to Firebase REST API\n"
    "st.session_state.logged_in = True\n"
    "st.session_state.id_token  = user['idToken']\n"
    "st.session_state.username  = user['email']\n"
    "st.rerun()                                # Refresh app into authenticated view"
)

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 9. GEMINI AI CO-PILOT
# ════════════════════════════════════════════════════════════════════════════
heading("9. Google Gemini AI Co-Pilot — LangChain Agent", 1)

heading("9.1  Architecture", 2)
para("The AI Co-Pilot is a LangChain ReAct agent backed by Google Gemini 2.5 Flash. "
     "It has access to two tools:")
bullet("calculate_burnout_risk_tool — calls the same calculate_risk() function used in the dashboard, "
       "returning the tabular score, NLP sentiment, and unified risk % as a string.")
bullet("codex_code_generation_tool — calls OpenAI Codex (code-davinci-002) to generate code snippets "
       "(requires OPENAI_API_KEY in .env).")

heading("9.2  How a Co-Pilot conversation works", 2)
bullet("You type an employee description in the chat box.")
bullet("Gemini reads the system prompt and decides whether to call calculate_burnout_risk_tool.")
bullet("The tool runs the ML + NLP inference locally and returns scores.")
bullet("Gemini reads those scores and writes a structured response: Risk Headline, Score Breakdown, "
       "Evidence Reasoning, and HR Recommendations.")
bullet("The full conversation is kept in ConversationBufferMemory so Gemini remembers prior exchanges.")

heading("9.3  System prompt", 2)
para("The agent is told to always: (1) produce a risk assessment headline, (2) show score breakdown, "
     "(3) give evidence-based reasoning, (4) give concrete HR recommendations. "
     "It is instructed to be professional, concise, and empathetic.")

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 10. DASHBOARD CHARTS
# ════════════════════════════════════════════════════════════════════════════
heading("10. Dashboard Charts Explained", 1)

heading("10.1  KPI Metric Cards (top row)", 2)
tbl5 = doc.add_table(rows=6, cols=2)
tbl5.style = "Light Shading Accent 1"
tbl5.rows[0].cells[0].text = "Card"
tbl5.rows[0].cells[1].text = "What it shows"
kpi_rows = [
    ("👥 Total Analysed",      "Number of rows processed from the uploaded CSV."),
    ("🔴 Critical Risk",       "Count of employees with Risk Score ≥ Critical threshold (default 60%). "
                                "The delta below shows that count as a % of the total workforce."),
    ("🟡 At Warning",          "Count of employees in the Warning band (40–59%). Delta is %."),
    ("📊 Avg Risk Score",      "Mean of all Risk Score values. Gives a single number for overall workforce health."),
    ("💬 Negative Sentiment",  "Count of employees whose Feedback_Text was classified as NEGATIVE by DistilBERT. "
                                "Employees with no feedback are excluded from this count."),
]
for i, (c, d) in enumerate(kpi_rows, 1):
    tbl5.rows[i].cells[0].text = c
    tbl5.rows[i].cells[1].text = d

doc.add_paragraph()
heading("10.2  Risk Distribution Donut Chart", 2)
para("A Plotly donut chart showing the proportion of employees in each status band. "
     "The centre number shows the total headcount. Segments are coloured red (Critical), "
     "amber (Warning), green (Stable).")

heading("10.3  Avg Risk by Department Bar Chart", 2)
para("Groups all employees by Department and calculates the mean Risk Score for each group. "
     "The colour scale goes green (low risk) → amber → red (high risk) using the Warning threshold "
     "as the midpoint. This helps HR identify which departments need the most attention.")

heading("10.4  Work Hours vs Risk Score Scatter Plot", 2)
para("Each dot is one employee. The X-axis is Work_Hours_Per_Week, Y-axis is Risk Score (%). "
     "Dots are coloured by Status. You can hover to see Department, Age, and Sentiment. "
     "This chart reveals whether overwork is correlated with high risk in your dataset.")

heading("10.5  Employee Ledger Table", 2)
para("A filterable, sortable data table showing all scored employees. "
     "You can filter by Status, Department, Sentiment, and sort by Risk_Score, Age, or Hours. "
     "From here you can also download the filtered view as CSV or colour-coded Excel.")

doc.add_page_break()

# ════════════════════════════════════════════════════════════════════════════
# 11. GLOSSARY
# ════════════════════════════════════════════════════════════════════════════
heading("11. Glossary", 1)

glossary = [
    ("Random Forest",        "An ensemble ML algorithm that trains many decision trees and averages their predictions."),
    ("DistilBERT",           "A compact transformer-based NLP model by Hugging Face, fine-tuned for sentiment analysis."),
    ("Tabular_Prob",         "The raw probability (0–100%) output by the Random Forest that an employee needs intervention."),
    ("NLP Confidence",       "DistilBERT's confidence score (0–100%) in its sentiment label (POSITIVE or NEGATIVE)."),
    ("Unified Risk Score",   "The final % shown on gauges and in the ledger. A weighted fusion of Tabular_Prob and NLP Confidence."),
    ("Requires_Intervention","The training label column. 1 = employee was flagged in the synthetic dataset, 0 = stable."),
    ("One-hot encoding",     "Converting a categorical column (e.g. Gender: Male/Female) into separate binary columns (0 or 1)."),
    ("idToken",              "A JSON Web Token (JWT) returned by Firebase after login. Proves the user is authenticated."),
    ("Firebase REST API",    "Firebase's HTTP endpoints for authentication operations, accessed without any SDK."),
    ("LangChain Agent",      "A reasoning loop where an LLM (Gemini) can decide to call tools and incorporate their output."),
    ("ConversationBufferMemory", "LangChain memory that stores the full chat history in RAM for the current session."),
    ("SST-2",                "Stanford Sentiment Treebank v2 — the dataset DistilBERT was fine-tuned on."),
    ("EAP",                  "Employee Assistance Programme — confidential workplace counselling service."),
    ("session_state",        "Streamlit's mechanism to store variables that persist across reruns of the script."),
]
tbl6 = doc.add_table(rows=1 + len(glossary), cols=2)
tbl6.style = "Light Shading Accent 1"
tbl6.rows[0].cells[0].text = "Term"
tbl6.rows[0].cells[1].text = "Definition"
for i, (t, d) in enumerate(glossary, 1):
    tbl6.rows[i].cells[0].text = t
    tbl6.rows[i].cells[1].text = d

# ════════════════════════════════════════════════════════════════════════════
# FOOTER
# ════════════════════════════════════════════════════════════════════════════
doc.add_page_break()
footer_p = doc.add_paragraph()
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer_p.add_run("© 2025 NexaHR · Capstone 2 Project · AI-Powered Workforce Intelligence").font.size = Pt(9)

# ── Save ────────────────────────────────────────────────────────────────────
out = "/Users/evan/Documents/CP2/NexaHR/docs/NexaHR_Documentation.docx"
doc.save(out)
print(f"Saved: {out}")
