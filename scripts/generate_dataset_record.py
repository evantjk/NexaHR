"""
Generates 'Dataset_Build_Record.docx' — a record of how the NexaHR
multi-modal dataset was constructed and how the NLP component was validated.

This preserves the work originally captured in two throwaway scripts:
  • patch_data.py    — added the written-feedback column to the dataset
  • nlp_screener.py  — a standalone test of the DistilBERT sentiment model

The source of both scripts is embedded below so this record stays reproducible
even after those scripts are removed from the project.
"""

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = "docs/Dataset_Build_Record.docx"

INK = RGBColor(0x11, 0x18, 0x27)
GREY = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x1D, 0x4E, 0xD8)

# ── Embedded source of the original scripts (kept verbatim) ──────────────────
PATCH_DATA_SRC = r'''import pandas as pd
import numpy as np

# Load your existing file
df = pd.read_csv('data/DataDemo.csv')

# Fictional feedback banks matching their risk profiles
distressed_comments = [
    "The volume of deliverables combined with tight deadlines has become unmanageable. I am routinely logging back on late at night.",
    "I'm feeling incredibly burned out. The new project timeline is unrealistic, and I feel completely unsupported by leadership right now.",
    "Constant restructuring and shifting goals are causing extreme anxiety across our entire team. Communication is completely broken.",
    "My work-life balance is non-existent. I'm working 50+ hours a week and my sleep quality has tanked due to work stress.",
    "I feel totally overwhelmed every single morning. There is zero room to breathe, and I am close to my breaking point."
]

healthy_comments = [
    "I am really thriving in this team. The hybrid schedule gives me plenty of space to breathe, and my manager is amazing.",
    "Workloads are well-distributed and manageable. I feel supported by my leadership and enjoy coming to work every day.",
    "Great work-life balance here. Management respects our personal boundaries and boundaries after standard working hours.",
    "The environment is stable, collaborative, and rewarding. I have clear expectations and feel valued for my contributions.",
    "Very happy with my current role. Stress is low, team support is high, and the communication channels are excellent."
]

# Generate feedback text row-by-row based on their true intervention status
np.random.seed(42)
feedback_column = []

for idx, row in df.iterrows():
    if row['Requires_Intervention'] == 1:
        feedback_column.append(np.random.choice(distressed_comments))
    else:
        feedback_column.append(np.random.choice(healthy_comments))

# Inject the missing text column into your spreadsheet
df['Feedback_Text'] = feedback_column

# Overwrite your old CSV file with the updated multi-modal dataset
df.to_csv('data/DataDemo.csv', index=False)
print("Success! DataDemo.csv has been upgraded with the 'Feedback_Text' column.")
'''

NLP_SCREENER_SRC = r'''import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from transformers import pipeline

# Load a lightweight, pre-trained Deep Learning sentiment model (DistilBERT)
nlp_classifier = pipeline("sentiment-analysis",
                          model="distilbert-base-uncased-finetuned-sst-2-english")

# Raw written feedback samples (instead of numeric survey scores)
employee_feedbacks = [
    "I am really thriving in this team. The hybrid schedule gives me plenty of space to breathe, and my manager is amazing.",
    "I'm feeling incredibly burned out. The new project deadline is unrealistic, and I feel completely unsupported by leadership right now."
]

predictions = nlp_classifier(employee_feedbacks)

for feedback, analysis in zip(employee_feedbacks, predictions):
    # Map POSITIVE -> stable, NEGATIVE -> distress warning flag
    if analysis['label'] == 'NEGATIVE':
        status = "DISTRESS DETECTED (Needs Intervention Support)"
    else:
        status = "STABLE / POSITIVE"
    print(f"Feedback: {feedback}")
    print(f"AI Diagnosis: {status}")
    print(f"Confidence Score: {analysis['score'] * 100:.2f}%")
'''


def heading(text, level=1):
    p = doc.add_heading(text, level=level)
    for r in p.runs:
        r.font.color.rgb = INK
    return p


def body(text, italic=False, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    r.font.italic = italic
    r.font.color.rgb = color or INK
    p.paragraph_format.space_after = Pt(6)
    return p


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    r.font.color.rgb = INK
    return p


def code_block(src):
    for line in src.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0x33, 0x37, 0x3D)


doc = Document()

# ── Title block ──────────────────────────────────────────────────────────────
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.LEFT
tr = t.add_run("NexaHR — Dataset Build Record")
tr.font.size = Pt(22)
tr.font.bold = True
tr.font.color.rgb = INK

s = doc.add_paragraph()
sr = s.add_run("How the multi-modal screening dataset was constructed and validated")
sr.font.size = Pt(11)
sr.font.italic = True
sr.font.color.rgb = GREY

m = doc.add_paragraph()
mr = m.add_run("Capstone 2 · Academic project · Sample data for demonstration only")
mr.font.size = Pt(8.5)
mr.font.color.rgb = GREY
doc.add_paragraph("─" * 72)

# ── 1. Overview ───────────────────────────────────────────────────────────────
heading("1. Overview", 1)
body("The screening dataset is multi-modal: it combines structured survey metrics "
     "with unstructured written employee feedback. This lets the system fuse a "
     "classical machine-learning model with a deep-learning NLP model.")
bullet("Tabular features — survey scores (stress, sleep quality, work-life balance, "
       "anxiety/overwhelmed frequency), work hours, tenure, demographics.")
bullet("Target label — Requires_Intervention (1 = needs support, 0 = low risk).")
bullet("Written feedback — a Feedback_Text column added to mirror each employee's "
       "true risk status (built in Step 2 below).")

# ── 2. Base dataset ────────────────────────────────────────────────────────────
heading("2. Step 1 — Base tabular dataset (DataDemo.csv)", 1)
body("DataDemo.csv began as a structured survey export: one row per employee with "
     "numeric/categorical screening fields and the Requires_Intervention label. "
     "This tabular data is what the Random Forest classifier is trained on "
     "(see trainingDemo.py → mental_health_model.pkl).")

# ── 3. Adding the feedback column ───────────────────────────────────────────────
heading("3. Step 2 — Adding the written-feedback column", 1)
body("To make the dataset multi-modal, a Feedback_Text column was generated. Each "
     "row was assigned a realistic free-text comment drawn from one of two banks, "
     "chosen to match that employee's actual Requires_Intervention flag:")
bullet("Requires_Intervention = 1 → a randomly selected 'distressed' comment "
       "(burnout, unrealistic deadlines, poor work-life balance).")
bullet("Requires_Intervention = 0 → a randomly selected 'healthy' comment "
       "(supported, balanced, thriving).")
body("A fixed random seed (np.random.seed(42)) makes the assignment reproducible. "
     "The script then overwrites DataDemo.csv with the new column. This step has "
     "already been run — the column now exists in the dataset.", italic=True,
     color=GREY)
body("Original script (patch_data.py):", color=ACCENT)
code_block(PATCH_DATA_SRC)

# ── 4. NLP validation ───────────────────────────────────────────────────────────
heading("4. Step 3 — Validating the NLP sentiment model", 1)
body("Before wiring NLP into the app, a standalone test confirmed the deep-learning "
     "sentiment model behaved as expected on written feedback. The model is "
     "DistilBERT (distilbert-base-uncased-finetuned-sst-2-english) — a pre-trained, "
     "off-the-shelf model from Hugging Face. It is used as-is for inference; it was "
     "NOT trained as part of this project.")
bullet("POSITIVE sentiment → mapped to 'Stable / Positive'.")
bullet("NEGATIVE sentiment → mapped to a 'Distress Detected' warning flag.")
bullet("The model's confidence score is reported alongside each judgment.")
body("Original test script (nlp_screener.py):", color=ACCENT)
code_block(NLP_SCREENER_SRC)

# ── 5. How it feeds the live model ──────────────────────────────────────────────
heading("5. How the dataset feeds the live screening", 1)
body("In the running application (chat_app.py), the two signals are fused into a "
     "single unified risk score:")
bullet("Tabular model — a Random Forest classifier trained by you on the survey "
       "features (mental_health_model.pkl).")
bullet("NLP model — the pre-trained DistilBERT sentiment model applied to "
       "Feedback_Text.")
bullet("Fusion — unified_risk = (tabular_probability × 0.4) + (nlp_score × 0.6), "
       "so written distress is weighted heavily in the final judgment.")

# ── Footer ──────────────────────────────────────────────────────────────────────
doc.add_paragraph("─" * 72)
f = doc.add_paragraph()
fr = f.add_run("Generated by generate_dataset_record.py · NexaHR Capstone 2")
fr.font.size = Pt(8)
fr.font.color.rgb = GREY

doc.save(OUT)
print(f"Saved {OUT}")
