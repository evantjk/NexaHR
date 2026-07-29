"""
Map a REAL public dataset into the NexaHR survey format so it can be tested
through the dashboard.

Source: OSMI "Mental Health in Tech" Survey, 2014 (1,259 real responses from
tech-industry employees). Free-text `comments` give genuine employee feedback
for the NLP model; several structured fields map onto the model's inputs.

This is the standard ML "data preparation" step: real data rarely matches a
model's expected schema, so we clean and map it. Every field below is tagged as
REAL (taken from the survey), DERIVED (computed from a real field), or
DEFAULT (not collected by this survey — disclosed, not hidden).

Mapping directions for the screening scales were validated against the training
data (DataDemo.csv): higher Stress/Sleep-problem/Anxiety/Overwhelmed => higher
risk, while higher Work-Life-Balance => lower risk.

Run:  python3 prepare_real_data.py   ->  nexahr_real_osmi.csv
"""
import pandas as pd
import numpy as np

SRC = "data/osmi_survey_raw.csv"
OUT = "data/nexahr_real_osmi.csv"

df = pd.read_csv(SRC)
n = len(df)

# ── Age (REAL, cleaned) — survey has garbage like -1726 and 99999999999 ──────
age = pd.to_numeric(df["Age"], errors="coerce")
valid = age.between(18, 65)
median_age = int(age[valid].median())
age = age.where(valid, median_age).astype(int)
n_age_fixed = int((~valid).sum())

# ── Gender (REAL, normalised) — 40+ free-text spellings in the raw data ──────
def norm_gender(g):
    s = str(g).strip().lower()
    if s in ("m", "male", "man", "cis male", "male (cis)", "mail", "maile", "make", "msle", "malr", "cis man"):
        return "Male"
    if s in ("f", "female", "woman", "cis female", "female (cis)", "femake", "femail", "cis-female/femme", "woman"):
        return "Female"
    return "Non-binary"
gender = df["Gender"].map(norm_gender)

# ── Remote_Status (REAL) ─────────────────────────────────────────────────────
remote = df["remote_work"].map({"Yes": "Full-time Remote", "No": "On-site"}).fillna("Hybrid")

# ── Screening scales (DERIVED from real `work_interfere`) ─────────────────────
# work_interfere = how often a mental-health condition interferes with work.
# Higher interference -> worse stress / sleep / anxiety / overwhelm, better->worse.
worse = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4}          # higher = worse
better = {"Never": 5, "Rarely": 4, "Sometimes": 3, "Often": 2}          # higher = better
wi = df["work_interfere"]
stress      = wi.map(worse).fillna(3).astype(int)
sleep       = wi.map(worse).fillna(3).astype(int)   # interference -> poorer sleep
overwhelmed = wi.map(worse).fillna(3).astype(int)
anxiety     = wi.map(worse).fillna(3).astype(int)
# NOTE: we deliberately do NOT derive any screening feature from `treatment`.
# `treatment` (did the respondent seek professional help) is held out as the
# INDEPENDENT ground-truth label when validating the risk score on OSMI
# (see eval_chapter4.py -> auc_vs_treatment). Leaking it into a feature would
# inflate that validation metric, so anxiety stays a pure function of the real
# `work_interfere` signal.
wlb         = wi.map(better).fillna(3).astype(int)  # interference -> worse balance

# ── Feedback_Text (REAL free text) ───────────────────────────────────────────
feedback = df["comments"].fillna("").astype(str)
n_comments = int((feedback.str.strip() != "").sum())

# ── Fields the survey did NOT collect (DEFAULT — disclosed) ──────────────────
out = pd.DataFrame({
    "Employee_ID":                     [f"EMP_{i+1:04d}" for i in range(n)],
    "Age":                             age,                 # REAL (cleaned)
    "Gender":                          gender,              # REAL (normalised)
    "Department":                      "Engineering",       # DEFAULT (not in survey)
    "Years_at_Company":                3,                   # DEFAULT (not in survey)
    "Work_Hours_Per_Week":             40,                  # DEFAULT (not in survey)
    "Remote_Status":                   remote,              # REAL
    "Screening_Stress_Level":          stress,              # DERIVED
    "Screening_Sleep_Quality":         sleep,               # DERIVED
    "Screening_Work_Life_Balance":     wlb,                 # DERIVED
    "Screening_Anxiety_Frequency":     anxiety,             # DERIVED
    "Screening_Overwhelmed_Frequency": overwhelmed,         # DERIVED
    "Feedback_Text":                   feedback,            # REAL
})
out.to_csv(OUT, index=False)

# ── Provenance report ────────────────────────────────────────────────────────
print(f"Wrote {OUT}  ({n} real respondents)")
print(f"\nField provenance:")
print(f"  REAL    : Age, Gender, Remote_Status, Feedback_Text")
print(f"  DERIVED : 5 Screening_* scales  <- real 'work_interfere' only (treatment held out as validation label)")
print(f"  DEFAULT : Department, Years_at_Company, Work_Hours_Per_Week  (not collected by survey)")
print(f"\nData cleaning:")
print(f"  Age      : {n_age_fixed} invalid ages replaced with median ({median_age})")
print(f"  Gender   : normalised {df['Gender'].nunique()} raw spellings -> Male / Female / Non-binary")
print(f"  Comments : {n_comments} of {n} rows contain real free-text feedback")
print(f"\nGender mix : {gender.value_counts().to_dict()}")
print(f"Stress mix : {dict(sorted(stress.value_counts().items()))}")
