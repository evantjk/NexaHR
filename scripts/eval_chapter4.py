"""
Chapter 4 evaluation harness for NexaHR.

Computes REAL metrics (not claims) for every component of the system and saves
figures for the report:

  1. Random Forest (tabular)  -> held-out test metrics, 5-fold CV, MDI importance, ROC
  2. DistilBERT sentiment     -> off-the-shelf SST-2 baseline vs domain fine-tuned
  3. Multimodal fusion        -> end-to-end alignment with ground-truth labels (DataDemo)
  4. Real-world validation    -> OSMI 2014 (1,259 real respondents), risk vs treatment

Outputs: ./eval_results/metrics.json  +  PNG figures.
Run:  python3 eval_chapter4.py
"""
import os, json, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, roc_curve)
from transformers import pipeline

OUT = "docs/eval_results"
os.makedirs(OUT, exist_ok=True)
NAVY, GREY, RED, AMBER, GREEN = "#0B1120", "#6B7280", "#f43f5e", "#f59e0b", "#10b981"
R = {}  # results dict

def cm_plot(cm, labels, title, fname, cmap="Blues"):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, color=NAVY)
    thr = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else NAVY, fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}", dpi=150, bbox_inches="tight"); plt.close(fig)

# ════════════════════════════════════════════════════════════════════════════
# 1. RANDOM FOREST — TABULAR MODEL
# ════════════════════════════════════════════════════════════════════════════
print("\n[1] Random Forest evaluation …")
df = pd.read_csv("data/DataDemo.csv")
model = joblib.load("models/mental_health_model.pkl")
model_cols = joblib.load("models/model_columns.pkl")

y = df["Requires_Intervention"]
X_raw = df.drop(columns=[c for c in ["Employee_ID", "Requires_Intervention", "Feedback_Text"] if c in df.columns])
X = pd.get_dummies(X_raw).reindex(columns=model_cols, fill_value=0)

# Reproduce the exact split used at training time (non-stratified, random_state=42)
idx = np.arange(len(df))
tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42)
X_test, y_test = X.iloc[te_idx], y.iloc[te_idx]

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, pred)
rf = {
    "n_test": int(len(y_test)),
    "accuracy": round(accuracy_score(y_test, pred) * 100, 1),
    "precision": round(precision_score(y_test, pred) * 100, 1),
    "recall": round(recall_score(y_test, pred) * 100, 1),
    "f1": round(f1_score(y_test, pred) * 100, 1),
    "auc": round(roc_auc_score(y_test, proba), 3),
    "cm": cm.tolist(),
}
# 5-fold CV on full data for generalisation estimate
fresh = RandomForestClassifier(n_estimators=100, random_state=42)
cv_acc = cross_val_score(fresh, X, y, cv=5, scoring="accuracy")
cv_f1 = cross_val_score(fresh, X, y, cv=5, scoring="f1")
rf["cv_acc_mean"] = round(cv_acc.mean() * 100, 1); rf["cv_acc_std"] = round(cv_acc.std() * 100, 1)
rf["cv_f1_mean"] = round(cv_f1.mean() * 100, 1); rf["cv_f1_std"] = round(cv_f1.std() * 100, 1)
# Feature importance (MDI)
imp = sorted(zip(model_cols, model.feature_importances_), key=lambda t: t[1], reverse=True)
rf["top_features"] = [(n, round(float(v) * 100, 1)) for n, v in imp[:8]]
R["rf"] = rf
print(json.dumps(rf, indent=2))

cm_plot(cm, ["Low Risk", "Intervention"], "Random Forest — Confusion Matrix", "fig_rf_cm.png")

# feature importance bar
names = [n for n, _ in rf["top_features"]][::-1]
vals = [v for _, v in rf["top_features"]][::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.barh(names, vals, color=NAVY)
ax.set_xlabel("Mean Decrease in Impurity (%)"); ax.set_title("Random Forest — Top Risk Drivers", color=NAVY)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for i, v in enumerate(vals): ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_rf_featimp.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ROC
fpr, tpr, _ = roc_curve(y_test, proba)
fig, ax = plt.subplots(figsize=(4.4, 4.0))
ax.plot(fpr, tpr, color=NAVY, lw=2, label=f"RF (AUC = {rf['auc']:.3f})")
ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Random Forest — ROC Curve", color=NAVY); ax.legend(loc="lower right")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_rf_roc.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ════════════════════════════════════════════════════════════════════════════
# 2. DISTILBERT SENTIMENT — BASELINE vs FINE-TUNED
# ════════════════════════════════════════════════════════════════════════════
print("\n[2] Sentiment model evaluation …")
fb = pd.read_csv("data/feedback_dataset.csv")
te = fb[fb["split"] == "test"]
texts, gold = te["text"].tolist(), te["label"].tolist()

def eval_pipe(ckpt, tok=None):
    pipe = pipeline("sentiment-analysis", model=ckpt, tokenizer=tok or ckpt, device=-1)
    preds = []
    for o in pipe(texts, batch_size=16, truncation=True, max_length=128):
        preds.append(1 if o["label"].upper() == "POSITIVE" else 0)
    return preds

base_pred = eval_pipe("distilbert-base-uncased-finetuned-sst-2-english")
ft_pred = eval_pipe("models/nexahr_sentiment_model")

def met(g, p):
    return {"acc": round(accuracy_score(g, p) * 100, 1), "f1": round(f1_score(g, p) * 100, 1),
            "prec": round(precision_score(g, p) * 100, 1), "rec": round(recall_score(g, p) * 100, 1)}

sent = {"n_test": len(gold), "baseline": met(gold, base_pred), "finetuned": met(gold, ft_pred)}
cm_ft = confusion_matrix(gold, ft_pred)
sent["cm_finetuned"] = cm_ft.tolist()
R["sent"] = sent
print(json.dumps(sent, indent=2))

# comparison bar
fig, ax = plt.subplots(figsize=(5.2, 3.6))
metrics = ["acc", "f1", "prec", "rec"]; labels = ["Accuracy", "F1", "Precision", "Recall"]
x = np.arange(len(metrics)); w = 0.38
ax.bar(x - w/2, [sent["baseline"][m] for m in metrics], w, label="Off-the-shelf SST-2", color=GREY)
ax.bar(x + w/2, [sent["finetuned"][m] for m in metrics], w, label="NexaHR fine-tuned", color=NAVY)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("%"); ax.set_ylim(0, 105)
ax.set_title("DistilBERT — Baseline vs Fine-tuned (held-out test)", color=NAVY, fontsize=10)
ax.legend(fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_sent_compare.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ════════════════════════════════════════════════════════════════════════════
# 3. MULTIMODAL FUSION — end-to-end alignment with ground truth (DataDemo)
# ════════════════════════════════════════════════════════════════════════════
print("\n[3] Fusion integration evaluation …")
# Re-create the label-aligned synthetic feedback (same logic/seed as patch_data.py)
distress = [
    "The volume of deliverables combined with tight deadlines has become unmanageable. I am routinely logging back on late at night.",
    "I'm feeling incredibly burned out. The new project timeline is unrealistic, and I feel completely unsupported by leadership right now.",
    "Constant restructuring and shifting goals are causing extreme anxiety across our entire team. Communication is completely broken.",
    "My work-life balance is non-existent. I'm working 50+ hours a week and my sleep quality has tanked due to work stress.",
    "I feel totally overwhelmed every single morning. There is zero room to breathe, and I am close to my breaking point.",
]
healthy = [
    "I am really thriving in this team. The hybrid schedule gives me plenty of space to breathe, and my manager is amazing.",
    "Workloads are well-distributed and manageable. I feel supported by my leadership and enjoy coming to work every day.",
    "Great work-life balance here. Management respects our personal boundaries and boundaries after standard working hours.",
    "The environment is stable, collaborative, and rewarding. I have clear expectations and feel valued for my contributions.",
    "Very happy with my current role. Stress is low, team support is high, and the communication channels are excellent.",
]
np.random.seed(42)
feedback = [np.random.choice(distress) if r == 1 else np.random.choice(healthy) for r in y]

ft_pipe = pipeline("sentiment-analysis", model="models/nexahr_sentiment_model",
                   tokenizer="models/nexahr_sentiment_model", device=-1)

def fuse(p_tab, label, score):
    if label == "NEGATIVE":
        return p_tab * 0.4 + score * 0.6
    return p_tab * 0.5 + (1 - score) * 0.5

# Evaluate on the held-out test rows only (tabular not seen in training)
proba_all = model.predict_proba(X)[:, 1]
nlp_out = ft_pipe([feedback[i][:512] for i in te_idx], batch_size=16, truncation=True, max_length=128)
fused = []
for k, i in enumerate(te_idx):
    o = nlp_out[k]
    fused.append(fuse(proba_all[i], o["label"].upper(), o["score"]))
fused = np.array(fused)

def fusion_at(thr):
    fp = (fused >= thr).astype(int)
    return {"threshold": int(thr * 100),
            "accuracy": round(accuracy_score(y_test, fp) * 100, 1),
            "precision": round(precision_score(y_test, fp, zero_division=0) * 100, 1),
            "recall": round(recall_score(y_test, fp, zero_division=0) * 100, 1),
            "f1": round(f1_score(y_test, fp, zero_division=0) * 100, 1)}

fused_pred = (fused >= 0.60).astype(int)
cm_f = confusion_matrix(y_test, fused_pred)
fusion = {
    "n_test": int(len(y_test)),
    "accuracy": round(accuracy_score(y_test, fused_pred) * 100, 1),
    "precision": round(precision_score(y_test, fused_pred, zero_division=0) * 100, 1),
    "recall": round(recall_score(y_test, fused_pred, zero_division=0) * 100, 1),
    "f1": round(f1_score(y_test, fused_pred, zero_division=0) * 100, 1),
    "auc": round(roc_auc_score(y_test, fused), 3),
    "cm": cm_f.tolist(),
    "sweep": {"critical_60": fusion_at(0.60), "warning_40": fusion_at(0.40), "mid_50": fusion_at(0.50)},
}
R["fusion"] = fusion
print(json.dumps(fusion, indent=2))
cm_plot(cm_f, ["Low Risk", "Intervention"], "Fusion Engine — Confusion Matrix", "fig_fusion_cm.png", cmap="Purples")

# ════════════════════════════════════════════════════════════════════════════
# 4. REAL-WORLD VALIDATION — OSMI 2014
# ════════════════════════════════════════════════════════════════════════════
print("\n[4] Real-world OSMI validation …")
osmi = pd.read_csv("data/nexahr_real_osmi.csv")
raw = pd.read_csv("data/osmi_survey_raw.csv")
treatment = raw["treatment"].reset_index(drop=True)  # Yes/No, aligned by row order

n = len(osmi)
tab = pd.DataFrame({
    "Age": pd.to_numeric(osmi["Age"], errors="coerce").fillna(30).astype(int),
    "Work_Hours_Per_Week": osmi["Work_Hours_Per_Week"],
    "Years_at_Company": osmi["Years_at_Company"],
    "Screening_Stress_Level": osmi["Screening_Stress_Level"],
    "Screening_Sleep_Quality": osmi["Screening_Sleep_Quality"],
    "Screening_Work_Life_Balance": osmi["Screening_Work_Life_Balance"],
    "Screening_Anxiety_Frequency": osmi["Screening_Anxiety_Frequency"],
    "Screening_Overwhelmed_Frequency": osmi["Screening_Overwhelmed_Frequency"],
    "Gender": osmi["Gender"], "Department": osmi["Department"], "Remote_Status": osmi["Remote_Status"],
})
tabX = pd.get_dummies(tab).reindex(columns=model_cols, fill_value=0)
p_tab_osmi = model.predict_proba(tabX)[:, 1]

texts_o = [str(t).strip() for t in osmi["Feedback_Text"].fillna("")]
valid = [(i, t[:512]) for i, t in enumerate(texts_o) if t and t.lower() not in ("nan", "none")]
nlp_res = [{"label": "POSITIVE", "score": 0.5} for _ in range(n)]
if valid:
    outs = ft_pipe([t for _, t in valid], batch_size=32, truncation=True, max_length=128)
    for (i, _), o in zip(valid, outs):
        nlp_res[i] = {"label": o["label"].upper(), "score": o["score"]}

risk = np.array([fuse(p_tab_osmi[i], nlp_res[i]["label"], nlp_res[i]["score"]) * 100 for i in range(n)])
status = np.where(risk >= 60, "Critical", np.where(risk >= 40, "Warning", "Stable"))
treat_bin = (treatment == "Yes").astype(int).values
osmi_res = {
    "n": n,
    "n_comments": len(valid),
    "avg_risk": round(float(risk.mean()), 1),
    "status_counts": {k: int((status == k).sum()) for k in ["Critical", "Warning", "Stable"]},
    "neg_sentiment": int(sum(1 for r in nlp_res if r["label"] == "NEGATIVE")),
    "treatment_balance": {"Yes": int(treat_bin.sum()), "No": int((1 - treat_bin).sum())},
    "auc_vs_treatment": round(roc_auc_score(treat_bin, risk), 3),
    "mean_risk_treatment_yes": round(float(risk[treat_bin == 1].mean()), 1),
    "mean_risk_treatment_no": round(float(risk[treat_bin == 0].mean()), 1),
}
R["osmi"] = osmi_res
print(json.dumps(osmi_res, indent=2))

# risk distribution
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.hist(risk, bins=20, color=NAVY, alpha=0.85)
ax.axvline(40, color=AMBER, ls="--", lw=1.5, label="Warning (40%)")
ax.axvline(60, color=RED, ls="--", lw=1.5, label="Critical (60%)")
ax.set_xlabel("Unified Risk Score (%)"); ax.set_ylabel("Employees")
ax.set_title(f"OSMI Real-World Risk Distribution (n={n})", color=NAVY, fontsize=10); ax.legend(fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_osmi_dist.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# risk by treatment
fig, ax = plt.subplots(figsize=(4.6, 3.6))
data = [risk[treat_bin == 0], risk[treat_bin == 1]]
bp = ax.boxplot(data, labels=["No treatment", "Sought treatment"], patch_artist=True)
for patch, c in zip(bp["boxes"], [GREEN, RED]): patch.set_facecolor(c); patch.set_alpha(0.6)
ax.set_ylabel("Unified Risk Score (%)")
ax.set_title("NexaHR Risk vs Real Treatment-Seeking", color=NAVY, fontsize=10)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_osmi_treatment.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ════════════════════════════════════════════════════════════════════════════
json.dump(R, open(f"{OUT}/metrics.json", "w"), indent=2)
print(f"\n✅ Saved metrics + figures to ./{OUT}/")
