"""
In-distribution classifier benchmark on the OSMI 2014 dataset.
Target = treatment-seeking (Yes/No). Same stratified split for all models.
Runs twice: (A) with work_interfere, (B) without it (known near-proxy leak check).
"""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

RAW = "data/osmi_survey_raw.csv"

def clean_gender(g):
    g = str(g).strip().lower()
    if g.startswith("m") or g in {"male","man","cis male","mail","malr","make","msle","mal","maile","cis man"}:
        return "Male"
    if g.startswith("f") or "woman" in g or g in {"female","cis female","femake","femail"}:
        return "Female"
    return "Other"

def load():
    df = pd.read_csv(RAW)
    y = (df["treatment"].astype(str).str.strip().str.lower() == "yes").astype(int)
    # Age cleaning: keep plausible working ages, else median
    age = pd.to_numeric(df["Age"], errors="coerce")
    age = age.where((age >= 18) & (age <= 72))
    age = age.fillna(age.median())
    g = df["Gender"].apply(clean_gender)
    drop = ["Timestamp","Country","state","comments","treatment","Age","Gender"]
    X = df.drop(columns=[c for c in drop if c in df.columns]).copy()
    X["Age"] = age.values
    X["Gender"] = g.values
    # fill categorical NaNs (work_interfere / self_employed carry meaningful NaN)
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = X[c].fillna("NotApplicable")
    return X, y

def encode(X):
    cat = [c for c in X.columns if X[c].dtype == object]
    return pd.get_dummies(X, columns=cat, drop_first=True)

def models():
    return {
        "Logistic Regression": Pipeline([("s", StandardScaler()),
                                         ("m", LogisticRegression(max_iter=2000, random_state=42))]),
        "Naive Bayes":         Pipeline([("s", StandardScaler()), ("m", GaussianNB())]),
        "SVM (RBF)":           Pipeline([("s", StandardScaler()),
                                         ("m", SVC(probability=True, random_state=42))]),
        "Random Forest (NexaHR)": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
    }

def run(tag, X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\n===== {tag} =====  train={len(ytr)} test={len(yte)}  features={X.shape[1]}")
    print(f"{'Classifier':<24}{'Acc':>7}{'Prec':>7}{'Rec':>7}{'F1':>7}{'AUC':>7}")
    for name, mdl in models().items():
        mdl.fit(Xtr, ytr)
        pred = mdl.predict(Xte)
        proba = mdl.predict_proba(Xte)[:, 1]
        print(f"{name:<24}"
              f"{accuracy_score(yte,pred)*100:>6.1f}"
              f"{precision_score(yte,pred)*100:>7.1f}"
              f"{recall_score(yte,pred)*100:>7.1f}"
              f"{f1_score(yte,pred)*100:>7.1f}"
              f"{roc_auc_score(yte,proba):>7.3f}")

if __name__ == "__main__":
    X, y = load()
    print("target balance:", y.value_counts().to_dict())
    run("A: WITH work_interfere", encode(X), y)
    run("B: WITHOUT work_interfere", encode(X.drop(columns=["work_interfere"])), y)
