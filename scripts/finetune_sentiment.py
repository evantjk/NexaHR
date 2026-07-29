"""
Fine-tune DistilBERT on the NexaHR employee-feedback dataset, then benchmark the
fine-tuned model against the original off-the-shelf SST-2 model on the SAME
held-out test set (before/after numbers for the report).

Run:  python3 finetune_sentiment.py

Outputs:
  ./nexahr_sentiment_model/   -> fine-tuned model + tokenizer (drop-in for the app)
"""
import os, csv, random, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_scheduler, pipeline)
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

BASE_CKPT  = "distilbert-base-uncased"                       # to fine-tune from
SST2_CKPT  = "distilbert-base-uncased-finetuned-sst-2-english"  # current app model (baseline)
OUT_DIR    = "models/nexahr_sentiment_model"
EPOCHS     = 4
BATCH      = 16
LR         = 3e-5
MAXLEN     = 128

# id 0 -> NEGATIVE (distress), id 1 -> POSITIVE (stable)  [matches app downstream]
ID2LABEL = {0: "NEGATIVE", 1: "POSITIVE"}
LABEL2ID = {"NEGATIVE": 0, "POSITIVE": 1}

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {device}")

# ── load data ───────────────────────────────────────────────────────────────
def load_split(name):
    rows = [r for r in csv.DictReader(open("data/feedback_dataset.csv")) if r["split"] == name]
    return [r["text"] for r in rows], [int(r["label"]) for r in rows]

train_texts, train_labels = load_split("train")
test_texts,  test_labels  = load_split("test")
print(f"train={len(train_texts)}  test={len(test_texts)}")

tokenizer = AutoTokenizer.from_pretrained(BASE_CKPT)

class FeedbackDS(Dataset):
    def __init__(self, texts, labels):
        self.enc = tokenizer(texts, truncation=True, padding="max_length",
                             max_length=MAXLEN, return_tensors="pt")
        self.labels = torch.tensor(labels)
    def __len__(self):  return len(self.labels)
    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i],
                "attention_mask": self.enc["attention_mask"][i],
                "labels": self.labels[i]}

train_dl = DataLoader(FeedbackDS(train_texts, train_labels), batch_size=BATCH, shuffle=True)

# ── model ────────────────────────────────────────────────────────────────────
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_CKPT, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID).to(device)

optimizer = AdamW(model.parameters(), lr=LR)
steps = EPOCHS * len(train_dl)
scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0,
                          num_training_steps=steps)

# ── train loop ───────────────────────────────────────────────────────────────
print("\nFine-tuning…")
t0 = time.time()
model.train()
for epoch in range(EPOCHS):
    epoch_loss = 0.0
    for batch in train_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        out.loss.backward()
        optimizer.step(); scheduler.step(); optimizer.zero_grad()
        epoch_loss += out.loss.item()
    print(f"  epoch {epoch+1}/{EPOCHS}  avg_loss={epoch_loss/len(train_dl):.4f}")
print(f"Done in {time.time()-t0:.1f}s")

# ── save ─────────────────────────────────────────────────────────────────────
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"Saved fine-tuned model -> ./{OUT_DIR}/")

# ── benchmark: baseline SST-2 vs fine-tuned, on the SAME held-out test set ────
def evaluate(pipe, texts, gold):
    preds = []
    for out in pipe(texts, batch_size=32, truncation=True, max_length=MAXLEN):
        preds.append(LABEL2ID[out["label"].upper()] if out["label"].upper() in LABEL2ID
                     else (1 if out["label"].upper() == "POSITIVE" else 0))
    return accuracy_score(gold, preds), f1_score(gold, preds), preds

print("\n" + "=" * 60)
print("BENCHMARK — held-out test set (n=%d)" % len(test_texts))
print("=" * 60)

base_pipe = pipeline("sentiment-analysis", model=SST2_CKPT, device=-1)
ft_pipe   = pipeline("sentiment-analysis", model=OUT_DIR, tokenizer=OUT_DIR, device=-1)

b_acc, b_f1, b_pred = evaluate(base_pipe, test_texts, test_labels)
f_acc, f_f1, f_pred = evaluate(ft_pipe,   test_texts, test_labels)

print(f"\n  Baseline (SST-2, current app model):  acc={b_acc*100:5.1f}%   F1={b_f1:.3f}")
print(f"  Fine-tuned (NexaHR domain model):     acc={f_acc*100:5.1f}%   F1={f_f1:.3f}")
print(f"  Improvement:                          acc +{(f_acc-b_acc)*100:.1f} pts   F1 +{f_f1-b_f1:.3f}")

# show a few cases the baseline got wrong but the fine-tuned model fixed
print("\n  Cases the baseline missed but fine-tuning fixed:")
shown = 0
for txt, g, bp, fp in zip(test_texts, test_labels, b_pred, f_pred):
    if bp != g and fp == g:
        print(f"    • [{ID2LABEL[g]}] {txt[:80]}")
        shown += 1
        if shown >= 6:
            break
if shown == 0:
    print("    (none in this sample)")
