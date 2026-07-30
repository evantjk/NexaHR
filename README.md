# NexaHR — AI-Powered Workforce Mental-Health Dashboard

NexaHR is a Streamlit dashboard that empowers HR teams to identify and take action
on mental-health risk employees. It combines a **Random Forest** tabular risk model
with a **fine-tuned DistilBERT** sentiment model (polarity-conditional fusion), an
explainable risk-driver breakdown, a data-aware **AI Co-Pilot** (Gemini 2.5 Flash
via LangChain), and one-click **PDF reporting**.

## Running from a fresh clone

**Prerequisites:** Python 3.9+ and `pip`.

```bash
# 1. Install dependencies
python3 -m pip install -r requirements.txt

# 2. Configure secrets  (copy the template, then add your keys)
cp .env.example .env

# 3. Launch
python3 -m streamlit run chat_app.py --server.port 8533
```

Then open http://localhost:8533. The app loads the trained models from `models/`
at startup (cached via `@st.cache_resource`).

### Keys and login

The app reads two keys from `.env` (copy `.env.example` → `.env` first):

| Variable | What it powers | Where to get it |
|----------|----------------|-----------------|
| `GOOGLE_API_KEY` | Gemini 2.5 Flash AI Co-Pilot | Free at https://aistudio.google.com/app/apikey |
| `FIREBASE_WEB_API_KEY` | Email/password login | Firebase Console → Project settings → Web API Key |

- **To skip login entirely** (quickest way to explore the dashboard), set
  `NEXAHR_DEV_AUTOLOGIN=1` in `.env` — the app opens directly as a dev user, with
  no Firebase needed.
- The dashboard, risk scoring and sentiment analysis all work **without** a Gemini
  key; only the **AI Co-Pilot** chat feature needs `GOOGLE_API_KEY`.

### Sentiment model note

The fine-tuned DistilBERT weights (~255 MB) are **not committed** (GitHub's 100 MB
per-file limit). On first run the app automatically falls back to the off-the-shelf
`distilbert-base-uncased-finetuned-sst-2-english` model from Hugging Face
(downloaded once, ~260 MB — an internet connection is needed the first time).
To use the domain fine-tuned checkpoint instead, regenerate it locally:

```bash
python3 scripts/finetune_sentiment.py   # -> models/nexahr_sentiment_model/
```

## Project structure

```
NexaHR/
├── chat_app.py            # Main Streamlit application (entry point)
├── firebase_auth.py       # Firebase email/password authentication
├── requirements.txt       # Pinned Python dependencies
├── README.md
├── .env.example           # Template for secrets — copy to .env and fill in
├── .env                   # Your real Firebase + Gemini keys — not committed
├── .gitignore
├── .streamlit/            # Streamlit theme/config
│
├── data/                  # Datasets
│   ├── DataDemo.csv               # Synthetic training corpus (200 records)
│   ├── feedback_dataset.csv       # 290 labelled comments for sentiment fine-tuning
│   ├── osmi_survey_raw.csv         # OSMI Mental Health in Tech 2014 (raw)
│   └── nexahr_real_osmi.csv        # OSMI mapped into the NexaHR schema (1,259 records)
│
├── models/                # Trained artifacts (loaded by the app)
│   ├── mental_health_model.pkl     # Random Forest classifier
│   ├── model_columns.pkl           # Feature column order
│   └── nexahr_sentiment_model/     # Fine-tuned DistilBERT sentiment model
│
├── scripts/               # Dev / training / evaluation utilities (not needed at runtime)
│   ├── trainingDemo.py            # Trains the Random Forest model
│   ├── nlp_screener.py            # Standalone sentiment-screening helper
│   ├── make_feedback_dataset.py   # Builds the sentiment fine-tuning corpus
│   ├── finetune_sentiment.py      # Fine-tunes DistilBERT -> models/nexahr_sentiment_model
│   ├── prepare_real_data.py       # Maps OSMI survey -> NexaHR schema
│   ├── patch_data.py              # Data-fix utility for DataDemo.csv
│   ├── eval_chapter4.py           # Full evaluation suite (metrics + figures -> docs/eval_results)
│   ├── osmi_benchmark.py          # In-distribution OSMI classifier comparison
│   ├── generate_dataset_record.py # Generates the Dataset Build Record doc
│   └── generate_docs.py           # Generates the technical documentation doc
│
├── AnimationDemo/         # Standalone splash-page animation demo
│   └── futuristic_splash.html
│
└── docs/                  # Generated figures and metrics
    └── eval_results/              # Metrics JSON + evaluation figures (PNG)
```

## Reproducing the models

```bash
python3 scripts/trainingDemo.py        # -> models/mental_health_model.pkl, models/model_columns.pkl
python3 scripts/finetune_sentiment.py  # -> models/nexahr_sentiment_model/
python3 scripts/eval_chapter4.py       # -> docs/eval_results/ (metrics + figures)
```

All scripts use paths relative to this project root, so run them from the
`NexaHR/` folder.
