# MediScan AI

MediScan AI is a FastAPI clinical screening prototype with:

- symptom-based disease recommendations
- blood report condition and risk analysis
- X-ray image screening with body-part gating
- an integrated diagnosis endpoint that combines available inputs
- a browser UI served from the API root

This project is for educational/demo use only. It is not a medical diagnosis system.

## Project Structure

```text
MediScan-AI/
├── app/
│   ├── data/
│   │   ├── Sddf.csv
│   │   ├── blood_samples_dataset.csv
│   │   ├── dia_t.csv
│   │   └── sym_t.csv
│   ├── static/
│   │   └── index.html
│   ├── __init__.py
│   ├── main.py
│   └── xray_features.py
├── models/
│   ├── condition_model.joblib
│   ├── risk_model.joblib
│   ├── xray_model.joblib
│   └── body-part model artifacts
├── notebooks/
│   └── clinical_model.ipynb
├── screenshots/
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the UI.

## API Checks

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms":["fever","cough"],"top_k":5}'

curl -X POST http://127.0.0.1:8000/analyze-blood-report \
  -H "Content-Type: application/json" \
  -d '{"parameters":{"glucose":150,"cholesterol":250,"hemoglobin":13.5,"wbc":7500,"rbc":5.0,"platelets":250000}}'
```

## Files Kept

- `app/main.py`: FastAPI routes, model loading, prediction logic, integrated diagnosis.
- `app/xray_features.py`: X-ray image preprocessing and feature extraction.
- `app/data/*.csv`: runtime symptom matrices and blood reference/training data used by the API.
- `app/static/index.html`: browser UI for the API.
- `models/*`: trained model artifacts small enough for a normal GitHub push.
- `notebooks/clinical_model.ipynb`: retained project notebook.

## GitHub Note

The removed `bodypart_model.joblib` artifact was over GitHub's regular 100 MB file limit and duplicated the smaller body-part model path preferred by the API.
