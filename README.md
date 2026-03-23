# 🎓 Student Dropout Prediction System
### CH2223 · Machine Learning · Vishwakarma Institute of Technology

An end-to-end machine learning web application that predicts student dropout risk using a **proposed Adaptive Weighted Soft Voting Ensemble** of three algorithms.

---

## 🚀 Quick Start (2 Steps)

### Step 1 — Install Dependencies & Train Models

```bash
pip install -r requirements.txt
python train_models.py
```

### Step 2 — Run the App

```bash
python backend/app.py
```

Then open **http://127.0.0.1:5000** in your browser.

---

## 📁 Project Structure

```
student_dropout_prediction/
│
├── backend/
│   └── app.py                  # Flask backend (REST API)
│
├── frontend/
│   ├── templates/
│   │   └── index.html          # Main HTML dashboard
│   └── static/
│       ├── css/style.css       # Styling
│       └── js/main.js          # Charts & interactivity
│
├── data/
│   └── student_data.csv        # Generated after train_models.py
│
├── models/                     # Saved after train_models.py
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   ├── ensemble_config.pkl
│   └── metrics.json
│
├── train_models.py             # Dataset generation + model training
├── requirements.txt
├── run.sh                      # One-shot setup & run (Linux/Mac)
└── README.md
```

---

## ⚗️ Proposed Algorithm: Adaptive Weighted Soft Voting Ensemble

Three base classifiers are trained independently:
- **Logistic Regression** — linear, interpretable baseline
- **Random Forest** — captures non-linear interactions, provides feature importance
- **XGBoost** — boosted trees, handles complex patterns

Each model is assigned an **adaptive weight** proportional to its ROC-AUC score:

```
w_i = AUC_i / (AUC_LR + AUC_RF + AUC_XGB)

P_final = w_LR × P(LR) + w_RF × P(RF) + w_XGB × P(XGB)
```

This reduces variance while preserving the strengths of each individual model.

---

## 📊 Dataset

- **2,000 synthetic students** with 20 features
- **30% dropout rate** (600 at-risk, 1400 retained)
- Train / Test split: 80% / 20%

### Features
| Category | Features |
|---|---|
| Personal | Age, Gender, Family Income, Parent Education, Distance |
| Academic | GPA, Attendance, Backlogs, Previous Failures, Study Hours, Lab, Assignments |
| Support | Scholarship, Mental Health, Peer Support, Internet, Extracurricular |
| Other | Semester, Part-time Job, First-gen Student |

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serve dashboard UI |
| GET | `/api/metrics` | Model comparison metrics |
| POST | `/api/predict` | Predict dropout for a student |
| GET | `/api/dataset_stats` | EDA data for analytics charts |

---

## 📈 Model Performance (typical)

| Algorithm | Accuracy | F1-Score | AUC-ROC |
|---|---|---|---|
| Logistic Regression | ~87% | ~77% | ~93% |
| Random Forest | ~83% | ~66% | ~91% |
| XGBoost | ~85% | ~73% | ~92% |
| **Proposed Ensemble** | **~88%** | **~78%** | **~93%** |

---

## 🎨 Features

- **Dashboard** — overview stats, model comparison bar chart, dropout donut chart
- **Predict** — live prediction form with gauge meter, per-model probabilities, risk factors
- **Models** — confusion matrices, ROC curves, feature importance, metrics table
- **Analytics** — EDA charts: income, semester trends, GPA distribution, backlogs

---

## 🛠 Tech Stack

- **Backend**: Python 3, Flask, scikit-learn, XGBoost, Pandas, NumPy
- **Frontend**: Vanilla HTML/CSS/JS, Chart.js
- **Fonts**: Syne (headings), DM Sans (body), JetBrains Mono (code)
