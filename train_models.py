"""
train_models.py — Run once to generate dataset and train all models.
Usage: python train_models.py
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve, confusion_matrix)
from xgboost import XGBClassifier
from sklearn.utils import shuffle
import warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.abspath(__file__))

# ── 1. Generate Dataset ──────────────────────────────────────────
print("📊 Generating student dataset...")
np.random.seed(42)
n = 2000

age                  = np.random.randint(17, 30, n)
gender               = np.random.choice(['Male', 'Female'], n)
family_income        = np.random.choice(['Low', 'Medium', 'High'], n, p=[0.35, 0.45, 0.20])
parent_education     = np.random.choice(['None', 'Primary', 'Secondary', 'Tertiary'], n, p=[0.1, 0.2, 0.4, 0.3])
attendance_rate      = np.clip(np.random.normal(75, 15, n), 0, 100)
gpa                  = np.clip(np.random.normal(6.5, 1.8, n), 0, 10)
backlogs             = np.random.choice([0, 1, 2, 3, 4, 5], n, p=[0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
part_time_job        = np.random.choice([0, 1], n, p=[0.65, 0.35])
distance_from_college= np.random.choice(['<10km', '10-50km', '>50km'], n, p=[0.45, 0.35, 0.20])
scholarship          = np.random.choice([0, 1], n, p=[0.7, 0.3])
mental_health_score  = np.clip(np.random.normal(65, 20, n), 0, 100)
extracurricular      = np.random.choice([0, 1], n, p=[0.5, 0.5])
study_hours_per_week = np.clip(np.random.normal(15, 7, n), 0, 60)
previous_failures    = np.random.choice([0, 1, 2, 3], n, p=[0.55, 0.25, 0.12, 0.08])
internet_access      = np.random.choice([0, 1], n, p=[0.2, 0.8])
first_gen_student    = np.random.choice([0, 1], n, p=[0.6, 0.4])
semester             = np.random.randint(1, 9, n)
lab_performance      = np.clip(np.random.normal(70, 15, n), 0, 100)
assignment_completion= np.clip(np.random.normal(78, 18, n), 0, 100)
peer_support         = np.clip(np.random.normal(60, 20, n), 0, 100)

income_num = np.where(family_income == 'Low', 2, np.where(family_income == 'Medium', 1, 0)).astype(float)
dist_num   = np.where(distance_from_college == '>50km', 2, np.where(distance_from_college == '10-50km', 1, 0)).astype(float)

risk = (
    (100 - attendance_rate) * 0.3 +
    (10 - gpa) * 5 +
    backlogs * 8 +
    previous_failures * 12 +
    income_num * 5 +
    part_time_job * 4 +
    (1 - scholarship) * 3 +
    (60 - study_hours_per_week) * 0.2 +
    dist_num * 3 +
    (100 - mental_health_score) * 0.2 +
    first_gen_student * 4 +
    np.random.normal(0, 8, n)
)
dropout = (risk >= np.percentile(risk, 70)).astype(int)

df = pd.DataFrame({
    'age': age, 'gender': gender, 'family_income': family_income,
    'parent_education': parent_education,
    'attendance_rate': attendance_rate.round(1),
    'gpa': gpa.round(2), 'backlogs': backlogs, 'part_time_job': part_time_job,
    'distance_from_college': distance_from_college, 'scholarship': scholarship,
    'mental_health_score': mental_health_score.round(1), 'extracurricular': extracurricular,
    'study_hours_per_week': study_hours_per_week.round(1), 'previous_failures': previous_failures,
    'internet_access': internet_access, 'first_gen_student': first_gen_student,
    'semester': semester, 'lab_performance': lab_performance.round(1),
    'assignment_completion': assignment_completion.round(1),
    'peer_support': peer_support.round(1), 'dropout': dropout
})
df = shuffle(df, random_state=42).reset_index(drop=True)
os.makedirs(os.path.join(BASE, 'data'), exist_ok=True)
df.to_csv(os.path.join(BASE, 'data', 'student_data.csv'), index=False)
print(f"   → {len(df)} students | Dropout rate: {df['dropout'].mean()*100:.1f}%")

# ── 2. Encode & Split ────────────────────────────────────────────
print("🔧 Encoding features...")
le_gender = LabelEncoder()
le_income = LabelEncoder()
le_edu    = LabelEncoder()
le_dist   = LabelEncoder()

df['gender_enc']         = le_gender.fit_transform(df['gender'])
df['family_income_enc']  = le_income.fit_transform(df['family_income'])
df['parent_education_enc']= le_edu.fit_transform(df['parent_education'])
df['distance_enc']       = le_dist.fit_transform(df['distance_from_college'])

FEATURE_COLS = [
    'age', 'gender_enc', 'family_income_enc', 'parent_education_enc',
    'attendance_rate', 'gpa', 'backlogs', 'part_time_job', 'distance_enc',
    'scholarship', 'mental_health_score', 'extracurricular',
    'study_hours_per_week', 'previous_failures', 'internet_access',
    'first_gen_student', 'semester', 'lab_performance',
    'assignment_completion', 'peer_support'
]

X = df[FEATURE_COLS]
y = df['dropout']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 3. Train Models ──────────────────────────────────────────────
print("🤖 Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
lr_prob = lr.predict_proba(X_test_s)[:, 1]

print("🌲 Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=8)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print("⚡ Training XGBoost...")
xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', verbosity=0)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_prob = xgb.predict_proba(X_test)[:, 1]

# ── 4. Proposed Ensemble: Adaptive Weighted Soft Voting ──────────
print("⚗️  Computing Proposed Ensemble (Adaptive Weighted Soft Voting)...")
lr_auc   = roc_auc_score(y_test, lr_prob)
rf_auc   = roc_auc_score(y_test, rf_prob)
xgb_auc  = roc_auc_score(y_test, xgb_prob)
total    = lr_auc + rf_auc + xgb_auc
w_lr, w_rf, w_xgb = lr_auc/total, rf_auc/total, xgb_auc/total

ens_prob = w_lr * lr_prob + w_rf * rf_prob + w_xgb * xgb_prob
ens_pred = (ens_prob >= 0.5).astype(int)

# ── 5. Metrics ───────────────────────────────────────────────────
def get_metrics(yt, yp, ypr):
    return {
        'accuracy':         round(accuracy_score(yt, yp) * 100, 2),
        'precision':        round(precision_score(yt, yp, zero_division=0) * 100, 2),
        'recall':           round(recall_score(yt, yp, zero_division=0) * 100, 2),
        'f1':               round(f1_score(yt, yp, zero_division=0) * 100, 2),
        'auc':              round(roc_auc_score(yt, ypr) * 100, 2),
        'confusion_matrix': confusion_matrix(yt, yp).tolist()
    }

roc_data = {}
for name, prob in [('lr', lr_prob), ('rf', rf_prob), ('xgb', xgb_prob), ('ensemble', ens_prob)]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_data[name] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}

fi = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

metrics = {
    'logistic_regression': get_metrics(y_test, lr_pred, lr_prob),
    'random_forest':       get_metrics(y_test, rf_pred, rf_prob),
    'xgboost':             get_metrics(y_test, xgb_pred, xgb_prob),
    'proposed_ensemble':   get_metrics(y_test, ens_pred, ens_prob),
    'weights':             {'lr': round(w_lr,3), 'rf': round(w_rf,3), 'xgb': round(w_xgb,3)},
    'dataset_info':        {'total': len(df), 'dropout': int(df['dropout'].sum()),
                            'non_dropout': int((df['dropout']==0).sum()),
                            'train_size': len(X_train), 'test_size': len(X_test)},
    'roc_data':            roc_data,
    'feature_importance':  {k: round(float(v),4) for k,v in fi.head(12).items()}
}

# ── 6. Save ──────────────────────────────────────────────────────
print("💾 Saving models...")
os.makedirs(os.path.join(BASE, 'models'), exist_ok=True)
joblib.dump(lr,  os.path.join(BASE, 'models', 'logistic_regression.pkl'))
joblib.dump(rf,  os.path.join(BASE, 'models', 'random_forest.pkl'))
joblib.dump(xgb, os.path.join(BASE, 'models', 'xgboost.pkl'))
joblib.dump(scaler, os.path.join(BASE, 'models', 'scaler.pkl'))
joblib.dump({'gender': le_gender, 'income': le_income, 'edu': le_edu, 'dist': le_dist},
            os.path.join(BASE, 'models', 'encoders.pkl'))
joblib.dump({'w_lr': w_lr, 'w_rf': w_rf, 'w_xgb': w_xgb, 'feature_cols': FEATURE_COLS},
            os.path.join(BASE, 'models', 'ensemble_config.pkl'))
with open(os.path.join(BASE, 'models', 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("\n✅ Training complete!\n")
print(f"{'Algorithm':<25} {'Accuracy':>9} {'F1':>8} {'AUC':>8}")
print("-" * 55)
for name in ['logistic_regression', 'random_forest', 'xgboost', 'proposed_ensemble']:
    m = metrics[name]
    label = name.replace('_', ' ').title()
    print(f"{'★ '+label if 'ensemble' in name else label:<25} {m['accuracy']:>8}% {m['f1']:>7}% {m['auc']:>7}%")
print()
