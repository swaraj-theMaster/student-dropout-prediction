"""
Student Dropout Prediction - Flask Backend
Proposed Algorithm: Adaptive Weighted Soft Voting Ensemble (LR + RF + XGBoost)
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import joblib
import json
import numpy as np
import pandas as pd
import os
import sys

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'frontend', 'templates'),
    static_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'frontend', 'static')
)
CORS(app)

# ─── Auto-train if models missing (e.g. first Render deploy) ──
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE, 'models')

if not os.path.exists(os.path.join(MODELS_DIR, 'logistic_regression.pkl')):
    print("Models not found — training now (first boot)...")
    import subprocess
    subprocess.run([sys.executable, os.path.join(BASE, 'train_models.py')], check=True)
    print("Training complete.")

# ─── Load Models ───────────────────────────────────────────────

lr_model      = joblib.load(os.path.join(MODELS_DIR, 'logistic_regression.pkl'))
rf_model      = joblib.load(os.path.join(MODELS_DIR, 'random_forest.pkl'))
xgb_model     = joblib.load(os.path.join(MODELS_DIR, 'xgboost.pkl'))
scaler        = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
encoders      = joblib.load(os.path.join(MODELS_DIR, 'encoders.pkl'))
ensemble_cfg  = joblib.load(os.path.join(MODELS_DIR, 'ensemble_config.pkl'))

with open(os.path.join(MODELS_DIR, 'metrics.json')) as f:
    METRICS = json.load(f)

FEATURE_COLS = ensemble_cfg['feature_cols']
W_LR  = ensemble_cfg['w_lr']
W_RF  = ensemble_cfg['w_rf']
W_XGB = ensemble_cfg['w_xgb']

# ─── Routes ────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Return model comparison metrics."""
    return jsonify({
        'models': {
            'Logistic Regression': METRICS['logistic_regression'],
            'Random Forest':       METRICS['random_forest'],
            'XGBoost':             METRICS['xgboost'],
            'Proposed Ensemble':   METRICS['proposed_ensemble'],
        },
        'dataset_info': METRICS['dataset_info'],
        'feature_importance': METRICS['feature_importance'],
        'weights': METRICS['weights'],
        'roc_data': METRICS['roc_data']
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict dropout risk for a student."""
    data = request.get_json()

    try:
        # Encode categoricals
        gender_enc  = encoders['gender'].transform([data['gender']])[0]
        income_enc  = encoders['income'].transform([data['family_income']])[0]
        edu_enc     = encoders['edu'].transform([data['parent_education']])[0]
        dist_enc    = encoders['dist'].transform([data['distance_from_college']])[0]

        row = np.array([[
            float(data['age']),
            float(gender_enc),
            float(income_enc),
            float(edu_enc),
            float(data['attendance_rate']),
            float(data['gpa']),
            float(data['backlogs']),
            float(data['part_time_job']),
            float(dist_enc),
            float(data['scholarship']),
            float(data['mental_health_score']),
            float(data['extracurricular']),
            float(data['study_hours_per_week']),
            float(data['previous_failures']),
            float(data['internet_access']),
            float(data['first_gen_student']),
            float(data['semester']),
            float(data['lab_performance']),
            float(data['assignment_completion']),
            float(data['peer_support']),
        ]])

        row_df = pd.DataFrame(row, columns=FEATURE_COLS)

        # Scale for LR
        row_scaled = scaler.transform(row_df)

        # Individual predictions
        lr_prob  = lr_model.predict_proba(row_scaled)[0][1]
        rf_prob  = rf_model.predict_proba(row_df)[0][1]
        xgb_prob = xgb_model.predict_proba(row_df)[0][1]

        # Proposed Ensemble: Adaptive Weighted Soft Voting
        ensemble_prob = W_LR * lr_prob + W_RF * rf_prob + W_XGB * xgb_prob
        prediction = int(ensemble_prob >= 0.5)

        # Risk level
        if ensemble_prob < 0.3:
            risk_level = 'Low'
            risk_color = '#22c55e'
        elif ensemble_prob < 0.6:
            risk_level = 'Medium'
            risk_color = '#f59e0b'
        else:
            risk_level = 'High'
            risk_color = '#ef4444'

        # Contributing factors (top features that increase risk)
        feature_vals = row_df.iloc[0].to_dict()
        fi_scores = METRICS['feature_importance']
        
        factors = []
        if float(data['attendance_rate']) < 60:
            factors.append({'factor': 'Low Attendance', 'impact': 'High'})
        if float(data['gpa']) < 5:
            factors.append({'factor': 'Low GPA', 'impact': 'High'})
        if float(data['backlogs']) >= 2:
            factors.append({'factor': 'Multiple Backlogs', 'impact': 'High'})
        if float(data['previous_failures']) >= 2:
            factors.append({'factor': 'Previous Failures', 'impact': 'High'})
        if data['family_income'] == 'Low' and data['scholarship'] == '0':
            factors.append({'factor': 'Financial Constraint', 'impact': 'Medium'})
        if float(data['mental_health_score']) < 40:
            factors.append({'factor': 'Mental Health Concern', 'impact': 'Medium'})
        if float(data['study_hours_per_week']) < 8:
            factors.append({'factor': 'Low Study Hours', 'impact': 'Medium'})

        return jsonify({
            'prediction': prediction,
            'dropout_probability': round(float(ensemble_prob) * 100, 1),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'individual_probabilities': {
                'logistic_regression': round(float(lr_prob) * 100, 1),
                'random_forest':       round(float(rf_prob) * 100, 1),
                'xgboost':             round(float(xgb_prob) * 100, 1),
                'proposed_ensemble':   round(float(ensemble_prob) * 100, 1),
            },
            'weights': {
                'lr': round(W_LR, 3), 'rf': round(W_RF, 3), 'xgb': round(W_XGB, 3)
            },
            'contributing_factors': factors[:4],
            'recommendation': get_recommendation(risk_level, factors)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


def get_recommendation(risk_level, factors):
    if risk_level == 'Low':
        return "Student is on track. Continue monitoring academic performance and engagement."
    elif risk_level == 'Medium':
        recs = ["Schedule a counseling session", "Enroll in tutoring program"]
        if any(f['factor'] == 'Financial Constraint' for f in factors):
            recs.append("Apply for additional scholarships")
        if any(f['factor'] == 'Mental Health Concern' for f in factors):
            recs.append("Refer to student wellness center")
        return ". ".join(recs) + "."
    else:
        return ("Immediate intervention required. Assign a dedicated faculty mentor, "
                "review financial aid options, and schedule weekly check-ins with the student.")


@app.route('/api/dataset_stats', methods=['GET'])
def dataset_stats():
    """Return dataset-level statistics for visualization."""
    df = pd.read_csv(os.path.join(BASE, 'data', 'student_data.csv'))
    
    # Dropout by family income
    income_stats = df.groupby('family_income')['dropout'].agg(['sum', 'count']).reset_index()
    income_stats['rate'] = (income_stats['sum'] / income_stats['count'] * 100).round(1)

    # Dropout by semester
    sem_stats = df.groupby('semester')['dropout'].agg(['sum', 'count']).reset_index()
    sem_stats['rate'] = (sem_stats['sum'] / sem_stats['count'] * 100).round(1)

    # GPA distribution
    dropout_gpa = df[df['dropout'] == 1]['gpa'].tolist()
    no_dropout_gpa = df[df['dropout'] == 0]['gpa'].tolist()

    # Attendance distribution
    dropout_att = df[df['dropout'] == 1]['attendance_rate'].tolist()
    no_dropout_att = df[df['dropout'] == 0]['attendance_rate'].tolist()

    # Backlogs
    backlog_stats = df.groupby('backlogs')['dropout'].mean().reset_index()
    backlog_stats['dropout'] = (backlog_stats['dropout'] * 100).round(1)

    return jsonify({
        'income_stats': income_stats.to_dict(orient='records'),
        'semester_stats': sem_stats.to_dict(orient='records'),
        'dropout_gpa': dropout_gpa[:200],
        'no_dropout_gpa': no_dropout_gpa[:200],
        'dropout_att': dropout_att[:200],
        'no_dropout_att': no_dropout_att[:200],
        'backlog_stats': backlog_stats.to_dict(orient='records'),
        'total_students': len(df),
        'dropout_count': int(df['dropout'].sum()),
        'safe_count': int((df['dropout'] == 0).sum()),
    })


@app.route('/api/students', methods=['GET'])
def get_students():
    """Return paginated, filterable student list."""
    df = pd.read_csv(os.path.join(BASE, 'data', 'student_data.csv'))

    # Add student ID
    df.insert(0, 'id', range(1, len(df) + 1))

    # Query params
    page      = int(request.args.get('page', 1))
    per_page  = int(request.args.get('per_page', 20))
    search    = request.args.get('search', '').strip().lower()
    dropout_f = request.args.get('dropout', '')       # '0', '1', or ''
    income_f  = request.args.get('income', '')
    gender_f  = request.args.get('gender', '')
    sort_by   = request.args.get('sort_by', 'id')
    sort_dir  = request.args.get('sort_dir', 'asc')

    # Filters
    if dropout_f in ('0', '1'):
        df = df[df['dropout'] == int(dropout_f)]
    if income_f:
        df = df[df['family_income'] == income_f]
    if gender_f:
        df = df[df['gender'] == gender_f]
    if search:
        df = df[
            df['gender'].str.lower().str.contains(search) |
            df['family_income'].str.lower().str.contains(search) |
            df['parent_education'].str.lower().str.contains(search) |
            df['distance_from_college'].str.lower().str.contains(search) |
            df['id'].astype(str).str.contains(search)
        ]

    # Sort
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=(sort_dir == 'asc'))

    total = len(df)
    total_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    page_df = df.iloc[start:start + per_page]

    # Fill NaN so JSON never contains NaN/Infinity
    num_cols = page_df.select_dtypes(include='number').columns
    str_cols = page_df.select_dtypes(include='object').columns
    page_df = page_df.copy()
    page_df[num_cols] = page_df[num_cols].fillna(0)
    page_df[str_cols] = page_df[str_cols].fillna('')

    # Convert numpy scalars -> native Python
    records = []
    for row in page_df.to_dict(orient='records'):
        clean_row = {}
        for k, v in row.items():
            if hasattr(v, 'item'):        # numpy scalar
                v = v.item()
            clean_row[k] = v
        records.append(clean_row)

    return jsonify({
        'students':    records,
        'total':       int(total),
        'page':        int(page),
        'per_page':    int(per_page),
        'total_pages': int(total_pages)
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
