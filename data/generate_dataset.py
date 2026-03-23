import numpy as np
import pandas as pd
from sklearn.utils import shuffle

np.random.seed(42)
n = 2000

age = np.random.randint(17, 30, n)
gender = np.random.choice(['Male', 'Female'], n)
family_income = np.random.choice(['Low', 'Medium', 'High'], n, p=[0.35, 0.45, 0.20])
parent_education = np.random.choice(['None', 'Primary', 'Secondary', 'Tertiary'], n, p=[0.1, 0.2, 0.4, 0.3])
attendance_rate = np.clip(np.random.normal(75, 15, n), 0, 100)
gpa = np.clip(np.random.normal(6.5, 1.8, n), 0, 10)
backlogs = np.random.choice([0, 1, 2, 3, 4, 5], n, p=[0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
part_time_job = np.random.choice([0, 1], n, p=[0.65, 0.35])
distance_from_college = np.random.choice(['<10km', '10-50km', '>50km'], n, p=[0.45, 0.35, 0.20])
scholarship = np.random.choice([0, 1], n, p=[0.7, 0.3])
mental_health_score = np.clip(np.random.normal(65, 20, n), 0, 100)
extracurricular = np.random.choice([0, 1], n, p=[0.5, 0.5])
study_hours_per_week = np.clip(np.random.normal(15, 7, n), 0, 60)
previous_failures = np.random.choice([0, 1, 2, 3], n, p=[0.55, 0.25, 0.12, 0.08])
internet_access = np.random.choice([0, 1], n, p=[0.2, 0.8])
first_gen_student = np.random.choice([0, 1], n, p=[0.6, 0.4])
semester = np.random.randint(1, 9, n)
lab_performance = np.clip(np.random.normal(70, 15, n), 0, 100)
assignment_completion = np.clip(np.random.normal(78, 18, n), 0, 100)
peer_support = np.clip(np.random.normal(60, 20, n), 0, 100)

income_score = np.where(family_income == 'Low', 1.0, np.where(family_income == 'Medium', 0.0, -1.0))
dist_score = np.where(distance_from_college == '>50km', 1.0, np.where(distance_from_college == '10-50km', 0.0, -0.5))

dropout_score = (
    - 0.05 * attendance_rate
    - 0.40 * gpa
    + 0.50 * backlogs
    + 0.80 * previous_failures
    + 0.60 * income_score
    + 0.40 * part_time_job
    - 0.50 * scholarship
    - 0.03 * study_hours_per_week
    + 0.40 * dist_score
    - 0.02 * mental_health_score
    - 0.02 * peer_support
    - 0.02 * assignment_completion
    + 0.01 * age
    + np.random.normal(0, 0.8, n)
)
dropout_prob = 1 / (1 + np.exp(-dropout_score))
dropout = (dropout_prob > 0.5).astype(int)

df = pd.DataFrame({
    'age': age, 'gender': gender, 'family_income': family_income,
    'parent_education': parent_education, 'attendance_rate': attendance_rate.round(1),
    'gpa': gpa.round(2), 'backlogs': backlogs, 'part_time_job': part_time_job,
    'distance_from_college': distance_from_college, 'scholarship': scholarship,
    'mental_health_score': mental_health_score.round(1), 'extracurricular': extracurricular,
    'study_hours_per_week': study_hours_per_week.round(1), 'previous_failures': previous_failures,
    'internet_access': internet_access, 'first_gen_student': first_gen_student,
    'semester': semester, 'lab_performance': lab_performance.round(1),
    'assignment_completion': assignment_completion.round(1), 'peer_support': peer_support.round(1),
    'dropout': dropout
})

df = shuffle(df, random_state=42).reset_index(drop=True)
df.to_csv('/home/claude/student_dropout_prediction/data/student_data.csv', index=False)
print(f"Dataset: {len(df)} rows | Dropout rate: {df['dropout'].mean()*100:.1f}%")
print(df['dropout'].value_counts())
