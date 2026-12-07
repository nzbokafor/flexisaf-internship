"""
Generate a SYNTHETIC student dataset for the At-Risk Learner Prediction capstone.

No real learner data is used. The feature set is modelled on the kinds of
signals a learning management system records (attendance, quiz scores,
assignment submission, platform activity), similar in spirit to the public
Open University Learning Analytics Dataset (OULAD). Some realistic data-quality
problems are injected on purpose so the cleaning stage has real work to do.

Usage:  python src/generate_synthetic_data.py
Output: data/raw_students.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED, N = 42, 1500
rng = np.random.default_rng(SEED)
ROOT = Path(__file__).resolve().parent.parent

programmes = rng.choice(["Science", "Arts", "Commercial"], N, p=[0.45, 0.25, 0.30])
level = rng.choice(["SS1", "SS2", "SS3"], N)
engagement = rng.normal(0, 1, N)                       # hidden "motivation" factor

attendance = np.clip(82 + 9 * engagement + rng.normal(0, 7, N), 30, 100)
quiz = np.clip(62 + 11 * engagement + rng.normal(0, 10, N), 5, 100)
assign = np.clip(80 + 12 * engagement + rng.normal(0, 10, N), 0, 100)
logins = np.clip(np.round(5 + 2 * engagement + rng.normal(0, 1.8, N)), 0, 20)
late = np.clip(np.round(2 - 1.2 * engagement + rng.normal(0, 1.3, N)), 0, 12)
prior = np.clip(np.round(2.9 + 0.55 * engagement + rng.normal(0, 0.45, N), 2), 0, 5)
study = np.clip(np.round(8 + 3 * engagement + rng.normal(0, 3, N), 1), 0, 30)
device = rng.binomial(1, np.clip(0.75 + 0.08 * engagement, 0, 1))
distance = np.round(np.clip(rng.gamma(2.2, 3.0, N), 0.2, 45), 1)

# outcome: failed / dropped the term (the "at-risk" label we want to predict early)
z = (-2.9 - 0.07 * (attendance - 82) - 0.06 * (quiz - 62) - 0.035 * (assign - 80)
     - 0.18 * (logins - 5) + 0.22 * late - 0.9 * (prior - 2.9) - 0.45 * (1 - device)
     + 0.03 * distance + rng.normal(0, 0.6, N))
at_risk = rng.binomial(1, 1 / (1 + np.exp(-z)))

df = pd.DataFrame({
    "student_id": [f"STU{100000 + i}" for i in range(N)],
    "programme": programmes, "class_level": level,
    "attendance_rate": attendance.round(1), "avg_quiz_score": quiz.round(1),
    "assignments_submitted_pct": assign.round(1), "lms_logins_per_week": logins,
    "late_submissions": late, "prior_term_gpa": prior, "study_hours_per_week": study,
    "has_home_device": device, "distance_to_school_km": distance, "at_risk": at_risk,
})

# ---- inject realistic data-quality problems ----
idx = rng.choice(N, 60, replace=False); df.loc[idx[:30], "avg_quiz_score"] = np.nan
df.loc[idx[30:], "study_hours_per_week"] = np.nan
df.loc[rng.choice(N, 25, replace=False), "attendance_rate"] = np.nan
df.loc[rng.choice(N, 8, replace=False), "attendance_rate"] = 140.0          # impossible (>100%)
df.loc[rng.choice(N, 6, replace=False), "avg_quiz_score"] = -5.0            # impossible (<0)
messy = rng.choice(N, 90, replace=False)
df.loc[messy[:30], "programme"] = df.loc[messy[:30], "programme"].str.lower()
df.loc[messy[30:60], "programme"] = df.loc[messy[30:60], "programme"] + " "
df.loc[messy[60:], "programme"] = df.loc[messy[60:], "programme"].str.upper()
df = pd.concat([df, df.sample(20, random_state=SEED)], ignore_index=True)  # duplicate rows
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

(ROOT / "data").mkdir(exist_ok=True)
df.to_csv(ROOT / "data" / "raw_students.csv", index=False)
print(f"Saved {len(df)} rows to data/raw_students.csv; at-risk rate {df.at_risk.mean():.1%}")
