from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_prepared_data(
    data_dir="tcs_dataset/data",
    years=(2021, 2022, 2023, 2024, 2025, 2026),
    min_hws=3,
    max_duration_hr=168,
    deadline_quantile=0.95,
):
    """Build one clean, pre-exam student row per (course_run_id, actor_id)."""
    data_dir = Path(data_dir)
    events_list, grades_list = [], []

    for y in years:
        ev = pd.read_parquet(data_dir / str(y) / "events.parquet")
        ev = ev[ev["actor_id"].fillna("").str.startswith("S")].copy()
        ev["year"] = y
        events_list.append(ev)

        gr = pd.read_csv(data_dir / str(y) / "grades.csv")
        gr["year"] = y
        grades_list.append(gr)

    events = pd.concat(events_list, ignore_index=True)
    grades = pd.concat(grades_list, ignore_index=True)
    course_runs = pd.read_csv(data_dir / "course_runs.csv")

    # Auto-detect timestamp column
    time_col = [c for c in events.columns if any(k in c.lower() for k in ["time", "date", "ts"])][0]
    events[time_col] = pd.to_datetime(events[time_col])

    # Strictly filter to Homework assignments 1-12 (no exams, midterms, or practice)
    is_hw = events["event_context"].str.match(r"^Quiz: Homework assignment \d+", na=False)
    hw_events = events[is_hw].copy()

    # Pair first start -> last submit per homework attempt
    starts = (
        hw_events[hw_events["event_name"] == "Quiz attempt started"]
        .groupby(["course_run_id", "year", "actor_id", "event_context"])[time_col]
        .min()
        .rename("start_time")
    )
    submits = (
        hw_events[hw_events["event_name"] == "Quiz attempt submitted"]
        .groupby(["course_run_id", "year", "actor_id", "event_context"])[time_col]
        .max()
        .rename("submit_time")
    )

    paired = pd.concat([starts, submits], axis=1).dropna().reset_index()
    paired["duration_hr"] = (paired["submit_time"] - paired["start_time"]).dt.total_seconds() / 3600.0
    paired = paired[(paired["duration_hr"] > 0) & (paired["duration_hr"] <= max_duration_hr)].copy()

    # Estimate deadline per (course_run, homework) via quantile
    deadlines = (
        paired.groupby(["course_run_id", "event_context"])["submit_time"]
        .quantile(deadline_quantile)
        .rename("est_deadline")
    )
    paired = paired.merge(deadlines, on=["course_run_id", "event_context"], how="left")
    paired["hrs_before_dl"] = (paired["est_deadline"] - paired["submit_time"]).dt.total_seconds() / 3600.0

    # Aggregate to student level
    student_activity = (
        paired.groupby(["course_run_id", "year", "actor_id"])
        .agg(
            n_hws_submitted=("duration_hr", "count"),
            median_hw_duration=("duration_hr", "median"),
            median_hrs_before_dl=("hrs_before_dl", "median"),
        )
        .reset_index()
    )
    student_activity = student_activity[student_activity["n_hws_submitted"] >= min_hws]

    # Combine _est and _eng grade columns
    grades["final_exam_1"] = grades["final_exam_attempt_1_est"].combine_first(
        grades["final_exam_attempt_1_eng"]
    )
    hw_cols = []
    for i in range(1, 13):
        col_est, col_eng = f"homework_{i:02d}_est", f"homework_{i:02d}_eng"
        if col_est in grades.columns and col_eng in grades.columns:
            combined = f"hw_{i:02d}"
            grades[combined] = grades[col_est].combine_first(grades[col_eng])
            hw_cols.append(combined)
    grades["hw_mean"] = grades[hw_cols].mean(axis=1)

    prepared = (
        student_activity
        .merge(grades[["course_run_id", "actor_id", "hw_mean", "final_exam_1"]], on=["course_run_id", "actor_id"], how="inner")
        .merge(course_runs[["course_run_id", "delivery_mode"]], on="course_run_id", how="left")
        .dropna(subset=["final_exam_1"])
        .sort_values(["year", "actor_id"])
        .reset_index(drop=True)
    )
    return prepared


def evaluate_temporal_models(
    df,
    num_features,
    cat_features=("delivery_mode",),
    target="final_exam_1",
    train_max_year=2024,
    label="",
):
    """Train on years <= train_max_year, evaluate on years > train_max_year."""
    num_features = list(num_features)
    cat_features = list(cat_features)
    features = num_features + cat_features

    train_df = df[df["year"] <= train_max_year].copy()
    test_df = df[df["year"] > train_max_year].copy()
    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    def make_prep(scale=False):
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))
        return ColumnTransformer([
            ("num", Pipeline(num_steps), num_features),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_features),
        ])

    models = {
        "Baseline (Train Mean)": None,
        "Ridge Regression": Pipeline([("prep", make_prep(scale=True)), ("model", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline([
            ("prep", make_prep(scale=False)),
            ("model", RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42, n_jobs=-1)),
        ]),
    }

    rows = []
    for name, pipe in models.items():
        if pipe is None:
            preds = np.repeat(y_train.mean(), len(y_test))
        else:
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)

        rows.append({
            "Feature Set": label,
            "Model": name,
            "MAE": mean_absolute_error(y_test, preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
            "R2": r2_score(y_test, preds),
            "Mean Bias (Actual - Pred)": (y_test - preds).mean(),
        })

    return pd.DataFrame(rows).round(3)