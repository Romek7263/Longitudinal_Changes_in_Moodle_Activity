from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Domain & data-shape constants
STUDENT_ID_PREFIX = "S"
HW_EVENT_NAMES = ("Quiz attempt started", "Quiz attempt submitted")
HW_CONTEXT_PATTERN = r"^Quiz: Homework assignment \d+"
MAX_HOMEWORKS = 12
SECONDS_PER_HOUR = 3600.0

# Model defaults
RIDGE_ALPHA = 1.0
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH = 6
RANDOM_SEED = 42


def _load_yearly_tables(
    data_dir: Path,
    years: tuple[int, ...],
    time_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and concatenate student events and grades across the given years."""
    event_cols = ["course_run_id", time_col, "actor_id", "event_context", "event_name"]
    events_frames: list[pd.DataFrame] = []
    grades_frames: list[pd.DataFrame] = []

    for year in years:
        year_dir = data_dir / str(year)

        year_events = pd.read_parquet(year_dir / "events.parquet", columns=event_cols)
        student_mask = year_events["actor_id"].fillna("").str.startswith(STUDENT_ID_PREFIX)
        events_frames.append(year_events[student_mask].assign(year=year))

        year_grades = pd.read_csv(year_dir / "grades.csv")
        grades_frames.append(year_grades.assign(year=year))

    return (
        pd.concat(events_frames, ignore_index=True),
        pd.concat(grades_frames, ignore_index=True),
    )


def _summarize_homework_activity(
    events: pd.DataFrame,
    time_col: str,
    min_hws: int,
    max_duration_hr: float,
    deadline_quantile: float,
) -> pd.DataFrame:
    """Compute per-student homework timing and submission consistency metrics."""
    hw_events = events[
        events["event_name"].isin(HW_EVENT_NAMES)
        & events["event_context"].str.match(HW_CONTEXT_PATTERN, na=False)
    ]

    # Pair each student's first start and final submission per assignment
    attempt_keys = ["course_run_id", "year", "actor_id", "event_context"]
    starts = (
        hw_events[hw_events["event_name"] == "Quiz attempt started"]
        .groupby(attempt_keys)[time_col]
        .min()
        .rename("start_time")
    )
    submissions = (
        hw_events[hw_events["event_name"] == "Quiz attempt submitted"]
        .groupby(attempt_keys)[time_col]
        .max()
        .rename("submit_time")
    )

    attempts = pd.concat([starts, submissions], axis=1).dropna().reset_index()
    attempts["duration_hr"] = (
        attempts["submit_time"] - attempts["start_time"]
    ).dt.total_seconds() / SECONDS_PER_HOUR
    attempts = attempts[
        (attempts["duration_hr"] > 0) & (attempts["duration_hr"] <= max_duration_hr)
    ]

    # Approximate assignment deadline using an upper quantile of submission times
    estimated_deadlines = attempts.groupby(["course_run_id", "event_context"])[
        "submit_time"
    ].transform("quantile", deadline_quantile)
    attempts["hours_before_deadline"] = (
        estimated_deadlines - attempts["submit_time"]
    ).dt.total_seconds() / SECONDS_PER_HOUR

    # Roll up to one row per student per course run
    student_summary = attempts.groupby(
        ["course_run_id", "year", "actor_id"], as_index=False
    ).agg(
        n_hws_submitted=("duration_hr", "count"),
        median_hw_duration=("duration_hr", "median"),
        median_hrs_before_dl=("hours_before_deadline", "median"),
    )
    return student_summary[student_summary["n_hws_submitted"] >= min_hws]


def _combine_track_column(df: pd.DataFrame, est_col: str, eng_col: str) -> pd.Series | None:
    """Combine Estonian (_est) and English (_eng) columns if present."""
    has_est = est_col in df.columns
    has_eng = eng_col in df.columns
    if has_est and has_eng:
        return df[est_col].combine_first(df[eng_col])
    if has_est:
        return df[est_col]
    if has_eng:
        return df[eng_col]
    return None


def _clean_grades(grades: pd.DataFrame) -> pd.DataFrame:
    """Merge Estonian (_est) and English (_eng) track columns into unified grade features."""
    cleaned = grades.copy()
    cleaned["final_exam_1"] = _combine_track_column(
        cleaned, "final_exam_attempt_1_est", "final_exam_attempt_1_eng"
    )

    hw_cols: list[str] = []
    for hw_num in range(1, MAX_HOMEWORKS + 1):
        combined_hw = _combine_track_column(
            cleaned, f"homework_{hw_num:02d}_est", f"homework_{hw_num:02d}_eng"
        )
        if combined_hw is not None:
            col_name = f"hw_{hw_num:02d}"
            cleaned[col_name] = combined_hw
            hw_cols.append(col_name)

    cleaned["hw_mean"] = cleaned[hw_cols].mean(axis=1) if hw_cols else np.nan
    return cleaned[["course_run_id", "actor_id", "hw_mean", "final_exam_1"]]


def load_prepared_data(
    data_dir: str | Path = "tcs_dataset/data",
    years: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026),
    time_col: str = "event_time",
    min_hws: int = 3,
    max_duration_hr: float = 168.0,
    deadline_quantile: float = 0.95,
) -> pd.DataFrame:
    """Build one clean, pre-exam feature row per (course_run_id, actor_id)."""
    data_path = Path(data_dir)
    events, raw_grades = _load_yearly_tables(data_path, years, time_col=time_col)
    course_runs = pd.read_csv(data_path / "course_runs.csv")[
        ["course_run_id", "delivery_mode"]
    ]

    activity = _summarize_homework_activity(
        events,
        time_col=time_col,
        min_hws=min_hws,
        max_duration_hr=max_duration_hr,
        deadline_quantile=deadline_quantile,
    )
    grades = _clean_grades(raw_grades)

    return (
        activity.merge(grades, on=["course_run_id", "actor_id"], how="inner", validate="1:1")
        .merge(course_runs, on="course_run_id", how="left", validate="m:1")
        .dropna(subset=["final_exam_1"])
        .sort_values(["year", "actor_id"])
        .reset_index(drop=True)
    )


def _build_preprocessor(
    num_features: list[str],
    cat_features: list[str],
    scale_num: bool,
) -> ColumnTransformer:
    """Create a scikit-learn preprocessing pipeline for numeric and categorical features."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_features),
        ("cat", Pipeline(cat_steps), cat_features),
    ])


def evaluate_temporal_models(
    df: pd.DataFrame,
    num_features: list[str] | tuple[str, ...],
    cat_features: list[str] | tuple[str, ...] | None = ("delivery_mode",),
    target: str = "final_exam_1",
    train_max_year: int = 2024,
    label: str = "",
) -> pd.DataFrame:
    """Train models on historical years (<= train_max_year) and evaluate on future years."""
    num_cols = list(num_features)
    cat_cols = list(cat_features) if cat_features else []
    feature_cols = num_cols + cat_cols

    is_train = df["year"] <= train_max_year
    X_train, y_train = df.loc[is_train, feature_cols], df.loc[is_train, target]
    X_test, y_test = df.loc[~is_train, feature_cols], df.loc[~is_train, target]

    if X_train.empty or X_test.empty:
        raise ValueError(
            f"Train/test split is empty for train_max_year={train_max_year} "
            f"(train rows={len(X_train)}, test rows={len(X_test)})."
        )

    models = {
        "Baseline (Train Mean)": DummyRegressor(strategy="mean"),
        "Ridge Regression": Pipeline([
            ("prep", _build_preprocessor(num_cols, cat_cols, scale_num=True)),
            ("model", Ridge(alpha=RIDGE_ALPHA)),
        ]),
        "Random Forest": Pipeline([
            ("prep", _build_preprocessor(num_cols, cat_cols, scale_num=False)),
            ("model", RandomForestRegressor(
                n_estimators=RF_N_ESTIMATORS,
                max_depth=RF_MAX_DEPTH,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )),
        ]),
    }

    results = []
    for model_name, estimator in models.items():
        estimator.fit(X_train, y_train)
        preds = estimator.predict(X_test)

        results.append({
            "Feature Set": label,
            "Model": model_name,
            "MAE": mean_absolute_error(y_test, preds),
            "RMSE": root_mean_squared_error(y_test, preds),
            "R2": r2_score(y_test, preds),
            "Mean Bias (Actual - Pred)": (y_test - preds).mean(),
        })

    return pd.DataFrame(results).round(3)