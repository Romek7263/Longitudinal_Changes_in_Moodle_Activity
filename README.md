# Project B6: Longitudinal Changes in Moodle Activity

**Authors:** Romek Makki, Martin Maiste

## Motivation and Goal
Coursework analytics often assume that historical student engagement and assignment scores remain reliable predictors of exam performance across cohorts. In the LLM era (2025–2026), students may complete homework assignments much faster or achieve high homework averages without building equivalent exam readiness. The goal of this project is to examine longitudinal shifts in Moodle homework behavior and grades across cohorts and test whether models trained on earlier years still generalize to 2025–2026 exam scores (`final_exam_1`).

## Repository Structure
* `README.md` — Project overview, team info, file guide, and reproduction instructions.
* `tcs_prep.py` — Reusable data preparation and temporal modeling helpers (`load_prepared_data` and `evaluate_temporal_models`), filtering to Homework assignments 1–12, pairing attempt start/submit timestamps, estimating deadlines via the 95th percentile, and combining grade columns.
* `IDS2026_HW10.ipynb` — CRISP-DM workflow covering data preparation, baseline and regression modeling, temporal evaluation, and initial `plotnine` poster graphs.
* `tcs_dataset/` — Course event logs, grades, and course run metadata (if tracked or placed locally in the project directory).

## How to Reproduce the Analysis
1. Clone the repository and ensure the `tcs_dataset` directory is placed in the expected data path (`tcs_dataset/data` by default).
2. Set up a Python 3 environment with `pandas`, `numpy`, `scikit-learn`, and `plotnine` installed.
3. Open `IDS2026_HW10.ipynb` in Jupyter / VS Code (ensuring `tcs_prep.py` is in the working directory, or running the helper functions directly if inlined in the notebook).
4. Run all cells from top to bottom (**Kernel > Restart & Run All**) to reproduce the prepared dataset, model evaluation tables, and `plotnine` figures.
