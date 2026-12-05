# Concept Drift Impact on Short-Term Electricity Demand Forecasting

## Project Overview
This project investigates the impact of concept drift on short-term electricity demand forecasting using conventional Machine Learning models. It evaluates how different drift patterns and severity levels affect forecasting performance and uses ADWIN to detect changes in prediction errors.

## Objectives
- Develop short-term electricity demand forecasting models.
- Compare Linear Regression, Support Vector Regression, Random Forest, and XGBoost.
- Simulate Abrupt, Gradual, Incremental, and Recurring concept drift.
- Evaluate Low, Medium, and High drift severity.
- Analyze model performance using MAE, RMSE, and R².
- Interpret model predictions using SHAP.
- Detect changes in prediction errors using ADWIN.

## Dataset
The project uses Karnataka electricity load data and weather information for forecasting.

Feature engineering includes:
- Electricity load
- Weather variables
- Hour, day, month, and day-of-week features
- Lag features (1-hour, 24-hour, and 168-hour)

The target variable is next-hour electricity demand (`target_next_hour`).

## Machine Learning Models
1. Linear Regression
2. Support Vector Regression (SVR)
3. Random Forest
4. XGBoost

## Concept Drift Simulation
Four synthetic drift patterns are evaluated:
- Abrupt Drift
- Gradual Drift
- Incremental Drift
- Recurring Drift

Three severity levels are considered:
- Low – 5%
- Medium – 10%
- High – 20%

Models are kept frozen during drift evaluation to measure their robustness under changing target conditions.

## Explainable AI – SHAP
SHAP is used to analyze feature contributions for Random Forest and XGBoost models.

## Drift Detection – ADWIN
ADWIN monitors normalized absolute prediction errors to identify changes in model performance.

## Evaluation Metrics
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Detection Rate
- Detection Delay
- False Alarm Count

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- SHAP
- River (ADWIN)
- Matplotlib
- Seaborn

## Repository Contents
This repository contains the project datasets, Python scripts, trained models, experimental results, and visualization graphs.

## Disclaimer
Concept drift in this project is evaluated using synthetic target perturbations. The results represent a controlled experimental study and should not be interpreted as direct evidence of naturally occurring real-world concept drift.

## Author
Akshitha
Manoj
