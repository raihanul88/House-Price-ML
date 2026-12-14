# House Price Prediction (California Housing)

Machine learning project that predicts house prices on the California Housing dataset. It compares a Linear Regression baseline with a Random Forest, then improves the Random Forest with hyperparameter tuning (RandomizedSearchCV).

## Tech stack

Python, NumPy, Pandas, Scikit-learn, Matplotlib, Joblib

## Models

Linear Regression (baseline), Random Forest Regressor, Tuned Random Forest (RandomizedSearchCV)

## Evaluation metrics

MAE (Mean Absolute Error), RMSE (Root Mean Squared Error), R2 score

## Results

| Model | R2 score |
|---|---|
| Linear Regression | ~0.57 |
| Random Forest | 0.8066 |

## Visualizations

Actual vs predicted scatter plot and a feature importance plot (top 10 features).

## How to run

Install the dependencies with: pip install numpy pandas scikit-learn matplotlib joblib

Then run: python main.py
