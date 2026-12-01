# Diabetes Screening with a Soft-Voting Ensemble

A machine-learning project for multiclass diabetes screening using the BRFSS 2015 health indicator survey. The project characterizes the problem, evaluates several algorithms, tunes the strongest candidates, and combines Logistic Regression with Histogram Gradient Boosting in a soft-voting ensemble.

The target class is `Diabetes_012`:

- `0`: no diabetes
- `1`: prediabetes
- `2`: diabetes

## Repository contents

- `problem_characterization_and_algorithm_spot_checking.py` — complete data exploration, model selection, optimization, test-set evaluation, error analysis, and model interpretation.
- `report.pdf` — written project report.

## Dataset

This project uses the [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) by Alex Teboul. It uses the `diabetes_012_health_indicators_BRFSS2015.csv` file, containing 253,680 survey responses.

The script downloads the dataset automatically with `kagglehub`.

## Methodology

### 1. Exploratory data analysis

- Inspected class balance, missing values, duplicates, distributions, and correlations.
- Checked multicollinearity with pairwise correlations and variance inflation factors (VIF).
- Removed duplicate records before model development.

### 2. Algorithm spot-checking

The development data was used for repeated stratified cross-validation across Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, AdaBoost, Histogram Gradient Boosting, and an MLP classifier. Attribute removal was assessed with paired validation results rather than test-set performance.

Balanced accuracy was the primary metric because the three target classes are highly imbalanced.

### 3. Optimization and decision adjustment

The project:

- Uses a held-out test set of 20% of the deduplicated data.
- Tunes the models on the remaining 80% using three-fold stratified cross-validation.
- Uses Optuna for hyperparameter optimization.
- Tests class weighting and resampling approaches within cross-validation pipelines.
- Adjusts class decision weights to improve balanced accuracy.
- Quantifies test-set uncertainty with bootstrap confidence intervals.

### 4. Final ensemble

The final candidate is an equal-weight soft-voting ensemble of the optimized Logistic Regression and optimized Histogram Gradient Boosting models. It averages the two models' predicted probabilities and applies adjusted class weights.

The final test set is used only for the final comparison and for subsequent error, population-group, and interpretation analyses.

## Requirements

Python 3 is required. The script uses packages including:

- `kagglehub`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `optuna`
- `imbalanced-learn`

Install the dependencies with:

```bash
pip install kagglehub pandas numpy matplotlib seaborn scikit-learn optuna imbalanced-learn
```

## Running the project

The script was generated as a Google Colab notebook and can be run from start to finish in Colab or as a Python script:

```bash
python problem_characterization_and_algorithm_spot_checking.py
```

On its first run, the script downloads the Kaggle dataset and may require several minutes for hyperparameter optimization, cross-validation, bootstrap confidence intervals, and interpretation plots.

For Jupyter environments, the script can also be opened and executed as a notebook, since it contains Markdown documentation and Python cells.

## Evaluation

The project reports and compares:

- Balanced accuracy
- Macro F1
- One-vs-rest ROC AUC
- Per-class recall and precision
- Accuracy as a reference metric
- Confusion matrices and ROC/precision-recall curves
- Bootstrap confidence intervals
- Paired model comparisons
- Prediction confidence and population-group analysis
- Permutation importance and partial-dependence plots

## Reproducibility

A fixed random seed is used for splitting, cross-validation, and sampling steps. Kaggle dataset downloads and Colab execution are external to the script, so generated plots and exact timing may vary, but the random processes are controlled by the project seed.

## Authors

- Aleksandr Kovalev 
- Dana Naumova 
- Leonardo Greco Fin 

## Note

This project is for research and educational purposes. It is not a diagnostic tool and should not replace medical evaluation or professional clinical advice.
