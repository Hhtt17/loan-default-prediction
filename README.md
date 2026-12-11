# Loan Default Prediction

A machine learning classification project for predicting customer loan default (`loan_default`: `0` = No Default, `1` = Default).

## Overview
- **Task:** Binary classification on loan data with F1 Score and classification metrics evaluation.
- **Workflow:** Data preprocessing, feature selection, cross-validation, and comparative evaluation across five classification models:
  - Neural Network (NN)
  - Decision Tree
  - Random Forest
  - Support Vector Machine (SVM)
  - K-Nearest Neighbors (KNN)

## Key Steps in the Notebook
1. **Preprocessing:** Handled missing values (median for numerical, mode for categorical), encoded nominal, ordinal, and cyclical month features, and scaled features with `StandardScaler`.
2. **Feature Selection:** Evaluated feature importance using Random Forest and compared selected feature subsets against the full feature set via cross-validation.
3. **Model Comparison:** Trained and evaluated five classification models using cross-validation and diagnostic visualizations (confusion matrices and ROC curves).

## Files
- `loan_default_classification.ipynb`: Main Jupyter Notebook containing preprocessing, feature engineering, modeling, and evaluation outputs.
- `requirements.txt`: Python packages used in the project.
- `.gitignore`: Ignored cache, environment, and temporary files.
