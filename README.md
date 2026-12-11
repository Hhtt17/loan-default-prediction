# Loan Default Prediction

A machine learning classification project for predicting customer loan default (`loan_default`: `0` = No Default, `1` = Default).

## Overview
- **Task:** Binary classification on loan data evaluated using ROC-AUC, F1-score, and standard classification metrics.
- **Workflow:** Data preprocessing, feature selection, 10-fold stratified cross-validation, and comparative evaluation across five classification models:
  - Neural Network (NN / MLP)
  - Decision Tree (DT)
  - Random Forest (RF)
  - Support Vector Machine (SVM)
  - K-Nearest Neighbors (KNN)

## Key Steps in the Notebook
1. **Preprocessing:** Handled missing values (median for numerical features, mode for categorical features), applied one-hot encoding, ordinal encoding, cyclical month encoding, and log transformation for skewed numerical features, and scaled features with `StandardScaler`.
2. **Feature Selection:** Evaluated feature importance and conducted ablation/feature-selection experiments, reducing the feature set from 34 features to 16 selected features.
3. **Model Comparison:** Tuned and evaluated five classification models using 10-fold stratified cross-validation and diagnostic visualizations (confusion matrices and ROC curves).

## Model Performance & Evaluation
- **Dataset & Setup:** Trained and evaluated on a 35,000-row loan default dataset using 10-fold stratified cross-validation across five classifiers (**Random Forest**, **Neural Network**, **Decision Tree**, **Linear SVM**, and **K-Nearest Neighbors**) after preprocessing and feature selection (34 features reduced to 16).
- **Validation Results:** **Random Forest** achieved the strongest overall validation performance (**Accuracy: 0.8387**, **AUC: 0.8586**, **F1-Score: 0.7867**, **Recall: 0.7693**, **Precision: 0.8050**), followed by **Neural Network** (**AUC: 0.8394**, **Accuracy: 0.8061**) and **Decision Tree** (**AUC: 0.8346**, **Accuracy: 0.8184**).
- **Kaggle Test Score:** **Random Forest** also ranked highest on the external test set with a score of **0.795** (vs. Neural Network `0.749`, Decision Tree `0.748`, SVM `0.678`, KNN `0.389`).

## Files
- `loan_default_classification.ipynb`: Main Jupyter Notebook containing preprocessing, feature engineering, modeling, and evaluation outputs.
- `requirements.txt`: Python packages used in the project.
- `.gitignore`: Ignored cache, environment, and temporary files.
