# Requirements Document

## Introduction

Refonte complète du pipeline de détection de fraude automobile en remplaçant l'ancien dataset (`fraud_oracle.csv`) par le nouveau dataset (`car_insurance_fraud_dataset.csv`). Le projet couvre l'analyse exploratoire, le nettoyage des données, la modélisation ML et une application Streamlit de prédiction — le tout dans les fichiers existants.

## Glossary

- **Dataset**: `car_insurance_fraud_dataset.csv` — 24 colonnes, cible `fraud_reported` (Y/N)
- **Pipeline**: Séquence EDA → Nettoyage → Modélisation → App
- **Target**: `fraud_reported` encodé en binaire (1 = fraude, 0 = légitime)
- **Fraud_rate**: Proportion de cas frauduleux dans le dataset
- **SMOTE**: Technique de sur-échantillonnage pour classes déséquilibrées
- **F2-Score**: Métrique privilégiant le recall (coût d'un faux négatif > faux positif)
- **Threshold**: Seuil de probabilité optimal pour la classification binaire

## Requirements

### Requirement 1 : Suppression de l'ancien dataset

**User Story:** As a developer, I want to remove all references to the old dataset, so that the project uses only the new data source.

#### Acceptance Criteria

1. THE System SHALL delete `fraud_oracle.csv`, `fraud_oracle_cleaned.csv`, and `fraud_model.pkl` from the workspace root
2. THE System SHALL replace all references to `fraud_oracle.csv` in notebooks with `car_insurance_fraud_dataset.csv`
3. THE System SHALL replace all references to `FraudFound_P` with `fraud_reported` throughout the codebase

---

### Requirement 2 : Analyse Exploratoire (EDA)

**User Story:** As a data scientist, I want to explore the new dataset, so that I understand its structure, distributions, and fraud patterns.

#### Acceptance Criteria

1. WHEN `process/EDA.ipynb` is executed, THE Notebook SHALL load `car_insurance_fraud_dataset.csv` from the workspace root
2. THE Notebook SHALL display dataset shape, dtypes, and a `.head()` preview
3. THE Notebook SHALL compute and visualize the fraud rate (`fraud_reported` distribution)
4. THE Notebook SHALL analyze missing values for all 24 columns
5. THE Notebook SHALL produce distribution plots for numerical features: `insured_age`, `policy_annual_premium`, `policy_deductible`, `claim_amount`, `total_claim_amount`
6. THE Notebook SHALL produce frequency plots for categorical features: `incident_type`, `incident_severity`, `collision_type`, `authorities_contacted`, `insured_occupation`, `insured_hobbies`
7. THE Notebook SHALL produce bivariate analysis plots comparing each key feature against `fraud_reported`
8. THE Notebook SHALL compute a correlation matrix for numerical features
9. THE Notebook SHALL summarize key insights in a markdown cell at the end

---

### Requirement 3 : Nettoyage des données

**User Story:** As a data scientist, I want to clean and prepare the new dataset, so that it is ready for modeling.

#### Acceptance Criteria

1. WHEN `process/datacleaning.ipynb` is executed, THE Notebook SHALL load `car_insurance_fraud_dataset.csv`
2. THE Notebook SHALL drop the `policy_id` column (identifiant non prédictif)
3. THE Notebook SHALL encode `fraud_reported` from Y/N to 1/0
4. THE Notebook SHALL parse `incident_date` and extract features: `incident_month`, `incident_dayofweek`, `incident_hour` (déjà présent comme `incident_hour_of_the_day`)
5. THE Notebook SHALL apply ordinal or binary encoding to binary columns: `police_report_available`
6. THE Notebook SHALL apply one-hot encoding to nominal columns: `policy_state`, `insured_sex`, `insured_education_level`, `insured_occupation`, `insured_hobbies`, `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `incident_state`
7. THE Notebook SHALL handle any missing values detected in the EDA
8. THE Notebook SHALL save the cleaned dataset as `fraud_oracle_cleaned.csv` in the workspace root
9. THE Notebook SHALL print final shape and fraud rate of the cleaned dataset

---

### Requirement 4 : Modélisation ML

**User Story:** As a data scientist, I want to train and evaluate fraud detection models, so that I can select the best performing model.

#### Acceptance Criteria

1. WHEN `process/modeling.ipynb` is executed, THE Notebook SHALL load `fraud_oracle_cleaned.csv`
2. THE Notebook SHALL split data into train/test sets with stratification on the target
3. WHEN class imbalance is detected, THE Notebook SHALL apply SMOTE on the training set only
4. THE Notebook SHALL train at least 3 models: XGBoost, LightGBM, and CatBoost
5. THE Notebook SHALL optimize hyperparameters using Optuna for each model
6. THE Notebook SHALL evaluate each model using: Recall, Precision, F2-Score, ROC-AUC
7. THE Notebook SHALL select the best model based on F2-Score
8. THE Notebook SHALL compute the optimal classification threshold by maximizing F2-Score on the test set
9. THE Notebook SHALL save the best model as `fraud_model.pkl` containing: `model`, `threshold`, `features`, `metrics`, `model_name`
10. THE Notebook SHALL display feature importance for the best model

---

### Requirement 5 : Application Streamlit

**User Story:** As an insurance analyst, I want a web interface to predict fraud risk for a new claim, so that I can make informed decisions quickly.

#### Acceptance Criteria

1. WHEN `app.py` is executed, THE App SHALL load `fraud_model.pkl` and display model metrics
2. THE App SHALL present a form with input fields matching the new dataset columns: `policy_state`, `policy_deductible`, `policy_annual_premium`, `insured_age`, `insured_sex`, `insured_education_level`, `insured_occupation`, `insured_hobbies`, `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `number_of_vehicles_involved`, `bodily_injuries`, `witnesses`, `police_report_available`, `claim_amount`, `total_claim_amount`
3. WHEN a user submits the form, THE App SHALL preprocess inputs using the same encoding logic as `datacleaning.ipynb`
4. WHEN a prediction is made, THE App SHALL display: fraud probability, decision threshold, and a clear FRAUD / LEGITIMATE verdict
5. THE App SHALL display a risk score progress bar
6. THE App SHALL display detected risk factors with explanations
7. IF `fraud_model.pkl` is not found, THEN THE App SHALL display a clear error message with instructions to run the modeling notebook
