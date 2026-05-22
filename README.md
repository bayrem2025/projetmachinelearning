# Car Insurance Fraud Detection

> A production-ready machine learning system for detecting fraudulent automobile insurance claims, combining gradient boosting, deep learning, computer vision, and generative AI into a single interactive web application.

---

## Overview

Insurance fraud costs the industry billions annually. This project builds an end-to-end fraud detection pipeline that analyzes structured claim data, vehicle damage photos, and uses AI-powered cost estimation to flag suspicious claims in real time.

**Three-layer detection architecture:**

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Tabular Analysis | CatBoost | Score fraud risk from 69 structured features |
| Visual Analysis | MobileNetV2 (fine-tuned) | Classify damage severity from uploaded photos |
| Generative AI | GPT-4o-mini (TokenMix) | Estimate repair costs and detect visual fraud signals |

---

## Results

| Model | Recall | Precision | F2-Score | ROC-AUC |
|-------|--------|-----------|----------|---------|
| Logistic Regression | ~0.55 | ~0.28 | ~0.46 | ~0.70 |
| Random Forest | ~0.58 | ~0.32 | ~0.50 | ~0.72 |
| XGBoost | 0.593 | 0.374 | 0.531 | 0.745 |
| LightGBM | 0.653 | 0.208 | 0.457 | 0.717 |
| ANN (Keras) | 0.603 | 0.281 | 0.502 | 0.742 |
| **CatBoost** ✅ | **0.621** | **0.363** | **0.543** | **0.752** |

> **F2-Score** is the primary metric — it weights recall twice as heavily as precision, reflecting the higher cost of missing a fraud versus a false positive.

---

## Project Structure

```
├── app.py                              # Streamlit web application
├── fraud_model.pkl                     # Trained CatBoost model (generated)
├── damage_classifier_weights.pth       # Fine-tuned MobileNetV2 weights (generated)
├── fraud_oracle_cleaned.csv            # Preprocessed dataset (generated)
├── car_insurance_fraud_dataset.csv     # Raw dataset (30,000 claims)
├── requirements.txt
├── .env                                # API keys (TOKENMIX_API_KEY)
├── process/
│   ├── datacleaning.ipynb              # Data cleaning & feature engineering
│   ├── EDA.ipynb                       # Exploratory data analysis
│   ├── modeling.ipynb                  # ML model training & comparison
│   ├── deep_learning.ipynb             # ANN with Keras/TensorFlow
│   ├── vision_training.ipynb           # MobileNetV2 fine-tuning (PyTorch Lightning)
│   └── draft/                          # Previous notebook versions
└── tests/
    └── test_pipeline.py                # Unit tests + property-based tests
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/bayrem2025/projetmachinelearning.git
cd projetmachinelearning

# Create and activate virtual environment
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
# or
.venv\Scripts\activate          # Windows CMD

# Install dependencies
pip install -r requirements.txt
```

**Configure API key** (optional — required for AI cost estimation):

```bash
# .env
TOKENMIX_API_KEY=your_key_here
```

---

## Pipeline

Run the notebooks in the following order before launching the app:

### 1. Data Cleaning
```
process/datacleaning.ipynb
```
- Removes non-predictive columns (`policy_id`, `incident_city`)
- Encodes target variable: `Y → 1`, `N → 0`
- Feature engineering:
  - `incident_month`, `incident_dayofweek` — extracted from incident date
  - `claim_ratio = claim_amount / total_claim_amount` — over-declaration signal
- One-Hot Encoding of 10 categorical columns (24 → 70 columns)
- Output: `fraud_oracle_cleaned.csv`

### 2. Modeling
```
process/modeling.ipynb
```
- Stratified 80/20 train/test split
- SMOTETomek resampling on training set only (11.47% → 50% fraud rate)
- Baseline models: Logistic Regression, Random Forest
- Advanced models with Optuna hyperparameter optimization: XGBoost, LightGBM, CatBoost
- Optimal decision threshold search (maximizes F2-Score)
- Output: `fraud_model.pkl`

### 3. Deep Learning (optional)
```
process/deep_learning.ipynb
```
- ANN with Keras/TensorFlow: 4 dense layers + BatchNorm + Dropout
- Focal Loss + class weights for class imbalance
- Comparison with gradient boosting models

### 4. Vision Model (optional)
```
process/vision_training.ipynb
```
- Pseudo-labeling of damage images using visual heuristics (weak supervision)
- MobileNetV2 fine-tuning with PyTorch Lightning
- Three experiments: Baseline → Overfitting → Regularized (BN + Dropout + L2 + Early Stopping)
- Output: `damage_classifier_weights.pth`

---

## Running the Application

```bash
streamlit run app.py
# or
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Application Features

**Claim Form** — 5 structured sections:
1. Insurance policy details (state, deductible, premium)
2. Insured profile (age, sex, education, occupation, hobbies)
3. Incident details (type, severity, date, hour, witnesses, police report)
4. Financial amounts (claimed vs. total)
5. Vehicle photo upload (optional)

**Results Dashboard:**
- Fraud probability score with visual risk bar
- Automatic risk factor detection (no police report, no witnesses, high claim ratio, etc.)
- Visual damage analysis with MobileNetV2 class probabilities
- AI-powered repair cost estimation with declared amount comparison
- Personalized recommendations to strengthen the claim file

---

## Features

### Fraud Score Adjustment Logic

When a photo is provided, the base CatBoost score is adjusted based on visual signals:

| Signal | Adjustment |
|--------|-----------|
| Photo confirms declared severity | −3% |
| Severity over-declared by 1 level | +15% |
| Severity over-declared by 2 levels | +30% |
| Claimed amount 1.2×–1.5× AI estimate | +6% |
| Claimed amount 1.5×–2.0× AI estimate | +12% |
| Claimed amount > 2.0× AI estimate | +20% |
| Per suspicious signal detected by AI | +5% (max +15%) |

### Visual Damage Classification

MobileNetV2 fine-tuned on car damage images classifies uploaded photos into:
- **Minor Damage** — surface scratches, minor dents
- **Major Damage** — structural deformations, significant body damage
- **Total Loss** — severe destruction, vehicle beyond repair

---

## Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

10 tests covering 6 formal properties using property-based testing (Hypothesis):
- Binary target encoding
- Date feature extraction
- One-Hot Encoding consistency
- Stratified split preservation
- Optimal threshold validation
- App preprocessing pipeline

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Machine Learning | scikit-learn, XGBoost, LightGBM, CatBoost, Optuna |
| Deep Learning | TensorFlow/Keras, PyTorch, PyTorch Lightning |
| Computer Vision | torchvision (MobileNetV2), PIL |
| Class Imbalance | imbalanced-learn (SMOTETomek) |
| Generative AI | OpenAI SDK (GPT-4o-mini via TokenMix) |
| Web Application | Streamlit |
| Testing | pytest, Hypothesis |
| Data | pandas, NumPy, matplotlib, seaborn |

---

## Dataset

**Source:** `car_insurance_fraud_dataset.csv`
- 30,000 automobile insurance claims
- 24 raw features → 69 engineered features after preprocessing
- 11.47% fraud rate (3,440 fraudulent claims)
- Features cover: policy details, insured profile, incident characteristics, financial amounts

---

## License

This project was developed as part of an academic machine learning program.
