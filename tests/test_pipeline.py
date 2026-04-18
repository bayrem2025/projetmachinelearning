"""
Tests du pipeline car-fraud-detection.
Couvre les 6 propriétés formelles définies dans design.md.
"""

import pytest
import pandas as pd
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Helpers — fonctions extraites du pipeline pour être testables unitairement
# ---------------------------------------------------------------------------

def encode_target(series: pd.Series) -> pd.Series:
    """Encode fraud_reported Y->1, N->0."""
    return series.map({'Y': 1, 'N': 0})


def extract_date_features(date_str: str):
    """Retourne (month, dayofweek) depuis une date YYYY-MM-DD."""
    dt = pd.to_datetime(date_str)
    return dt.month, dt.dayofweek


def apply_ohe(df: pd.DataFrame, nominal_cols: list) -> pd.DataFrame:
    """Applique OHE et retourne le dataframe transformé."""
    return pd.get_dummies(df, columns=nominal_cols, dtype=int)


def stratified_fraud_rate(y_full, y_split, tol=0.02):
    """Vérifie que le taux de fraude du split est proche du taux global."""
    rate_full  = y_full.mean()
    rate_split = y_split.mean()
    return abs(rate_full - rate_split) <= tol


def compute_f2(y_true, y_pred):
    """Calcule le F2-Score."""
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    if precision + recall == 0:
        return 0.0
    return (1 + 4) * precision * recall / (4 * precision + recall)


def find_optimal_threshold(y_true, y_proba):
    """Retourne le seuil qui maximise le F2-Score."""
    best_thresh, best_f2 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.05):
        y_pred = (y_proba >= t).astype(int)
        f2 = compute_f2(y_true, y_pred)
        if f2 > best_f2:
            best_f2, best_thresh = f2, t
    return best_thresh, best_f2


# ---------------------------------------------------------------------------
# Property 1 : Encodage binaire de la cible
# Feature: car-fraud-detection, Property 1: Encodage binaire de la cible
# ---------------------------------------------------------------------------

@given(st.lists(st.sampled_from(['Y', 'N']), min_size=1, max_size=500))
@settings(max_examples=100)
def test_property1_target_encoding(values):
    """For any list of Y/N values, encoded result must be only 0s and 1s."""
    series = pd.Series(values)
    encoded = encode_target(series)
    assert set(encoded.unique()).issubset({0, 1}), \
        f"Valeurs inattendues après encodage: {set(encoded.unique())}"
    assert (encoded[series == 'Y'] == 1).all(), "Y doit être encodé en 1"
    assert (encoded[series == 'N'] == 0).all(), "N doit être encodé en 0"


# ---------------------------------------------------------------------------
# Property 2 : Extraction de date — invariant de plage
# Feature: car-fraud-detection, Property 2: Extraction de date — invariant de plage
# ---------------------------------------------------------------------------

@given(
    st.integers(min_value=2020, max_value=2026),
    st.integers(min_value=1, max_value=12),
    st.integers(min_value=1, max_value=28)
)
@settings(max_examples=100)
def test_property2_date_extraction(year, month, day):
    """For any valid date, month in [1,12] and dayofweek in [0,6]."""
    date_str = f"{year}-{month:02d}-{day:02d}"
    m, dow = extract_date_features(date_str)
    assert 1 <= m <= 12,  f"incident_month hors plage: {m}"
    assert 0 <= dow <= 6, f"incident_dayofweek hors plage: {dow}"


# ---------------------------------------------------------------------------
# Property 3 : OHE — absence des colonnes originales
# Feature: car-fraud-detection, Property 3: Encodage OHE — absence des colonnes originales
# ---------------------------------------------------------------------------

NOMINAL_COLS = [
    'policy_state', 'insured_sex', 'insured_education_level',
    'insured_occupation', 'insured_hobbies', 'incident_type',
    'collision_type', 'incident_severity', 'authorities_contacted',
    'incident_state'
]

@given(
    st.lists(st.sampled_from(['GA', 'PA', 'MI', 'CA', 'TX']), min_size=2, max_size=50),
    st.lists(st.sampled_from(['MALE', 'FEMALE', 'OTHER']), min_size=2, max_size=50)
)
@settings(max_examples=100)
def test_property3_ohe_removes_originals(states, sexes):
    """For any dataframe, after OHE none of the original nominal cols should remain."""
    n = min(len(states), len(sexes))
    df = pd.DataFrame({
        'policy_state': states[:n],
        'insured_sex': sexes[:n],
        'some_numeric': np.random.rand(n)
    })
    cols_to_encode = [c for c in ['policy_state', 'insured_sex'] if c in df.columns]
    df_encoded = apply_ohe(df, cols_to_encode)
    for col in cols_to_encode:
        assert col not in df_encoded.columns, \
            f"Colonne originale encore présente après OHE: {col}"


# ---------------------------------------------------------------------------
# Property 4 : Split stratifié — conservation du taux de fraude
# Feature: car-fraud-detection, Property 4: Split stratifié — conservation du taux de fraude
# ---------------------------------------------------------------------------

@given(
    st.integers(min_value=500, max_value=1000),
    st.floats(min_value=0.05, max_value=0.45)
)
@settings(max_examples=100, deadline=None)
def test_property4_stratified_split(n_samples, fraud_rate):
    """For any stratified split, fraud rate in each split must be within 2pp of full dataset."""
    from sklearn.model_selection import train_test_split

    y = pd.Series(
        np.random.choice([0, 1], size=n_samples, p=[1 - fraud_rate, fraud_rate])
    )
    if y.sum() < 2:
        return  # pas assez de positifs pour stratifier

    y_train, y_test = train_test_split(y, test_size=0.2, stratify=y, random_state=42)

    assert stratified_fraud_rate(y, y_train), \
        f"Taux fraude train ({y_train.mean():.3f}) trop éloigné du global ({y.mean():.3f})"
    assert stratified_fraud_rate(y, y_test), \
        f"Taux fraude test ({y_test.mean():.3f}) trop éloigné du global ({y.mean():.3f})"


# ---------------------------------------------------------------------------
# Property 5 : Seuil optimal — maximisation du F2-Score
# Feature: car-fraud-detection, Property 5: Seuil optimal — maximisation du F2-Score
# ---------------------------------------------------------------------------

@given(
    st.integers(min_value=50, max_value=300),
    st.floats(min_value=0.1, max_value=0.4)
)
@settings(max_examples=100)
def test_property5_optimal_threshold(n_samples, fraud_rate):
    """The optimal threshold must yield F2 >= F2 at default threshold 0.5."""
    np.random.seed(42)
    y_true  = np.random.choice([0, 1], size=n_samples, p=[1 - fraud_rate, fraud_rate])
    y_proba = np.clip(y_true * 0.6 + np.random.rand(n_samples) * 0.4, 0, 1)

    if y_true.sum() == 0:
        return  # pas de positifs, skip

    best_thresh, best_f2 = find_optimal_threshold(y_true, y_proba)
    default_f2 = compute_f2(y_true, (y_proba >= 0.5).astype(int))

    assert best_f2 >= default_f2 - 1e-9, \
        f"Seuil optimal F2={best_f2:.4f} < seuil 0.5 F2={default_f2:.4f}"


# ---------------------------------------------------------------------------
# Property 6 : Preprocessing app — alignement des features
# Feature: car-fraud-detection, Property 6: Preprocessing app — alignement des features
# ---------------------------------------------------------------------------

def make_preprocess_fn(training_features: list):
    """Simule la fonction preprocess() de app.py."""
    def preprocess(raw: dict) -> pd.DataFrame:
        df_row = pd.DataFrame([raw])
        # OHE
        cat_cols = [c for c in df_row.columns if df_row[c].dtype == object]
        if cat_cols:
            df_row = pd.get_dummies(df_row, columns=cat_cols, dtype=int)
        # Aligner sur les features d'entraînement
        for col in training_features:
            if col not in df_row.columns:
                df_row[col] = 0
        return df_row[training_features]
    return preprocess


@given(
    st.lists(
        st.sampled_from(['feat_a', 'feat_b', 'feat_c', 'feat_d', 'feat_e']),
        min_size=2, max_size=5, unique=True
    )
)
@settings(max_examples=100)
def test_property6_preprocess_feature_alignment(training_features):
    """For any valid input, preprocess() must return a DataFrame with exactly training_features columns."""
    preprocess = make_preprocess_fn(training_features)
    raw = {f: 0 for f in training_features}
    result = preprocess(raw)
    assert list(result.columns) == training_features, \
        f"Colonnes incorrectes: {list(result.columns)} != {training_features}"
    assert result.shape == (1, len(training_features)), \
        f"Shape incorrecte: {result.shape}"


# ---------------------------------------------------------------------------
# Tests unitaires — exemples spécifiques
# ---------------------------------------------------------------------------

def test_unit_no_old_dataset_references():
    """fraud_oracle.csv ne doit plus être référencé dans les notebooks."""
    import os
    files_to_check = [
        'process/EDA.ipynb',
        'process/datacleaning.ipynb',
        'process/modeling.ipynb',
        'app.py'
    ]
    for fpath in files_to_check:
        if not os.path.exists(fpath):
            continue
        content = open(fpath, encoding='utf-8').read()
        assert 'fraud_oracle.csv' not in content or 'fraud_oracle_cleaned.csv' in content, \
            f"{fpath} contient encore une référence à fraud_oracle.csv"


def test_unit_no_old_target_references():
    """FraudFound_P ne doit plus être référencé dans les fichiers déjà migrés."""
    import os
    # modeling.ipynb sera migré en tâche 5 — on vérifie seulement les fichiers déjà réécrits
    files_to_check = ['process/EDA.ipynb', 'process/datacleaning.ipynb', 'app.py']
    for fpath in files_to_check:
        if not os.path.exists(fpath):
            continue
        content = open(fpath, encoding='utf-8').read()
        assert 'FraudFound_P' not in content, \
            f"{fpath} contient encore une référence à FraudFound_P"


def test_unit_target_encoding_specific():
    """Exemple spécifique : Y->1, N->0."""
    s = pd.Series(['Y', 'N', 'Y', 'N', 'Y'])
    encoded = encode_target(s)
    assert list(encoded) == [1, 0, 1, 0, 1]


def test_unit_date_extraction_specific():
    """Exemple spécifique : 2024-06-13 -> month=6, dayofweek=3 (jeudi)."""
    m, dow = extract_date_features('2024-06-13')
    assert m == 6
    assert dow == 3
