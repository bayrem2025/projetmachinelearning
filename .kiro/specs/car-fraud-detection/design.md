# Design Document — Car Fraud Detection

## Overview

Refonte complète du pipeline de détection de fraude automobile basé sur `car_insurance_fraud_dataset.csv`. Le projet suit une architecture linéaire en 4 étapes : EDA → Nettoyage → Modélisation → App Streamlit. Tous les fichiers existants sont réutilisés et réécrits en place.

---

## Architecture

```mermaid
graph LR
    A[car_insurance_fraud_dataset.csv] --> B[EDA.ipynb]
    A --> C[datacleaning.ipynb]
    C --> D[fraud_oracle_cleaned.csv]
    D --> E[modeling.ipynb]
    E --> F[fraud_model.pkl]
    F --> G[app.py / Streamlit]
```

---

## Components and Interfaces

### 1. `process/EDA.ipynb`
- Input : `../car_insurance_fraud_dataset.csv`
- Output : visualisations inline, insights markdown
- Sections : Setup, Overview, Target, Missing Values, Numerical, Categorical, Bivariate, Correlation, Summary

### 2. `process/datacleaning.ipynb`
- Input : `../car_insurance_fraud_dataset.csv`
- Output : `../fraud_oracle_cleaned.csv`
- Responsabilités : suppression colonnes inutiles, encodage target, feature engineering dates, encodage catégoriel

### 3. `process/modeling.ipynb`
- Input : `../fraud_oracle_cleaned.csv`
- Output : `../fraud_model.pkl`
- Responsabilités : split stratifié, SMOTE, tuning Optuna, évaluation, sélection, sauvegarde

### 4. `app.py`
- Input : `fraud_model.pkl` + saisie utilisateur
- Output : prédiction fraude + score de risque + facteurs détectés
- Fonction clé : `preprocess(raw: dict) -> pd.DataFrame`

---

## Data Models

### Dataset brut — colonnes clés

| Colonne | Type | Description |
|---|---|---|
| `policy_id` | str | Identifiant (à supprimer) |
| `policy_state` | str | État de la police (GA, PA, MI…) |
| `policy_deductible` | int | Franchise (200–1000) |
| `policy_annual_premium` | float | Prime annuelle |
| `insured_age` | int | Âge de l'assuré |
| `insured_sex` | str | MALE / FEMALE / OTHER |
| `insured_education_level` | str | High School / College / Masters / PhD |
| `insured_occupation` | str | Manager / Doctor / Lawyer… |
| `insured_hobbies` | str | reading / chess / camping… |
| `incident_date` | str | Date de l'incident (YYYY-MM-DD) |
| `incident_type` | str | Parked Car / Vehicle Theft / Single/Multi Vehicle Collision |
| `collision_type` | str | Front / Rear / Side / Unknown |
| `incident_severity` | str | Minor Damage / Major Damage / Total Loss |
| `authorities_contacted` | str | None / Police / Fire / Ambulance |
| `incident_state` | str | État de l'incident |
| `incident_city` | str | Ville (à supprimer — trop granulaire) |
| `incident_hour_of_the_day` | int | Heure (0–23) |
| `number_of_vehicles_involved` | int | Nombre de véhicules |
| `bodily_injuries` | int | Nombre de blessés |
| `witnesses` | int | Nombre de témoins |
| `police_report_available` | str | Yes / No |
| `claim_amount` | float | Montant réclamé |
| `total_claim_amount` | float | Montant total du sinistre |
| `fraud_reported` | str | Y / N → cible |

### Feature Engineering (datacleaning)

- `incident_month` : extrait de `incident_date` (1–12)
- `incident_dayofweek` : extrait de `incident_date` (0=lundi…6=dimanche)
- `claim_ratio` : `claim_amount / total_claim_amount` (ratio de sur-déclaration)
- `incident_date` supprimé après extraction

### Artefact modèle — `fraud_model.pkl`

```python
{
    'model': <estimator>,
    'threshold': float,
    'features': List[str],
    'metrics': {'recall': float, 'precision': float, 'f2': float, 'roc_auc': float},
    'model_name': str
}
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1 : Encodage binaire de la cible

*For any* row in the dataset where `fraud_reported` is "Y", the encoded value SHALL be 1; where it is "N", the encoded value SHALL be 0. No other values should exist after encoding.

**Validates: Requirements 3.3**

---

### Property 2 : Extraction de date — invariant de plage

*For any* valid `incident_date` string in YYYY-MM-DD format, extracting `incident_month` SHALL produce a value in [1, 12] and `incident_dayofweek` SHALL produce a value in [0, 6].

**Validates: Requirements 3.4**

---

### Property 3 : Encodage OHE — absence des colonnes originales

*For any* cleaned dataframe, after one-hot encoding, none of the original nominal columns (`policy_state`, `insured_sex`, `insured_education_level`, `insured_occupation`, `insured_hobbies`, `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `incident_state`) SHALL remain as columns.

**Validates: Requirements 3.6**

---

### Property 4 : Split stratifié — conservation du taux de fraude

*For any* stratified train/test split, the fraud rate in the training set and the fraud rate in the test set SHALL each be within 1 percentage point of the fraud rate in the full dataset.

**Validates: Requirements 4.2**

---

### Property 5 : Seuil optimal — maximisation du F2-Score

*For any* set of predicted probabilities, the selected threshold SHALL yield a F2-Score greater than or equal to the F2-Score obtained at the default threshold of 0.5.

**Validates: Requirements 4.8**

---

### Property 6 : Preprocessing app — alignement des features

*For any* valid input dictionary submitted via the Streamlit form, the `preprocess()` function SHALL return a DataFrame with exactly the same columns (in the same order) as `model_data['features']`.

**Validates: Requirements 5.3**

---

## Error Handling

| Situation | Comportement attendu |
|---|---|
| `fraud_model.pkl` absent | App affiche un message d'erreur avec instructions |
| Valeur manquante dans le formulaire | Streamlit utilise les valeurs par défaut des widgets |
| Colonne absente après OHE | `preprocess()` ajoute la colonne avec valeur 0 |
| `incident_date` mal formatée | `datacleaning.ipynb` lève une erreur explicite |

---

## Testing Strategy

### Approche duale

**Tests unitaires** : vérifient des exemples spécifiques et cas limites
- Vérifier que `fraud_oracle.csv` n'est plus référencé dans aucun fichier
- Vérifier que `fraud_model.pkl` contient les clés requises après modélisation
- Vérifier que le dataset nettoyé ne contient pas `policy_id`
- Vérifier que le dataset nettoyé ne contient pas `fraud_reported` (remplacé par colonne encodée)

**Tests de propriétés** : vérifient des invariants universels
- Utiliser `pytest` + `hypothesis` pour les propriétés de transformation de données
- Chaque propriété doit tourner avec minimum 100 itérations

### Configuration PBT

- Framework : `pytest` + `hypothesis`
- Minimum 100 itérations par propriété
- Tag format : `# Feature: car-fraud-detection, Property N: <texte>`

### Fichier de tests

`tests/test_pipeline.py` — couvre les 6 propriétés + exemples unitaires
