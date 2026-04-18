# 🔍 Détection Prédictive des Fraudes à l'Assurance Automobile

Système de machine learning pour détecter les fraudes dans les sinistres automobiles, combinant un modèle tabulaire, une analyse visuelle des dommages, et une interface Streamlit interactive.

---

## 📁 Structure du projet

```
├── app.py                          # Application Streamlit
├── car_insurance_fraud_dataset.csv # Dataset principal
├── fraud_model.pkl                 # Modèle entraîné (généré)
├── fraud_oracle_cleaned.csv        # Dataset nettoyé (généré)
├── requirements.txt                # Dépendances Python
├── process/
│   ├── EDA.ipynb                   # Analyse exploratoire
│   ├── datacleaning.ipynb          # Nettoyage et feature engineering
│   ├── modeling.ipynb              # Entraînement des modèles
│   └── vision_damage.ipynb         # Analyse visuelle des dommages
└── tests/
    └── test_pipeline.py            # Tests unitaires et PBT
```

---

## 🚀 Installation

```bash
# Cloner le repo
git clone https://github.com/bayrem2025/projetmachinelearning.git
cd projetmachinelearning

# Créer un environnement virtuel
python -m venv .venv
source .venv/Scripts/activate  # Windows Git Bash

# Installer les dépendances
pip install -r requirements.txt
```

---

## ⚙️ Pipeline

Exécuter les notebooks dans cet ordre :

**1. Nettoyage des données**
```
process/datacleaning.ipynb
```
- Suppression des colonnes inutiles (`policy_id`, `incident_city`)
- Encodage de la cible `fraud_reported` (Y→1, N→0)
- Feature engineering : `incident_month`, `incident_dayofweek`, `claim_ratio`
- One-Hot Encoding des colonnes catégorielles
- Sauvegarde → `fraud_oracle_cleaned.csv`

**2. Modélisation**
```
process/modeling.ipynb
```
- Split stratifié 80/20 + SMOTETomek pour le déséquilibre de classes
- Modèles baseline : Régression Logistique, Random Forest
- Modèles avancés avec Optuna : XGBoost, LightGBM, CatBoost
- Sélection par F2-Score + seuil optimal
- Sauvegarde → `fraud_model.pkl`

---

## 🎯 Résultats

| Modèle | F2-Score | ROC-AUC | Seuil |
|---|---|---|---|
| **CatBoost** ✅ | **0.543** | **0.752** | 0.15 |
| XGBoost | 0.531 | 0.745 | 0.50 |
| LightGBM | 0.457 | 0.717 | 0.05 |

Le **F2-Score** est utilisé comme métrique principale car dans la détection de fraude, rater une fraude (faux négatif) coûte plus cher que signaler un faux positif.

---

## 🖥️ Lancer l'application

```bash
source .venv/Scripts/activate
streamlit run app.py
```

L'application permet de :
- Saisir les informations d'un sinistre
- Obtenir un score de risque de fraude en temps réel
- Uploader une photo du véhicule pour analyse visuelle
- Recevoir des conseils personnalisés pour renforcer le dossier

---

## 📷 Analyse visuelle

Le module `vision_damage.ipynb` analyse les photos de véhicules sans dataset d'images labellisées :
- Score de dommage basé sur variance, gradient et déformations structurelles
- Classification : Minor Damage / Major Damage / Total Loss
- Détection d'incohérence entre photo et sévérité déclarée

---

## 🧪 Tests

```bash
.venv/Scripts/python.exe -m pytest tests/test_pipeline.py -v
```

10 tests couvrant 6 propriétés formelles (property-based testing avec Hypothesis) :
- Encodage binaire de la cible
- Extraction de dates
- One-Hot Encoding
- Split stratifié
- Seuil optimal
- Preprocessing de l'app

---

## 🛠️ Technologies

- **ML** : scikit-learn, XGBoost, LightGBM, CatBoost, Optuna
- **Imbalanced** : imbalanced-learn (SMOTETomek)
- **Vision** : PIL, NumPy
- **App** : Streamlit
- **Tests** : pytest, Hypothesis
