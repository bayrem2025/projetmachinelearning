# Implementation Plan: Car Fraud Detection — Migration vers le nouveau dataset

## Overview

Migration complète du pipeline de détection de fraude vers `car_insurance_fraud_dataset.csv`. Les fichiers existants sont réécrits en place. L'ordre suit le flux de données : nettoyage des anciens fichiers → EDA → Datacleaning → Modélisation → App.

## Tasks

- [x] 1. Supprimer les anciens fichiers et nettoyer les références
  - Supprimer `fraud_oracle.csv`, `fraud_oracle_cleaned.csv`, `fraud_model.pkl` du workspace root
  - _Requirements: 1.1_

- [x] 2. Réécrire `process/EDA.ipynb`
  - [x] 2.1 Setup & chargement du nouveau dataset
    - Charger `../car_insurance_fraud_dataset.csv`
    - Afficher shape, dtypes, `.head()`
    - _Requirements: 2.1, 2.2_

  - [x] 2.2 Analyse de la variable cible et valeurs manquantes
    - Distribution de `fraud_reported` (Y/N) avec taux de fraude
    - Heatmap des valeurs manquantes (missingno)
    - _Requirements: 2.3, 2.4_

  - [x] 2.3 Analyse des features numériques
    - Histogrammes + boxplots : `insured_age`, `policy_annual_premium`, `policy_deductible`, `claim_amount`, `total_claim_amount`
    - _Requirements: 2.5_

  - [x] 2.4 Analyse des features catégorielles
    - Barplots de fréquence : `incident_type`, `incident_severity`, `collision_type`, `authorities_contacted`, `insured_occupation`, `insured_hobbies`
    - _Requirements: 2.6_

  - [x] 2.5 Analyse bivariée et corrélations
    - Taux de fraude par catégorie pour chaque feature clé
    - Matrice de corrélation des features numériques
    - Cellule markdown de synthèse des insights
    - _Requirements: 2.7, 2.8, 2.9_

- [x] 3. Réécrire `process/datacleaning.ipynb`
  - [x] 3.1 Chargement et suppression des colonnes inutiles
    - Charger `../car_insurance_fraud_dataset.csv`
    - Supprimer `policy_id` et `incident_city`
    - _Requirements: 3.1, 3.2_

  - [x] 3.2 Encodage de la cible et feature engineering dates
    - Encoder `fraud_reported` : Y→1, N→0
    - Parser `incident_date`, extraire `incident_month`, `incident_dayofweek`
    - Créer `claim_ratio = claim_amount / total_claim_amount`
    - Supprimer `incident_date` après extraction
    - _Requirements: 3.3, 3.4_

  - [x] 3.3 Test de propriété — encodage cible (Property 1)
    - **Property 1: Encodage binaire de la cible**
    - **Validates: Requirements 3.3**

  - [x] 3.4 Test de propriété — extraction de dates (Property 2)
    - **Property 2: Extraction de date — invariant de plage**
    - **Validates: Requirements 3.4**

  - [x] 3.5 Encodage des colonnes catégorielles
    - Encoder `police_report_available` : Yes→1, No→0
    - Appliquer OHE sur : `policy_state`, `insured_sex`, `insured_education_level`, `insured_occupation`, `insured_hobbies`, `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `incident_state`
    - _Requirements: 3.5, 3.6_

  - [x] 3.6 Test de propriété — OHE (Property 3)
    - **Property 3: Encodage OHE — absence des colonnes originales**
    - **Validates: Requirements 3.6**

  - [x] 3.7 Gestion des valeurs manquantes et sauvegarde
    - Traiter les valeurs manquantes identifiées en EDA
    - Sauvegarder en `../fraud_oracle_cleaned.csv`
    - Afficher shape finale et taux de fraude
    - _Requirements: 3.7, 3.8, 3.9_

- [x] 4. Checkpoint — Vérifier que le dataset nettoyé est correct
  - S'assurer que `fraud_oracle_cleaned.csv` existe, ne contient pas `policy_id`, et que la cible est bien en 0/1. Demander à l'utilisateur si des questions se posent.

- [x] 5. Réécrire `process/modeling.ipynb`
  - [x] 5.1 Setup, chargement et split stratifié
    - Charger `../fraud_oracle_cleaned.csv`
    - Split train/test stratifié (80/20)
    - Appliquer SMOTE sur le train set uniquement
    - _Requirements: 4.1, 4.2, 4.3_

  - [x] 5.2 Test de propriété — split stratifié (Property 4)
    - **Property 4: Split stratifié — conservation du taux de fraude**
    - **Validates: Requirements 4.2**

  - [x] 5.3 Entraînement XGBoost avec Optuna
    - Définir l'espace de recherche Optuna pour XGBoost
    - Lancer l'optimisation (50 trials minimum)
    - Évaluer sur le test set : Recall, Precision, F2, ROC-AUC
    - _Requirements: 4.4, 4.5, 4.6_

  - [x] 5.4 Entraînement LightGBM avec Optuna
    - Définir l'espace de recherche Optuna pour LightGBM
    - Lancer l'optimisation (50 trials minimum)
    - Évaluer sur le test set
    - _Requirements: 4.4, 4.5, 4.6_

  - [x] 5.5 Entraînement CatBoost
    - Entraîner CatBoost avec paramètres raisonnables
    - Évaluer sur le test set
    - _Requirements: 4.4, 4.6_

  - [x] 5.6 Sélection du meilleur modèle et seuil optimal
    - Comparer les 3 modèles sur F2-Score
    - Calculer le seuil optimal par maximisation du F2-Score
    - _Requirements: 4.7, 4.8_

  - [x] 5.7 Test de propriété — seuil optimal (Property 5)
    - **Property 5: Seuil optimal — maximisation du F2-Score**
    - **Validates: Requirements 4.8**

  - [x] 5.8 Sauvegarde du modèle et feature importance
    - Sauvegarder `fraud_model.pkl` avec les clés : `model`, `threshold`, `features`, `metrics`, `model_name`
    - Afficher le graphique de feature importance
    - _Requirements: 4.9, 4.10_

- [x] 6. Checkpoint — Vérifier que le modèle est sauvegardé correctement
  - S'assurer que `fraud_model.pkl` existe et contient toutes les clés requises. Demander à l'utilisateur si des questions se posent.

- [x] 7. Réécrire `app.py`
  - [x] 7.1 Chargement du modèle et affichage des métriques
    - Charger `fraud_model.pkl`
    - Afficher les métriques dans un expander
    - Gérer le cas où le fichier est absent
    - _Requirements: 5.1, 5.7_

  - [x] 7.2 Formulaire Streamlit avec les nouvelles colonnes
    - Créer le formulaire avec tous les champs du nouveau dataset
    - Sections : Détails de la police, Profil de l'assuré, Détails de l'incident, Montants
    - _Requirements: 5.2_

  - [x] 7.3 Fonction `preprocess()` pour le nouveau dataset
    - Implémenter le même encodage que `datacleaning.ipynb`
    - OHE avec alignement sur `model_data['features']`
    - Ajouter les colonnes manquantes avec valeur 0
    - _Requirements: 5.3_

  - [x] 7.4 Test de propriété — preprocessing app (Property 6)
    - **Property 6: Preprocessing app — alignement des features**
    - **Validates: Requirements 5.3**

  - [x] 7.5 Affichage des résultats et facteurs de risque
    - Afficher probabilité, seuil, verdict FRAUDE / LÉGITIME
    - Barre de progression du score de risque
    - Facteurs de risque détectés avec explications adaptées au nouveau dataset
    - _Requirements: 5.4, 5.5, 5.6_

- [x] 8. Checkpoint final — Vérifier que l'app fonctionne
  - S'assurer que tous les tests passent. Demander à l'utilisateur si des questions se posent.

## Notes

- Les tâches de tests sont toutes obligatoires
- `fraud_oracle_cleaned.csv` est conservé comme nom de fichier intermédiaire pour compatibilité
- Le seuil optimal est calculé sur le test set et sauvegardé dans le pkl
- Les propriétés PBT utilisent `pytest` + `hypothesis`
