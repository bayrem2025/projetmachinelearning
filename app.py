"""
Fraud Detection — Streamlit App
Détection de fraude pour sinistres automobiles.
Dataset: car_insurance_fraud_dataset.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Détection de Fraude Auto",
    page_icon="🔍",
    layout="wide"
)

# ── Load model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    path = "fraud_model.pkl"
    if not os.path.exists(path):
        st.error(
            "⚠️ Modèle introuvable. "
            "Exécute d'abord `process/datacleaning.ipynb` puis `process/modeling.ipynb` "
            "pour générer `fraud_model.pkl`."
        )
        st.stop()
    return joblib.load(path)

model_data = load_model()
model     = model_data['model']
threshold = model_data['threshold']
features  = model_data['features']

# ── Vision — scoring de dommages ──────────────────────────────────────────
def compute_damage_score(image: Image.Image) -> dict:
    img_array = np.array(image.resize((224, 224))).astype(float)
    gray = np.mean(img_array, axis=2)
    body_mask = (gray > 60) & (gray < 220)
    body_ratio = body_mask.mean()
    if body_ratio < 0.1:
        return {'damage_score': 0.3, 'estimated_severity': 'Minor Damage'}
    body_pixels = gray[body_mask]
    local_variance = np.std(body_pixels) / 128.0
    grad_x = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    grad_y = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad_mag = (grad_x + grad_y) / 2
    body_grad = grad_mag[body_mask].mean() / 30.0
    strong_edges = (grad_mag > 25) & body_mask
    deformation_ratio = strong_edges.mean() / max(body_ratio, 0.01)
    damage_score = (
        0.35 * min(local_variance, 1.0) +
        0.30 * min(body_grad, 1.0) +
        0.35 * min(deformation_ratio * 2, 1.0)
    )
    if damage_score < 0.4:   estimated = 'Minor Damage'
    elif damage_score < 0.8: estimated = 'Major Damage'
    else:                    estimated = 'Total Loss'
    return {'damage_score': round(float(damage_score), 3), 'estimated_severity': estimated}

def check_visual_coherence(image: Image.Image, declared_severity: str) -> dict:
    vision    = compute_damage_score(image)
    estimated = vision['estimated_severity']
    score     = vision['damage_score']
    level_map = {'Minor Damage': 1, 'Major Damage': 2, 'Total Loss': 3}
    diff = level_map.get(declared_severity, 1) - level_map.get(estimated, 1)
    if diff <= 0:
        explanation = f'Cohérent : visuel ({estimated}) confirme la déclaration ({declared_severity})'
    elif diff == 1:
        explanation = f'Attention : déclaré "{declared_severity}" mais photo suggère "{estimated}"'
    else:
        explanation = f'Incohérence majeure : déclaré "{declared_severity}" mais photo suggère "{estimated}"'
    return {
        'damage_score'      : score,
        'estimated_severity': estimated,
        'fraud_signal'      : diff >= 2,
        'over_claim'        : diff >= 1,
        'explanation'       : explanation
    }

# ── Preprocessing ──────────────────────────────────────────────────────────
def preprocess(raw: dict) -> pd.DataFrame:
    d = raw.copy()
    d['police_report_available'] = 1 if d['police_report_available'] == 'Yes' else 0
    total = d.get('total_claim_amount', 0)
    claim = d.get('claim_amount', 0)
    d['claim_ratio'] = claim / total if total > 0 else 1.0
    if 'incident_date' in d and d['incident_date']:
        dt = pd.to_datetime(d['incident_date'])
        d['incident_month']     = dt.month
        d['incident_dayofweek'] = dt.dayofweek
    else:
        d['incident_month']     = 6
        d['incident_dayofweek'] = 2
    d.pop('incident_date', None)
    df_row = pd.DataFrame([d])
    nominal_cols = [
        'policy_state', 'insured_sex', 'insured_education_level',
        'insured_occupation', 'insured_hobbies', 'incident_type',
        'collision_type', 'incident_severity', 'authorities_contacted',
        'incident_state'
    ]
    cols_present = [c for c in nominal_cols if c in df_row.columns]
    if cols_present:
        df_row = pd.get_dummies(df_row, columns=cols_present, dtype=int)
    for col in features:
        if col not in df_row.columns:
            df_row[col] = 0
    return df_row[features]

# ── UI ─────────────────────────────────────────────────────────────────────
st.title("🔍 Détection de Fraude — Sinistre Automobile")
st.markdown("Remplis les informations du sinistre pour obtenir le **score de risque de fraude**.")

with st.expander("ℹ️ Modèle utilisé", expanded=False):
    m = model_data.get('metrics', {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modèle",    model_data.get('model_name', 'N/A'))
    c2.metric("Recall",    f"{m.get('recall', 0):.2%}")
    c3.metric("F2-Score",  f"{m.get('f2', 0):.4f}")
    c4.metric("ROC-AUC",   f"{m.get('roc_auc', 0):.4f}")

st.divider()

with st.form("fraud_form"):

    st.subheader("1. 📄 Police d'assurance")
    c1, c2, c3 = st.columns(3)
    policy_state          = c1.selectbox("État de la police",
                                         ['GA','PA','MI','CA','TX','FL','OH','NY','IL','NC'])
    policy_deductible     = c2.selectbox("Franchise ($)", [200, 300, 400, 500, 600, 700, 800, 1000])
    policy_annual_premium = c3.number_input("Prime annuelle ($)", min_value=500.0,
                                            max_value=2000.0, value=1000.0, step=10.0)

    st.subheader("2. 👤 Profil de l'assuré")
    c1, c2, c3, c4 = st.columns(4)
    insured_age        = c1.slider("Âge", 18, 80, 35)
    insured_sex        = c2.selectbox("Sexe", ['MALE', 'FEMALE', 'OTHER'])
    insured_education  = c3.selectbox("Niveau d'études",
                                      ['High School', 'College', 'Masters', 'PhD'])
    insured_occupation = c4.selectbox("Profession",
                                      ['Manager', 'Doctor', 'Lawyer', 'Teacher',
                                       'Engineer', 'Clerk', 'Sales', 'Technician'])
    insured_hobbies    = st.selectbox("Loisirs",
                                      ['reading', 'chess', 'camping', 'movies',
                                       'hiking', 'paintball', 'yachting'])

    st.subheader("3. 🚗 Détails de l'incident")
    c1, c2, c3, c4 = st.columns(4)
    incident_date     = c1.date_input("Date de l'incident")
    incident_type     = c2.selectbox("Type d'incident",
                                     ['Single Vehicle Collision', 'Multi-vehicle Collision',
                                      'Parked Car', 'Vehicle Theft'])
    collision_type    = c3.selectbox("Type de collision",
                                     ['Front', 'Rear', 'Side', 'Unknown'])
    incident_severity = c4.selectbox("Gravité",
                                     ['Minor Damage', 'Major Damage', 'Total Loss'])

    c1, c2, c3, c4, c5 = st.columns(5)
    authorities    = c1.selectbox("Autorités contactées", ['None', 'Police', 'Fire', 'Ambulance'])
    incident_state = c2.selectbox("État de l'incident",
                                  ['GA','PA','MI','CA','TX','FL','OH','NY','IL','NC'])
    incident_hour  = c3.slider("Heure de l'incident", 0, 23, 12)
    num_vehicles   = c4.selectbox("Véhicules impliqués", [1, 2, 3, 4])
    bodily_injuries = c5.selectbox("Blessés", [0, 1, 2, 3, 4])

    c1, c2 = st.columns(2)
    witnesses    = c1.selectbox("Témoins", [0, 1, 2, 3, 4, 5])
    police_report = c2.selectbox("Rapport de police disponible", ['Yes', 'No'])

    st.subheader("4. 💰 Montants")
    c1, c2 = st.columns(2)
    claim_amount       = c1.number_input("Montant réclamé ($)", min_value=0.0,
                                         max_value=50000.0, value=10000.0, step=100.0)
    total_claim_amount = c2.number_input("Montant total du sinistre ($)", min_value=0.0,
                                         max_value=50000.0, value=12000.0, step=100.0)

    st.subheader("5. 📷 Photo du véhicule (optionnel)")
    uploaded_photo = st.file_uploader("Uploader une photo du véhicule endommagé",
                                      type=["jpg", "jpeg", "png"])

    submitted = st.form_submit_button("🔎 Analyser le risque de fraude",
                                      use_container_width=True, type="primary")

# ── Résultats ──────────────────────────────────────────────────────────────
if submitted:
    raw = {
        'policy_state'               : policy_state,
        'policy_deductible'          : policy_deductible,
        'policy_annual_premium'      : policy_annual_premium,
        'insured_age'                : insured_age,
        'insured_sex'                : insured_sex,
        'insured_education_level'    : insured_education,
        'insured_occupation'         : insured_occupation,
        'insured_hobbies'            : insured_hobbies,
        'incident_date'              : str(incident_date),
        'incident_type'              : incident_type,
        'collision_type'             : collision_type,
        'incident_severity'          : incident_severity,
        'authorities_contacted'      : authorities,
        'incident_state'             : incident_state,
        'incident_hour_of_the_day'   : incident_hour,
        'number_of_vehicles_involved': num_vehicles,
        'bodily_injuries'            : bodily_injuries,
        'witnesses'                  : witnesses,
        'police_report_available'    : police_report,
        'claim_amount'               : claim_amount,
        'total_claim_amount'         : total_claim_amount,
    }

    try:
        X_input = preprocess(raw)
        proba   = model.predict_proba(X_input)[0][1]

        # Ajustement visuel
        visual_adjustment = 0.0
        coherence = None
        if uploaded_photo is not None:
            image = Image.open(uploaded_photo).convert("RGB")
            coherence = check_visual_coherence(image, incident_severity)
            if coherence['fraud_signal']:
                visual_adjustment = +0.25
            elif coherence['over_claim']:
                visual_adjustment = +0.10

        proba_adjusted = float(np.clip(proba + visual_adjustment, 0.0, 1.0))
        pred = int(proba_adjusted >= threshold)

        st.divider()

        col_r1, col_r2, col_r3 = st.columns([1, 1, 2])
        col_r1.metric("Probabilité de fraude", f"{proba_adjusted:.1%}",
                      delta=f"+{visual_adjustment:.0%} (vision)" if visual_adjustment > 0 else None)
        col_r2.metric("Seuil de décision", f"{threshold:.2f}")
        with col_r3:
            if pred == 1:
                st.error("⚠️ CAS SUSPECT — Fraude probable", icon="🚨")
            else:
                st.success("✅ CAS LÉGITIME — Faible risque de fraude", icon="✅")

        st.subheader("Score de risque")
        risk_color = "🔴" if proba_adjusted > 0.5 else "🟠" if proba_adjusted > threshold else "🟢"
        st.progress(float(proba_adjusted), text=f"{risk_color} {proba_adjusted:.1%}")

        if visual_adjustment > 0:
            c1, c2 = st.columns(2)
            c1.metric("Score modèle (tabulaire)", f"{proba:.1%}")
            c2.metric("Ajustement visuel", f"+{visual_adjustment:.0%}", delta_color="inverse")

        # Facteurs de risque
        st.subheader("🚨 Facteurs de risque détectés")
        risks = []
        if raw['police_report_available'] == 'No':
            risks.append(("🔴 Aucun rapport de police",
                          "L'absence de rapport officiel élimine les preuves indépendantes."))
        if raw['authorities_contacted'] == 'None':
            risks.append(("🔴 Aucune autorité contactée",
                          "Ne pas contacter les autorités après un sinistre est un signal suspect."))
        if raw['incident_severity'] == 'Total Loss':
            risks.append(("🟠 Sinistre Total Loss",
                          "Les sinistres déclarés en perte totale ont un taux de fraude plus élevé."))
        if raw['witnesses'] == 0:
            risks.append(("🟠 Aucun témoin",
                          "Pas de témoin = aucune vérification externe possible."))
        if raw['claim_amount'] > raw['total_claim_amount'] * 0.95:
            risks.append(("🟠 Ratio claim élevé",
                          "Le montant réclamé est proche ou supérieur au montant total."))
        if raw['incident_type'] == 'Vehicle Theft' and raw['police_report_available'] == 'No':
            risks.append(("🔴 Vol sans rapport de police",
                          "Un vol de véhicule sans rapport de police est très suspect."))
        if raw['bodily_injuries'] >= 3 and raw['witnesses'] == 0:
            risks.append(("🟠 Nombreux blessés sans témoin",
                          "Beaucoup de blessés déclarés sans aucun témoin est incohérent."))
        if risks:
            for title, desc in risks:
                st.warning(f"**{title}**  \n{desc}")
        else:
            st.info("✅ Aucun facteur de risque majeur détecté.")

        # Analyse visuelle
        if uploaded_photo is not None:
            st.divider()
            st.subheader("📷 Analyse visuelle de la photo")
            image = Image.open(uploaded_photo).convert("RGB")
            col_img, col_result = st.columns([1, 2])
            with col_img:
                st.image(image, caption="Photo uploadée", use_column_width=True)
            with col_result:
                st.metric("Score visuel de dommage", f"{coherence['damage_score']:.2f} / 1.00")
                st.metric("Sévérité estimée (photo)", coherence['estimated_severity'])
                st.metric("Sévérité déclarée", incident_severity)
                if coherence['fraud_signal']:
                    st.error(f"🔴 {coherence['explanation']}")
                elif coherence['over_claim']:
                    st.warning(f"🟠 {coherence['explanation']}")
                else:
                    st.success(f"✅ {coherence['explanation']}")

        # Explication & Conseils
        st.divider()
        st.subheader("📋 Explication du résultat & Conseils")
        if pred == 1:
            st.markdown(f"""
**Pourquoi ce résultat ?**

Notre système a analysé votre dossier et a détecté plusieurs éléments qui nécessitent une vérification approfondie.
Le score de risque obtenu est de **{proba_adjusted:.1%}**, ce qui dépasse notre seuil de décision de **{threshold:.0%}**.

Ce score est calculé à partir de :
- Les caractéristiques de votre police d'assurance
- Les détails de l'incident déclaré
- Les montants réclamés
- {'L\'analyse visuelle de la photo fournie' if uploaded_photo else 'Aucune photo fournie (ce qui peut augmenter le score)'}
""")
        else:
            st.markdown(f"""
**Pourquoi ce résultat ?**

Notre système a analysé votre dossier et les éléments fournis sont globalement cohérents.
Le score de risque obtenu est de **{proba_adjusted:.1%}**, en dessous de notre seuil de décision de **{threshold:.0%}**.
""")

        st.markdown("**Conseils pour renforcer votre dossier :**")
        advice = []
        if raw['police_report_available'] == 'No':
            advice.append(("📄 Déposer un rapport de police",
                           "Rendez-vous au commissariat pour déclarer l'incident et obtenir un procès-verbal."))
        if raw['authorities_contacted'] == 'None':
            advice.append(("🚨 Contacter les autorités compétentes",
                           "Contactez la police (17), les pompiers (18) ou le SAMU (15) selon l'incident."))
        if raw['witnesses'] == 0:
            advice.append(("👥 Rechercher des témoins",
                           "Retrouvez des témoins présents (passants, caméras de surveillance)."))
        if uploaded_photo is None:
            advice.append(("📷 Fournir des photos du véhicule",
                           "Prenez des photos claires sous plusieurs angles avec horodatage."))
        if coherence is not None and coherence['over_claim']:
            advice.append(("🔍 Faire évaluer les dommages par un expert",
                           "Faites appel à un expert automobile agréé pour une évaluation officielle."))
        if raw['claim_amount'] > raw['total_claim_amount'] * 0.90:
            advice.append(("💰 Vérifier les montants déclarés",
                           "Assurez-vous que tous les montants sont justifiés par des factures officielles."))
        if raw['incident_type'] == 'Vehicle Theft':
            advice.append(("🔑 Documents pour vol de véhicule",
                           "Fournissez : déclaration de vol, toutes les clés, certificat d'immatriculation."))
        if raw['bodily_injuries'] > 0:
            advice.append(("🏥 Certificats médicaux",
                           "Fournissez les certificats médicaux, ordonnances et justificatifs de soins."))
        advice.append(("📁 Constituer un dossier complet",
                       "Rassemblez : constat amiable, photos, témoignages écrits, factures de réparation."))

        for title, desc in advice:
            with st.expander(f"{title}"):
                st.write(desc)

        st.info("ℹ️ Ces conseils sont fournis à titre indicatif. "
                "Pour toute question, contactez directement votre conseiller assurance.")

    except Exception as e:
        st.error(f"Erreur lors de la prédiction : {e}")
