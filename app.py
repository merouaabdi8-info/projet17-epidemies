"""
Démonstration - Projet 17 : Modélisation et réponse aux épidémies virales
Chaîne : LSTM (hospitalisations) -> DistilBERT (signal Twitter) -> arbre de décision (alerte à 7 jours)

Lancer :  streamlit run app.py
Dossiers attendus (voir README.md) :
  data/    member_a_lstm_delta_integration.csv, member_c_integrated_results.csv
  models/  distilbert_covid_symptoms/ (dossier), decision_tree_final.pkl
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ICI = Path(__file__).parent
DATA = ICI / "data"
MODELES = ICI / "models"

FEATURES = ["adm_reelle", "prevision_J1", "tendance_7j", "dsi_7j", "vacc_complete_pour_100"]
NOMS_NIVEAUX = {0: "Faible", 1: "Modéré", 2: "Élevé"}
COULEURS = {0: "green", 1: "orange", 2: "red"}
RECOMMANDATIONS = {
    0: "Surveillance habituelle ; maintenir les gestes barrières et encourager la vaccination.",
    1: "Vigilance ; renforcer la communication et suivre de près les admissions.",
    2: "Alerte ; renforcer les mesures barrières et préparer les capacités hospitalières.",
}

st.set_page_config(page_title="Projet 17 - Démo épidémies", page_icon="🦠", layout="wide")


# ---------- chargement (mis en cache) ----------
@st.cache_data
def charger_csv(nom):
    chemin = DATA / nom
    if not chemin.exists():
        return None
    return pd.read_csv(chemin, parse_dates=["date"] if nom != "member_a_lstm_delta_integration.csv" else ["created_at"])


@st.cache_resource
def charger_arbre():
    chemin = MODELES / "decision_tree_final.pkl"
    return joblib.load(chemin) if chemin.exists() else None


@st.cache_resource
def charger_distilbert():
    chemin = MODELES / "distilbert_covid_symptoms"
    if not chemin.exists():
        return None, None
    import torch  # import tardif : l'appli marche sans torch pour les autres onglets
    from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

    tok = DistilBertTokenizerFast.from_pretrained(str(chemin))
    mod = DistilBertForSequenceClassification.from_pretrained(str(chemin)).eval()
    return tok, mod


def classer_tweet(texte):
    import torch

    tok, mod = charger_distilbert()
    entree = tok(texte, truncation=True, padding=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        probas = torch.softmax(mod(**entree).logits, dim=1)[0].numpy()
    return probas  # [P(non-symptôme), P(symptôme)]


# ---------- en-tête ----------
st.title("🦠 Anticiper les vagues épidémiques")
st.caption(
    "Projet 17 - LSTM (hospitalisations) → DistilBERT (signal Twitter) → arbre de décision (niveau d'alerte à J+7). "
    "Données : France, fenêtre du 26/04/2021 au 27/06/2021."
)

onglets = st.tabs(["📈 Hospitalisations (LSTM)", "🐦 Tweet (DistilBERT)", "🚨 Alerte (arbre)", "ℹ️ Résultats et limites"])

# ---------- onglet 1 : LSTM ----------
with onglets[0]:
    a = charger_csv("member_a_lstm_delta_integration.csv")
    if a is None:
        st.error("Fichier manquant : data/member_a_lstm_delta_integration.csv")
    else:
        a = a.rename(
            columns={
                "created_at": "date",
                "actual_weekly_hosp_admissions": "Réel",
                "predicted_weekly_hosp_admissions": "Prévu (LSTM-delta)",
            }
        ).set_index("date")
        # Persistence : valeur de la veille (la 1re valeur n'a pas de veille)
        a["Persistence (veille)"] = a["Réel"].shift(1)
        st.subheader("Admissions hebdomadaires : réel vs prévu")
        st.line_chart(a[["Réel", "Prévu (LSTM-delta)", "Persistence (veille)"]])

        ok = a.dropna()
        mae_lstm = (ok["Réel"] - ok["Prévu (LSTM-delta)"]).abs().mean()
        mae_pers = (ok["Réel"] - ok["Persistence (veille)"]).abs().mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE LSTM-delta", f"{mae_lstm:.1f}")
        c2.metric("MAE Persistence", f"{mae_pers:.1f}")
        c3.metric("Jours évalués", len(ok))
        st.caption(
            "La cible est une somme glissante sur 7 jours, très lisse : Persistence est une baseline forte. "
            "La fenêtre (63 jours) est courte et en phase de décroissance."
        )

# ---------- onglet 2 : DistilBERT ----------
with onglets[1]:
    st.subheader("Ce tweet signale-t-il des symptômes ?")
    exemples = [
        "I have had a fever and a dry cough since yesterday, and I lost my sense of taste.",
        "New COVID-19 vaccine data published today by the health ministry.",
        "Feeling exhausted with a sore throat, I think I caught it.",
    ]
    choix = st.selectbox("Exemples", ["(écrire mon propre tweet)"] + exemples)
    texte = st.text_area("Tweet (en anglais)", value="" if choix.startswith("(") else choix, height=110)
    if st.button("Classer", type="primary"):
        if not texte.strip():
            st.warning("Écris un tweet.")
        elif not (MODELES / "distilbert_covid_symptoms").exists():
            st.error("Modèle manquant : models/distilbert_covid_symptoms/")
        else:
            with st.spinner("Inférence..."):
                p = classer_tweet(texte)
            etiquette = "Symptôme" if p[1] >= 0.5 else "Non-symptôme"
            st.markdown(f"### Résultat : **{etiquette}**")
            st.progress(float(p[1]), text=f"P(symptôme) = {p[1]:.2f}")
    st.info(
        "Attention : sur de vrais tweets France, la précision mesurée du modèle est de **12 %** "
        "(6 vrais sur 50 prédictions positives, IC 95 % : 5,6 % à 23,8 %). "
        "Le modèle prédit « symptôme » bien trop souvent."
    )

# ---------- onglet 3 : arbre ----------
with onglets[2]:
    st.subheader("Niveau d'alerte prévu à 7 jours")
    arbre = charger_arbre()
    c = charger_csv("member_c_integrated_results.csv")
    if arbre is None:
        st.error("Modèle manquant : models/decision_tree_final.pkl")
    else:
        defauts = {"adm_reelle": 5000.0, "prevision_J1": 5000.0, "tendance_7j": -0.1, "dsi_7j": 7.0, "vacc_complete_pour_100": 15.0}
        if c is not None:
            dates = c["date"].dt.date.tolist()
            jour = st.select_slider("Pré-remplir avec une date réelle", options=dates, value=dates[0])
            ligne = c[c["date"].dt.date == jour].iloc[0]
            defauts = {
                "adm_reelle": float(ligne["adm_reelle"]),
                "prevision_J1": float(ligne["adm_prevue"]),
                "tendance_7j": -0.1,
                "dsi_7j": float(ligne["dsi_7j"]),
                "vacc_complete_pour_100": float(ligne["vacc_complete_pour_100"]),
            }
            st.caption("La tendance sur 7 jours n'est pas dans le fichier exporté : réglable à la main ci-dessous.")

        g1, g2 = st.columns(2)
        adm = g1.number_input("Admissions hebdomadaires du jour", 0.0, 30000.0, defauts["adm_reelle"], 100.0)
        prev = g1.number_input("Prévision LSTM pour demain", 0.0, 30000.0, defauts["prevision_J1"], 100.0)
        tend = g1.slider("Tendance sur 7 jours (variation relative)", -0.6, 0.6, float(defauts["tendance_7j"]), 0.01)
        dsi = g2.slider("DSI sur 7 jours glissants (%)", 0.0, 30.0, float(defauts["dsi_7j"]), 0.1)
        vac = g2.slider("Vaccination complète (pour 100 hab.)", 0.0, 80.0, float(defauts["vacc_complete_pour_100"]), 0.1)

        X = pd.DataFrame([[adm, prev, tend, dsi, vac]], columns=FEATURES)
        niveau = int(arbre.predict(X)[0])
        st.markdown(f"### Niveau d'alerte à J+7 : :{COULEURS[niveau]}[**{NOMS_NIVEAUX[niveau]}**]")
        st.success(RECOMMANDATIONS[niveau])

        with st.expander("Règles de l'arbre et importance des variables"):
            from sklearn.tree import export_text

            st.code(export_text(arbre, feature_names=FEATURES))
            imp = pd.DataFrame({"Variable": FEATURES, "Importance": arbre.feature_importances_})
            st.bar_chart(imp.set_index("Variable"))
        st.caption(
            "Les niveaux (seuils 3000 et 6000 admissions/semaine) sont une convention, non une règle sanitaire officielle. "
            "Les recommandations sont indicatives."
        )

# ---------- onglet 4 : résultats ----------
with onglets[3]:
    st.subheader("Résultats clés")
    st.markdown(
        """
| Composant | Résultat |
|---|---|
| LSTM-delta, fenêtre de 63 jours | MAE 94,4 contre 196,3 pour Persistence |
| LSTM-delta, test global (207 jours) | MAE 151,6 contre 175,4 (gain modeste) |
| DistilBERT, test équilibré (80 tweets) | accuracy 0,80 ; rappel symptôme 0,90 |
| DistilBERT, tweets France réels | précision 12 % (6/50) |
| Corrélation DSI / hospitalisations | \\|r\\| ≤ 0,16 (lags 0 à 14 jours) |
| Arbre de décision | importance du DSI = 0 ; vaccination = proxy du temps |
"""
    )
    st.subheader("Limites")
    st.markdown(
        """
- Fenêtre commune de 63 jours seulement (56 observations), en phase de décroissance.
- Environ 7 tweets par jour en France : le DSI est très bruité.
- Classifieur entraîné sur un échantillon 50/50 alors que les tweets de symptômes sont rares : beaucoup de faux positifs.
- Seuils d'alerte conventionnels ; l'arbre reproduit cette convention.
- Résultat négatif assumé : aucun gain mesurable du signal Twitter.
"""
    )
