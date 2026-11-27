# Démo Projet 17 (Streamlit)

## 1. Organiser les fichiers
demo_projet17/
  app.py
  requirements.txt
  data/
    member_a_lstm_delta_integration.csv      (sortie du notebook A)
    member_c_integrated_results.csv          (sortie du notebook C)
  models/
    distilbert_covid_symptoms/               (dossier, sortie du notebook B)
    decision_tree_final.pkl                  (sortie du notebook C)

## 2. Installer et lancer
pip install -r requirements.txt
streamlit run app.py

Le navigateur s'ouvre sur http://localhost:8501.

## Notes
- Le fichier du notebook A peut s'appeler "member_a_lstm_delta_integration (1).csv" : renomme-le sans " (1)".
- Utilise la même version de scikit-learn que Kaggle si un avertissement apparait au chargement du .pkl.
- Sans le dossier DistilBERT, seul l'onglet "Tweet" est indisponible ; les autres marchent.
