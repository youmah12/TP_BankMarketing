# Bank Marketing · Streamlit

TP de classification sur la souscription à un dépôt à terme. L’application explore les données, compare trois modèles et estime la probabilité de souscription pour un profil saisi dans un formulaire.

## Lancement

Depuis le dossier du projet, avec Python installé, exécuter les commandes suivantes.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Dans **Apprentissage**, entraîner successivement la régression logistique, l’arbre de décision et la forêt aléatoire. Ouvrir **Évaluation** pour comparer les scores et les matrices de confusion. Dans **Prédiction**, sélectionner un modèle et remplir le formulaire. Les modèles sont conservés pendant la session Streamlit.

## Données

Le fichier `data/bank-full.csv` contient 45 211 observations. Le TP utilise sept variables explicatives et la cible `y`. Les trois modèles utilisent la même partition avec 80 % des observations pour l’entraînement et 20 % pour le test.

Source : S. Moro, P. Rita et P. Cortez, [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
