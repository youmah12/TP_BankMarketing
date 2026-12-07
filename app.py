# Importation de la bibliothèque Streamlit
import streamlit as st
import pandas as pd 
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# EXO 5 et 6 : modèles et mesures de performance
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, confusion_matrix

# Chargement des données pour toutes les pages
df = pd.read_csv("data/bank-full.csv", sep=";")

# Sélection des 8 variables 
df = df[["age", "job", "marital", "education",
         "balance", "housing", "loan", "y"]]

# EXO 4 : Prétraitement des données

# 1. Sélection des 7 variables explicatives
X = df[["age", "job", "marital", "education",
        "balance", "housing", "loan"]]

# 2. Sélection de la variable cible
y = df["y"]

# 3. Transformation de la variable cible en valeurs numériques
# yes devient 1 et no devient 0
y = y.map({"yes": 1, "no": 0})

# Identification des variables numériques
variables_numeriques = ["age", "balance"]

# Identification des variables catégorielles
variables_categorielles = ["job", "marital", "education",
                           "housing", "loan"]

# 4 et 5. Encodage et normalisation des variables
preprocessor = ColumnTransformer(
    transformers=[

        # Normalisation des variables numériques
        ("num", StandardScaler(), variables_numeriques),

        # Encodage des variables catégorielles
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         variables_categorielles)
    ]
)

# 6. Séparation des données d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# On garde les modèles en mémoire quand on change de page.
if "modeles" not in st.session_state:
    st.session_state.modeles = {}

modeles = st.session_state.modeles

# EXO 1 : menu de l'application


# Titre principal de l'application
st.title("Bank Marketing - Machine Learning")

# Création du menu latéral
menu = st.sidebar.radio( #permet d'afficher des éléments dans la barre latérale.
    "Menu principal",
    ["Accueil", "Données", "Visualisation",
     "Apprentissage", "Évaluation", "Prédiction"]
)

# Affichage de la page d'accueil
if menu == "Accueil":
    st.header("Accueil")
    st.write("Bienvenue dans notre application de prédiction bancaire.")
    st.markdown("Cette application permet de :")
    st.markdown("- Explorer les données bancaires")
    st.markdown("- Visualiser les données")
    st.markdown("- Entraîner des modèles de Machine Learning")
    st.markdown("- Prédire la souscription d'un client")

    
# Affichage de la page des données
elif menu == "Données":
    st.header("Exploration des données")
# Affichage des 10 premières lignes
    st.dataframe(df.head(10))

# Affichage du nombre de lignes et de colonnes
    st.subheader("Dimensions du jeu de données")

    st.metric("Nombre de lignes", df.shape[0])
    st.metric("Nombre de colonnes", df.shape[1])
    
# Affichage des statistiques descriptives
    st.subheader("Statistiques descriptives")

    st.dataframe(df.describe())
    
# Vérification des valeurs manquantes
    st.subheader("Valeurs manquantes")

    st.dataframe(df.isnull().sum())
    
# Filtrage des clients selon leur âge
    st.subheader("Filtre selon l'âge")

# Récupération de l'âge minimum et maximum
    age_min = int(df["age"].min())
    age_max = int(df["age"].max())

# Création du curseur de sélection
    age = st.slider(
        "Sélectionnez un intervalle d'âge",
        age_min,
        age_max,
        (age_min, age_max)
    )

 # Filtrage des données
    df_filtre = df[
        (df["age"] >= age[0]) &
        (df["age"] <= age[1])
    ]

# Affichage des données filtrées
    st.dataframe(df_filtre)
    
# Q1: 45 211 clients.
# Q2: var_num: age, balance; var_cat:job,marital, education,housing, loan; var_cible:y
# Q3:
    # Calcul du pourcentage de clients ayant souscrit
    pourcentage = (df["y"] == "yes").mean() * 100

    # Affichage du résultat
    st.metric("Pourcentage de souscription", f"{pourcentage:.2f}%")
    

# Affichage de la page de visualisation
elif menu == "Visualisation":
    st.header("Visualisation des données")
    
    # 1. Distribution des souscriptions
    st.subheader("Distribution des souscriptions")

    # Création du diagramme circulaire
    fig1 = px.pie(
        df,
        names="y",
        title="Répartition des souscriptions"
    )

    # Affichage du graphique
    st.plotly_chart(fig1)


    # 2. Distribution de l'âge des clients
    st.subheader("Distribution de l'âge des clients")

    # Création de l'histogramme
    fig2 = px.histogram(
        df,
        x="age",
        nbins=30,
        title="Répartition des clients selon leur âge"
    )

    # Affichage du graphique
    st.plotly_chart(fig2)


    # 3. Taux de souscription par profession
    st.subheader("Taux de souscription par profession")

    # Création d'une copie des données
    df_temp = df.copy()

    # Transformation de yes en 1 et no en 0
    df_temp["y"] = df_temp["y"].map({"yes": 1, "no": 0})

    # Regroupement par profession et calcul du pourcentage
    taux = df_temp.groupby("job")["y"].mean() * 100

    # Transformation du résultat en DataFrame
    taux = taux.reset_index()

    # Création du diagramme en barres
    fig3 = px.bar(
        taux,
        x="job",
        y="y",
        title="Taux de souscription par profession",
        labels={
            "job": "Profession",
            "y": "Taux de souscription (%)"
        }
    )

    # Affichage du graphique
    st.plotly_chart(fig3)


    # 4. Distribution du solde bancaire selon la souscription
    st.subheader("Solde bancaire selon la souscription")

    # Création de la boîte à moustaches
    fig4 = px.box(
        df,
        x="y",
        y="balance",
        color="y",
        title="Distribution du solde bancaire selon la souscription",
        labels={
            "y": "Souscription",
            "balance": "Solde bancaire"
        }
    )

    # Affichage du graphique
    st.plotly_chart(fig4)
    
    
# EXO 5 : Apprentissage automatique
elif menu == "Apprentissage":
    st.header("Apprentissage automatique")
    st.write("Choisis un modèle, règle son paramètre puis lance l'entraînement.")

    choix = st.selectbox("Modèle", [
        "Régression logistique", "Arbre de décision", "Forêt aléatoire"
    ])

    # Chaque modèle a son propre paramètre.
    if choix == "Régression logistique":
        C = st.slider("Paramètre C", 0.1, 10.0, 1.0, 0.1)
        classificateur = LogisticRegression(C=C, max_iter=1000)

    elif choix == "Arbre de décision":
        profondeur = st.slider("Profondeur maximale", 1, 30, 10)
        classificateur = DecisionTreeClassifier(max_depth=profondeur, random_state=42)

    else:
        arbres = st.slider("Nombre d'arbres", 10, 200, 100, 10)
        classificateur = RandomForestClassifier(n_estimators=arbres, random_state=42)

    if st.button("Entraîner le modèle"):
        with st.spinner("Entraînement en cours..."):
            # Le pipeline prépare les données puis entraîne le modèle.
            # Seules les données d'entraînement servent à apprendre.
            model = Pipeline([
                ("preparation", preprocessor),
                ("classification", classificateur)
            ])
            model.fit(X_train, y_train)
            modeles[choix] = model

        st.success("Entraînement terminé !")

    if modeles:
        st.write("Modèles entraînés : " + ", ".join(modeles))
    st.caption("Pour comparer les trois modèles, entraîne-les chacun à leur tour.")

# EXO 6 : Évaluation des modèles
elif menu == "Évaluation":
    st.header("Évaluation des modèles")

    if not modeles:
        st.info("Entraîne d'abord un modèle dans la page Apprentissage.")
    else:
        resultats = []

        # Tous les modèles sont évalués sur les mêmes clients.
        for nom, model in modeles.items():
            prediction = model.predict(X_test)

            # La classe 1 correspond aux clients qui ont souscrit.
            resultats.append({
                "Modèle": nom,
                "Accuracy": accuracy_score(y_test, prediction),
                "Precision": precision_score(y_test, prediction, zero_division=0),
                "Recall": recall_score(y_test, prediction, zero_division=0),
                "F1-score": f1_score(y_test, prediction, zero_division=0)
            })

        tableau = pd.DataFrame(resultats)
        st.dataframe(tableau.round(4), hide_index=True)

        # Comparaison graphique des quatre scores
        fig = px.bar(tableau, x="Modèle",
                     y=["Accuracy", "Precision", "Recall", "F1-score"],
                     barmode="group", range_y=[0, 1],
                     labels={"value": "Score", "variable": "Mesure"})
        st.plotly_chart(fig)

        if len(modeles) < 3:
            st.info("Entraîne les autres modèles pour compléter la comparaison.")
        else:
            # On cherche la ligne qui contient le meilleur score.
            meilleur_acc = tableau.loc[tableau["Accuracy"].idxmax(), "Modèle"]
            meilleur_f1 = tableau.loc[tableau["F1-score"].idxmax(), "Modèle"]
            st.write("Meilleure accuracy :", meilleur_acc)
            st.write("Meilleur F1-score :", meilleur_f1)
            st.write("La majorité des clients ne souscrivent pas. Un modèle qui répond "
                     "toujours non aurait une accuracy élevée sans détecter un seul souscripteur.")
            st.write("Pour équilibrer la précision et le rappel, je retiens le modèle "
                     "qui obtient le meilleur F1-score :", meilleur_f1)

        # Les lignes représentent la réalité et les colonnes la prédiction.
        st.subheader("Matrice de confusion")
        nom = st.selectbox("Modèle à examiner", list(modeles))
        prediction = modeles[nom].predict(X_test)
        matrice = confusion_matrix(y_test, prediction, labels=[0, 1])
        fig = px.imshow(matrice, text_auto=True, color_continuous_scale="Blues",
                        x=["Non", "Oui"], y=["Non", "Oui"],
                        labels={"x": "Prédiction", "y": "Classe réelle", "color": "Clients"})
        st.plotly_chart(fig)

# EXO 7 : Prédiction pour un nouveau client
else:
    st.header("Prédiction d'un nouveau client")

    if not modeles:
        st.info("Entraîne d'abord un modèle dans la page Apprentissage.")
    else:
        nom = st.selectbox("Modèle à utiliser", list(modeles))
        model = modeles[nom]

        # Le formulaire reprend les sept variables explicatives.
        with st.form("client"):
            age = st.number_input("Âge", min_value=18, value=35)
            job = st.selectbox("Profession", sorted(df["job"].unique()))
            marital = st.selectbox("Situation matrimoniale", sorted(df["marital"].unique()))
            education = st.selectbox("Niveau d'études", sorted(df["education"].unique()))
            balance = st.number_input("Solde bancaire (€)", value=2500)
            housing = st.selectbox("Crédit immobilier", ["Non", "Oui"])
            loan = st.selectbox("Prêt personnel", ["Non", "Oui"])
            valider = st.form_submit_button("Prédire")

        if valider:
            # On reprend les noms et les valeurs utilisés dans le CSV.
            client = pd.DataFrame([{
                "age": age, "job": job, "marital": marital,
                "education": education, "balance": balance,
                "housing": "yes" if housing == "Oui" else "no",
                "loan": "yes" if loan == "Oui" else "no"
            }])

            # La colonne 1 donne la probabilité de souscrire.
            classe = model.predict(client)[0]
            probabilite = model.predict_proba(client)[0, 1]
            st.metric("Souscription prédite", "Oui" if classe == 1 else "Non")
            st.metric("Probabilité de souscription", f"{probabilite:.2%}")
