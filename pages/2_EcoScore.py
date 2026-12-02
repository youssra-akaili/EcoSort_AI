import streamlit as st
from design import charger_css

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EcoScore | EcoSort AI",
    page_icon="🌱",
    layout="wide"
)

charger_css()

# ==========================================
# 2. INFORMATIONS DES DECHETS
# ==========================================

DECHETS = {
    "cardboard": {
        "nom": "Carton 📦",
        "score": 85,
        "conseil": "Pliez les cartons pour réduire leur volume.",
        "tri": "Déposez les cartons propres et secs dans le circuit de collecte adapté.",
        "impact": "Le recyclage du carton permet de réutiliser les fibres de papier."
    },

    "glass": {
        "nom": "Verre 🍾",
        "score": 90,
        "conseil": "Videz les bouteilles et les bocaux avant de les déposer.",
        "tri": "Utilisez les points de collecte du verre disponibles dans votre commune.",
        "impact": "Le verre peut être recyclé pour fabriquer de nouveaux emballages."
    },

    "metal": {
        "nom": "Métal 🥫",
        "score": 88,
        "conseil": "Videz les canettes et les boîtes métalliques.",
        "tri": "Déposez les emballages métalliques dans la collecte adaptée.",
        "impact": "Le recyclage des métaux permet de récupérer des matières premières."
    },

    "paper": {
        "nom": "Papier 📄",
        "score": 80,
        "conseil": "Évitez de mélanger le papier propre avec des déchets alimentaires.",
        "tri": "Déposez le papier propre et sec dans une collecte dédiée.",
        "impact": "Le recyclage du papier permet de récupérer les fibres utilisables."
    },

    "plastic": {
        "nom": "Plastique 🧴",
        "score": 65,
        "conseil": "Privilégiez les objets réutilisables et limitez les plastiques jetables.",
        "tri": "Vérifiez les consignes locales : tous les plastiques ne suivent pas le même circuit.",
        "impact": "Certains plastiques peuvent être recyclés, selon leur composition et les installations disponibles."
    }
}

# ==========================================
# 3. TITRE
# ==========================================

st.title("🌱 EcoScore")

st.markdown(
    """
    ### Découvrez l'impact de vos gestes écologiques

    Consultez le score pédagogique de votre déchet
    et découvrez les bonnes pratiques de recyclage.
    """
)

st.divider()

# ==========================================
# 4. RECUPERER LA PREDICTION DU CNN V3
# ==========================================

categorie_predite = st.session_state.get(
    "categorie_predite"
)

confiance_prediction = st.session_state.get(
    "confiance_prediction"
)

categories = list(DECHETS.keys())

if categorie_predite in DECHETS:

    st.success(
        f"🤖 Notre CNN V3 a identifié : "
        f"**{DECHETS[categorie_predite]['nom']}**"
    )

    if confiance_prediction is not None:

        st.caption(
            f"Score du modèle : "
            f"{confiance_prediction:.2f}%"
        )

        if confiance_prediction < 60:
            st.warning(
                "La prédiction est incertaine. "
                "Vérifiez la catégorie avant de suivre les conseils."
            )

    index_defaut = categories.index(
        categorie_predite
    )

else:

    st.info(
        "Aucune prédiction disponible. "
        "Vous pouvez sélectionner manuellement "
        "une catégorie de déchet."
    )

    index_defaut = 0

# ==========================================
# 5. SELECTION DE LA CATEGORIE
# ==========================================

st.subheader("♻️ Catégorie de votre déchet")

categorie = st.selectbox(
    "Type de déchet",
    options=categories,
    index=index_defaut,
    format_func=lambda cle: DECHETS[cle]["nom"]
)

st.caption(
    "Vous pouvez modifier la catégorie si "
    "la prédiction de l'intelligence artificielle "
    "est incorrecte."
)

# ==========================================
# 6. CALCULER L'ECOSCORE
# ==========================================

if st.button(
    "🌍 Calculer mon EcoScore",
    type="primary",
    width="stretch"
):

    informations = DECHETS[categorie]

    score = informations["score"]

    st.divider()

    st.subheader("🌿 Votre EcoScore")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            label="Score écologique indicatif",
            value=f"{score}/100"
        )

        st.progress(score / 100)

    with col2:

        if score >= 80:

            st.success(
                "🌱 Cette catégorie présente un bon potentiel "
                "de valorisation dans des conditions adaptées."
            )

        else:

            st.warning(
                "♻️ Réduire et réutiliser ce type de déchet "
                "est particulièrement important."
            )

    # ======================================
    # 7. CONSEILS ECOLOGIQUES
    # ======================================

    st.divider()

    st.subheader("💡 Conseil écologique")

    st.info(
        informations["conseil"]
    )

    # ======================================
    # 8. CONSIGNES DE TRI
    # ======================================

    st.subheader("🗑️ Comment trier ce déchet ?")

    st.success(
        informations["tri"]
    )

    # ======================================
    # 9. IMPACT ENVIRONNEMENTAL
    # ======================================

    st.subheader("🌍 Pourquoi recycler ?")

    st.write(
        informations["impact"]
    )

    st.caption(
        "Les EcoScores sont des valeurs pédagogiques "
        "définies pour cette démonstration. "
        "Ils ne représentent pas une mesure scientifique "
        "de l'impact environnemental. "
        "Les consignes de tri peuvent varier selon la commune."
    )

# ==========================================
# 10. RETOUR VERS CLASSIFICATION
# ==========================================

st.divider()

if st.button(
    "🔍 Analyser un autre déchet",
    width="stretch"
):

    st.switch_page(
        "pages/1_Classification.py"
    )