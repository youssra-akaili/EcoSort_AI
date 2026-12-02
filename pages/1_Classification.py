import streamlit as st
import tensorflow as tf
import numpy as np
import hashlib

from PIL import Image
from pathlib import Path

from design import charger_css
from historique_db import enregistrer_analyse
from ecosort_suivi import enregistrer_observation


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Classification | EcoSort AI",
    page_icon="♻️",
    layout="wide"
)

charger_css()

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v3.keras"

IMG_SIZE = (160, 160)

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic"
]

NOMS_FR = {
    "cardboard": "Carton 📦",
    "glass": "Verre 🍾",
    "metal": "Métal 🥫",
    "paper": "Papier 📄",
    "plastic": "Plastique 🧴"
}


# ==========================================
# 2. CHARGEMENT DU MODELE CNN V3
# ==========================================

@st.cache_resource
def charger_modele():
    """
    Charge le modèle CNN V3 une seule fois.
    """
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================
# 3. INITIALISATION DE LA SESSION
# ==========================================

if "resultat_classification" not in st.session_state:
    st.session_state["resultat_classification"] = None

if "image_classification_id" not in st.session_state:
    st.session_state["image_classification_id"] = None


# ==========================================
# 4. INTERFACE PRINCIPALE
# ==========================================

st.title("🔍 Classification intelligente")

st.markdown(
    """
    ### Découvrez la catégorie de votre déchet

    Importez une image et laissez notre intelligence
    artificielle analyser votre déchet.
    """
)

st.divider()

image_upload = st.file_uploader(
    "📸 Importez une image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 5. GESTION DE L'IMAGE
# ==========================================

if image_upload is not None:

    # Lire le contenu de l'image
    image_bytes = image_upload.getvalue()

    # Identifiant unique basé sur le contenu
    image_id = hashlib.sha256(
        image_bytes
    ).hexdigest()

    # Vérifier si l'utilisateur a changé d'image
    if (
        st.session_state["image_classification_id"]
        != image_id
    ):

        st.session_state["image_classification_id"] = image_id

        # Effacer l'ancien résultat
        st.session_state["resultat_classification"] = None

        # Effacer les anciennes informations EcoScore
        st.session_state.pop(
            "categorie_predite",
            None
        )

        st.session_state.pop(
            "confiance_prediction",
            None
        )

        st.session_state.pop(
            "nom_dechet",
            None
        )

    # Ouvrir l'image
    try:
        image = Image.open(
            image_upload
        ).convert("RGB")

    except Exception:
        st.error(
            "Impossible d'ouvrir cette image. "
            "Veuillez choisir un fichier JPG ou PNG valide."
        )
        st.stop()

    # ======================================
    # 6. COLONNES PRINCIPALES
    # ======================================

    col1, col2 = st.columns([1, 1])

    # --------------------------------------
    # COLONNE GAUCHE : IMAGE
    # --------------------------------------

    with col1:

        st.image(
            image,
            caption="Image importée",
            width="stretch"
        )

    # --------------------------------------
    # COLONNE DROITE : ANALYSE IA
    # --------------------------------------

    with col2:

        st.subheader(
            "🧠 Analyse par intelligence artificielle"
        )

        bouton_analyse = st.button(
            "🚀 Analyser avec l'IA",
            type="primary",
            width="stretch"
        )

        # ==================================
        # 7. PREDICTION CNN V3
        # ==================================

        if bouton_analyse:

            with st.spinner(
                "Notre intelligence artificielle "
                "analyse votre image..."
            ):

                # Redimensionner l'image
                image_redimensionnee = image.resize(
                    IMG_SIZE
                )

                # Convertir en tableau NumPy
                image_array = np.array(
                    image_redimensionnee,
                    dtype=np.float32
                )

                # Ajouter la dimension batch
                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # IMPORTANT :
                # Le prétraitement est déjà intégré
                # dans le modèle CNN V3.
                # Ne pas diviser par 255 ici.

                # Charger le modèle
                modele = charger_modele()

                # Effectuer la prédiction
                predictions = modele.predict(
                    image_array,
                    verbose=0
                )

                # Scores des cinq catégories
                scores = predictions[0].tolist()

                # Meilleure catégorie
                indice = int(
                    np.argmax(scores)
                )

                categorie = CATEGORIES[indice]

                confiance = float(
                    scores[indice]
                ) * 100

                # ==================================
                # 8. ENREGISTRER LES RESULTATS
                # ==================================

                st.session_state[
                    "resultat_classification"
                ] = {
                    "categorie": categorie,
                    "confiance": confiance,
                    "scores": scores,
                    "image_id": image_id
                }

                # Données utilisées par EcoScore
                st.session_state[
                    "categorie_predite"
                ] = categorie

                st.session_state[
                    "confiance_prediction"
                ] = confiance

                st.session_state[
                    "nom_dechet"
                ] = NOMS_FR[categorie]

                # ==================================
                # 9. HISTORIQUE SQLITE
                # ==================================

                try:

                    enregistrer_analyse(
                        categorie=categorie,
                        confiance=confiance
                    )

                    st.session_state[
                        "historique_enregistre"
                    ] = True

                except Exception as erreur:

                    st.session_state[
                        "historique_enregistre"
                    ] = False

                    st.warning(
                        "La classification a réussi, "
                        "mais l'enregistrement dans "
                        "l'historique a échoué."
                    )

                    st.caption(str(erreur))

        # ==================================
        # 10. AFFICHAGE PERSISTANT DU RESULTAT
        # ==================================

        resultat = st.session_state.get(
            "resultat_classification"
        )

        if (
            resultat is not None
            and resultat.get("image_id") == image_id
        ):

            categorie = resultat["categorie"]

            confiance = resultat["confiance"]

            scores = resultat["scores"]

            st.success(
                "✅ Analyse terminée !"
            )

            st.markdown(
                "### ♻️ Déchet identifié"
            )

            st.markdown(
                f"## {NOMS_FR[categorie]}"
            )

            st.metric(
                label="Score de confiance du modèle",
                value=f"{confiance:.2f}%"
            )

            st.progress(
                min(
                    max(confiance / 100, 0.0),
                    1.0
                )
            )

            if confiance < 60:

                st.warning(
                    "⚠️ Le modèle est peu confiant. "
                    "Le résultat doit être vérifié."
                )

            st.info(
                "ℹ️ Cette classification est une estimation "
                "produite par notre CNN V3 (MobileNetV2). "
                "Elle peut contenir des erreurs."
            )

            # ==================================
            # 11. SCORES DES CINQ CATEGORIES
            # ==================================

            st.divider()

            st.markdown(
                "### 📊 Scores par catégorie"
            )

            st.caption(
                "Répartition des scores calculés "
                "par notre modèle CNN V3."
            )

            for i, categorie_nom in enumerate(CATEGORIES):

                score = float(
                    scores[i]
                ) * 100

                st.write(
                    f"**{NOMS_FR[categorie_nom]} : "
                    f"{score:.2f}%**"
                )

                st.progress(
                    min(
                        max(score / 100, 0.0),
                        1.0
                    )
                )

            # ==================================
            # 12. INTERPRETATION
            # ==================================

            st.divider()

            st.markdown(
                "### 💡 Interprétation du résultat"
            )

            if confiance >= 80:

                st.success(
                    "Le modèle attribue un score élevé "
                    "à cette catégorie. "
                    "Attention : cela ne garantit pas "
                    "que la prédiction soit correcte."
                )

            elif confiance >= 60:

                st.warning(
                    "Le modèle attribue un score modéré "
                    "à cette catégorie. "
                    "Une vérification est conseillée."
                )

            else:

                st.error(
                    "Le modèle est incertain. "
                    "Essayez une autre photographie "
                    "avec un meilleur éclairage."
                )

            # ==================================
            # 13. VERIFICATION POUR LE DASHBOARD
            # ==================================

            st.divider()
            st.subheader("✅ Confirmer la vraie catégorie")
            st.caption(
                "Facultatif : indiquez la vraie catégorie pour alimenter "
                "les matrices et graphiques du suivi interactif. "
                "Une prédiction seule ne permet pas de mesurer une erreur."
            )
            with st.form("confirmation_" + image_id):
                vraie_categorie = st.selectbox(
                    "Quelle est la vraie catégorie de cette image ?",
                    CATEGORIES,
                    format_func=lambda c: NOMS_FR[c],
                    index=CATEGORIES.index(categorie),
                )
                groupe_suivi = st.radio(
                    "Ajouter cette image au suivi :",
                    ["test", "validation"],
                    format_func=lambda g: "Test" if g == "test" else "Validation",
                    horizontal=True,
                    help="Une image ne peut appartenir qu'à un seul groupe."
                )
                confirmer = st.form_submit_button(
                    "💾 Confirmer et actualiser les statistiques",
                    use_container_width=True,
                )
            if confirmer:
                try:
                    enregistrer_observation(
                        image_id, vraie_categorie, categorie, groupe_suivi
                    )
                    st.success(
                        "Classification vérifiée enregistrée ! "
                        "Ouvrez Dashboard IA pour voir la mise à jour."
                    )
                except Exception as erreur:
                    st.error(f"Enregistrement impossible : {erreur}")

            # ==================================
            # 13. NAVIGATION VERS ECOSCORE
            # ==================================

            st.divider()

            st.markdown(
                "### 🌱 Découvrez votre EcoScore"
            )

            st.write(
                "Consultez les conseils écologiques "
                "adaptés à votre déchet."
            )

            if st.button(
                "🌍 Voir mon EcoScore",
                width="stretch",
                key="bouton_vers_ecoscore"
            ):

                # Conserver la catégorie et la confiance
                st.session_state[
                    "categorie_predite"
                ] = categorie

                st.session_state[
                    "confiance_prediction"
                ] = confiance

                st.session_state[
                    "nom_dechet"
                ] = NOMS_FR[categorie]

                # Ouvrir directement EcoScore
                st.switch_page(
                    "pages/2_EcoScore.py"
                )

        else:

            st.info(
                "Cliquez sur « Analyser avec l'IA » "
                "pour obtenir la catégorie du déchet."
            )


# ==========================================
# 14. MESSAGE SI AUCUNE IMAGE
# ==========================================

else:

    # Réinitialiser l'image courante
    st.session_state["image_classification_id"] = None

    st.session_state["resultat_classification"] = None

    st.info(
        "📸 Importez une image pour commencer "
        "la classification intelligente."
    )