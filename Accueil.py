
from pathlib import Path
from html import escape

import streamlit as st
from design import charger_css


# ============================================================
# CONFIGURATION GÉNÉRALE
# ============================================================

st.set_page_config(
    page_title="Accueil | EcoSort AI",
    page_icon="♻️",
    layout="wide"
)

charger_css()


# ============================================================
# INFORMATIONS DU PROJET
# ============================================================

PRECISION_MODELE = 83.15
NB_IMAGES_ENTRAINEMENT = 1671
NB_CATEGORIES = 5

NOM_EQUIPE = "Équipe EcoSort AI"
MATIERE = "Deep Learning"
ENCADRANT = "À renseigner"

NOM_MODELE = "CNN V3 — MobileNetV2"

BASE_DIR = Path(__file__).resolve().parent

HISTORIQUE_PATH = (
    BASE_DIR / "results" / "historique_v3.json"
)


# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================

def afficher_html(*parties):
    """
    Affiche du HTML sans indentation problématique.
    """
    contenu = "".join(parties)

    st.markdown(
        contenu,
        unsafe_allow_html=True
    )


@st.cache_data
def charger_historique(chemin):

    try:
        with open(chemin, "r", encoding="utf-8") as fichier:
            donnees = json.load(fichier)

        if isinstance(donnees, dict):
            return donnees

        return None

    except (OSError, ValueError):
        return None





# ============================================================
# CATÉGORIES DE DÉCHETS
# ============================================================

CATEGORIES = [
    (
        "🧴",
        "Plastique",
        "Bouteilles et emballages",
        "Bac jaune",
        "#FACC15"
    ),
    (
        "🍾",
        "Verre",
        "Bouteilles et bocaux",
        "Bac vert",
        "#4ADE80"
    ),
    (
        "📄",
        "Papier",
        "Feuilles et journaux",
        "Bac bleu",
        "#38BDF8"
    ),
    (
        "📦",
        "Carton",
        "Boîtes et emballages",
        "Bac bleu",
        "#38BDF8"
    ),
    (
        "🥫",
        "Métal",
        "Canettes et conserves",
        "Bac jaune",
        "#FACC15"
    )
]


# ============================================================
# DESIGN CSS
# ============================================================

st.markdown("""
<style>

/* FOND PRINCIPAL */

.stApp {
    background: linear-gradient(
        135deg,
        #071B25 0%,
        #103D3A 55%,
        #092A30 100%
    );

    color: white;
}


/* ESPACE SUPÉRIEUR */

[data-testid="stMainBlockContainer"] {
    padding-top: 5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1400px;
}


/* PAGE D'ACCUEIL */

.hero {
    text-align: center;
    padding: 30px 10px 32px;
    animation: fadeIn 0.8s ease-out;
}

.hero h1 {
    font-size: clamp(40px, 5vw, 70px);
    line-height: 1.25;
    color: #4ADE80;
    font-weight: 800;
    margin: 0 0 15px;
}

.hero-subtitle {
    font-size: clamp(18px, 2vw, 24px);
    color: #D1FAE5;
    margin-bottom: 13px;
}

.hero-description {
    font-size: clamp(15px, 1.5vw, 19px);
    color: #B6E5D5;
    line-height: 1.7;
}


@keyframes fadeIn {

    from {
        opacity: 0;
        transform: translateY(16px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }

}


/* TITRES DES SECTIONS */

.section-title {
    text-align: center;
    color: white;
    font-size: clamp(26px, 3vw, 35px);
    font-weight: 750;
    margin: 55px 0 10px;
}

.section-subtitle {
    text-align: center;
    color: #B6E5D5;
    font-size: 16px;
    margin-bottom: 26px;
}


/* STYLE COMMUN DES CARTES */

.stat-card,
.step-card,
.waste-card,
.ai-card {

    background: linear-gradient(
        145deg,
        rgba(36, 85, 79, 0.76),
        rgba(15, 52, 56, 0.9)
    );

    border: 1px solid rgba(74, 222, 128, 0.24);

    border-radius: 20px;

    transition:
        transform 0.25s,
        border-color 0.25s,
        box-shadow 0.25s;
}


/* EFFET AU SURVOL */

.stat-card:hover,
.step-card:hover,
.waste-card:hover {

    transform: translateY(-6px);

    border-color: #4ADE80;

    box-shadow: 0 12px 30px #0003;
}


/* STATISTIQUES */

.stat-card {
    text-align: center;
    padding: 25px 12px;
    min-height: 165px;
}

.stat-icon {
    font-size: 31px;
}

.stat-value {
    font-size: 35px;
    color: #4ADE80;
    font-weight: 800;
    margin: 8px 0;
}

.stat-label {
    color: #D1FAE5;
    font-size: 15px;
}


/* COMMENT ÇA MARCHE */

.step-card {
    text-align: center;
    padding: 25px 14px;
    min-height: 218px;
}

.step-icon {
    font-size: 42px;
}

.step-number {
    font-size: 13px;
    font-weight: 800;
    color: #4ADE80;
    margin-top: 12px;
}

.step-title {
    font-size: 20px;
    color: white;
    font-weight: 700;
    margin: 10px 0;
}

.step-description {
    font-size: 15px;
    line-height: 1.6;
    color: #D1FAE5;
}


/* CARTES DES DÉCHETS */

.waste-card {
    text-align: center;
    padding: 22px 8px;
    min-height: 232px;
    overflow: hidden;
}

.waste-icon {
    font-size: 40px;
}

.waste-name {
    font-size: 20px;
    font-weight: 750;
    color: white;
    margin: 12px 0 7px;
}

.waste-description {
    font-size: 13px;
    color: #D1FAE5;
    min-height: 42px;
}


/* BADGES DES POUBELLES */

.bin-badge {
    display: inline-block;
    margin-top: 10px;
    border: 1px solid;
    border-radius: 30px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 700;
}


/* MODÈLE IA */

.ai-card {
    padding: 27px 30px;
    margin: 20px 0;
}

.ai-card h3 {
    color: #4ADE80;
    margin: 0 0 15px;
    font-size: 23px;
}

.ai-card p {
    color: #D1FAE5;
    line-height: 1.75;
    margin: 8px 0;
}


/* BOUTONS */

div.stButton > button {

    background: linear-gradient(
        90deg,
        #16A34A,
        #059669
    );

    color: white;
    border: none;
    border-radius: 13px;
    font-weight: 700;
    padding: 12px;

    transition: transform 0.2s;
}

div.stButton > button:hover {

    background: linear-gradient(
        90deg,
        #22C55E,
        #10B981
    );

    color: white;
    transform: translateY(-2px);
}


/* PIED DE PAGE */

.ecosort-footer {

    text-align: center;
    padding: 30px 15px;
    margin-top: 60px;

    border-top: 1px solid #4ade8038;

    color: #A7CFC2;
    font-size: 14px;
    line-height: 1.9;
}

.ecosort-footer strong {
    color: #4ADE80;
}


/* RESPONSIVE */

@media (max-width: 768px) {

    [data-testid="stMainBlockContainer"] {
        padding: 4rem 1rem 2rem !important;
    }

    .hero {
        padding: 15px 4px 20px;
    }

    .section-title {
        margin-top: 35px;
    }

    .stat-card {
        min-height: 130px;
    }

    .stat-value {
        font-size: 27px;
    }

    .step-card {
        min-height: 180px;
    }

    .waste-card {
        min-height: 195px;
    }

    .ai-card {
        padding: 18px;
    }

}

</style>
""", unsafe_allow_html=True)


# ============================================================
# SECTION 1 : ACCUEIL
# ============================================================

afficher_html(
    '<div class="hero">',
    '<h1>♻️ EcoSort AI</h1>',
    '<div class="hero-subtitle">',
    'Triez intelligemment, protégez la planète.',
    '</div>',
    '<div class="hero-description">',
    'Une intelligence artificielle qui reconnaît vos déchets ',
    'à partir d’une photographie.',
    '</div>',
    '</div>'
)


# ============================================================
# SECTION 2 : STATISTIQUES
# ============================================================

STATISTIQUES = [
    (
        "🎯",
        f"{PRECISION_MODELE:.2f}%",
        "Exactitude sur le jeu de test"
    ),
    (
        "🖼️",
        f"{NB_IMAGES_ENTRAINEMENT:,}".replace(",", " "),
        "Images d'entraînement"
    ),
    (
        "♻️",
        str(NB_CATEGORIES),
        "Catégories de déchets"
    )
]


colonnes = st.columns(3, gap="medium")

for colonne, statistique in zip(colonnes, STATISTIQUES):

    icone, valeur, libelle = statistique

    with colonne:

        afficher_html(
            '<div class="stat-card">',
            f'<div class="stat-icon">{icone}</div>',
            f'<div class="stat-value">{valeur}</div>',
            f'<div class="stat-label">{libelle}</div>',
            '</div>'
        )


# ============================================================
# BOUTON COMMENCER L'ANALYSE
# ============================================================

st.write("")

if st.button(
    "🚀 Commencer l'analyse",
    use_container_width=True,
    type="primary"
):

    st.switch_page(
        "pages/1_Classification.py"
    )


# ============================================================
# SECTION 3 : COMMENT ÇA MARCHE ?
# ============================================================

afficher_html(
    '<div class="section-title">',
    '✨ Comment ça marche ?',
    '</div>',
    '<div class="section-subtitle">',
    'Trois étapes simples pour identifier vos déchets.',
    '</div>'
)


ETAPES = [
    (
        "📸",
        "01",
        "Prenez une photo",
        "Importez une image de votre déchet depuis votre appareil."
    ),
    (
        "🧠",
        "02",
        "Analyse par l’IA",
        "Notre modèle CNN V3 analyse l’image et prédit sa catégorie."
    ),
    (
        "♻️",
        "03",
        "Triez votre déchet",
        "Découvrez les conseils écologiques et les consignes de tri."
    )
]


colonnes = st.columns(3, gap="medium")

for colonne, etape in zip(colonnes, ETAPES):

    icone, numero, titre, description = etape

    with colonne:

        afficher_html(
            '<div class="step-card">',
            f'<div class="step-icon">{icone}</div>',
            f'<div class="step-number">ÉTAPE {numero}</div>',
            f'<div class="step-title">{titre}</div>',
            f'<div class="step-description">{description}</div>',
            '</div>'
        )


# ============================================================
# SECTION 4 : LES 5 CATÉGORIES DE DÉCHETS
# ============================================================

afficher_html(
    '<div class="section-title">',
    '♻️ Les 5 catégories de déchets',
    '</div>',
    '<div class="section-subtitle">',
    'Découvrez les matériaux reconnus par notre intelligence artificielle.',
    '</div>'
)


colonnes = st.columns(5, gap="small")

for colonne, categorie in zip(colonnes, CATEGORIES):

    icone, nom, description, bac, couleur = categorie

    with colonne:

        afficher_html(
            '<div class="waste-card">',
            f'<div class="waste-icon">{icone}</div>',
            f'<div class="waste-name">{nom}</div>',
            f'<div class="waste-description">{description}</div>',
            (
                f'<span class="bin-badge" '
                f'style="color:{couleur};border-color:{couleur}">'
                f'● {bac}'
                '</span>'
            ),
            '</div>'
        )


st.caption(
    "ℹ️ Les couleurs des bacs sont indicatives. "
    "Les consignes de tri peuvent varier selon la commune."
)


# ============================================================
# SECTION 5 : PRÉSENTATION DU MODÈLE IA
# ============================================================

afficher_html(
    '<div class="section-title">',
    '🧠 Le modèle IA',
    '</div>',
    '<div class="section-subtitle">',
    'Découvrez la technologie utilisée par EcoSort AI.',
    '</div>'
)


afficher_html(
    '<div class="ai-card">',
    f'<h3>🔬 {escape(NOM_MODELE)}</h3>',
    '<p>',
    'EcoSort AI utilise un réseau de neurones convolutif ',
    'basé sur l’architecture MobileNetV2.',
    '</p>',
    '<p>',
    'Grâce au <strong>Transfer Learning</strong>, ',
    'le modèle exploite des caractéristiques visuelles ',
    'apprises lors d’un pré-entraînement pour reconnaître ',
    'cinq catégories de déchets.',
    '</p>',
    '<p>',
    'Les images sont redimensionnées à ',
    '<strong>160 × 160 pixels</strong> ',
    'avant leur analyse.',
    '</p>',
    '</div>'
)



# ============================================================
# BOUTON DASHBOARD IA
# ============================================================

st.write("")

if st.button(
    "📊 Consulter le Dashboard IA",
    use_container_width=True
):

    st.switch_page(
        "pages/3_Dashboard_IA.py"
    )


# ============================================================
# SECTION 7 : PIED DE PAGE
# ============================================================

afficher_html(
    '<div class="ecosort-footer">',
    '<strong>♻️ EcoSort AI</strong>',
    '<div>',
    'Projet universitaire de classification intelligente ',
    'des déchets par Deep Learning.',
    '</div>',
    '<div>',
    f'👥 {escape(NOM_EQUIPE)}',
    '&nbsp; | &nbsp;',
    f'📚 {escape(MATIERE)}',
    '&nbsp; | &nbsp;',
    f'👨‍🏫 Encadrant : {escape(ENCADRANT)}',
    '</div>',
    '<div>',
    '© 2026 EcoSort AI — Projet académique',
    '</div>',
    '</div>'
)