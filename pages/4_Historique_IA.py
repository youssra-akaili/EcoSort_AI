import streamlit as st
import pandas as pd
import plotly.express as px

from historique_db import (
    recuperer_historique,
    supprimer_analyse,
    vider_historique,
)

from design import charger_css


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Historique IA | EcoSort AI",
    page_icon="📊",
    layout="wide",
)

charger_css()


# =====================================================
# DESIGN — THÈME ECOTECH SOMBRE
# =====================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 3.5rem;
        padding-bottom: 4rem;
    }

    .history-hero {
        text-align: center;
        padding: 30px 15px 40px;
    }

    .history-hero h1 {
        font-size: clamp(32px, 4vw, 48px);
        font-weight: 800;
        color: #4ADE80;
        margin-bottom: 12px;
    }

    .history-hero p {
        color: #D1FAE5;
        font-size: 17px;
    }

    .history-card {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(74,222,128,0.25);
        border-radius: 18px;
        padding: 25px 15px;
        text-align: center;
        min-height: 180px;
        transition: 0.3s;
    }

    .history-card:hover {
        transform: translateY(-5px);
        border-color: #4ADE80;
        box-shadow: 0 10px 25px rgba(74,222,128,0.12);
    }

    .history-icon {
        font-size: 32px;
        margin-bottom: 12px;
    }

    .history-value {
        color: #4ADE80;
        font-size: clamp(23px, 3vw, 35px);
        font-weight: 800;
    }

    .history-label {
        color: #D1FAE5;
        font-size: 14px;
        margin-top: 8px;
    }

    .section-title {
        color: #FFFFFF;
        font-size: 27px;
        font-weight: 700;
        margin-top: 45px;
        margin-bottom: 20px;
    }

    .history-info {
        padding: 18px;
        border-radius: 12px;
        background: rgba(74,222,128,0.08);
        border: 1px solid rgba(74,222,128,0.20);
        color: #D1FAE5;
        margin: 20px 0;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 15px;
        overflow: hidden;
    }

    @media (max-width: 768px) {
        .history-card {
            min-height: 145px;
        }

        .history-hero {
            padding: 20px 5px;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# CONSTANTES
# =====================================================

COULEURS = {
    "Plastique": "#38BDF8",
    "Verre": "#4ADE80",
    "Papier": "#FBBF24",
    "Carton": "#FB923C",
    "Métal": "#A78BFA",
}

TRADUCTIONS = {
    "plastic": "Plastique",
    "glass": "Verre",
    "paper": "Papier",
    "cardboard": "Carton",
    "metal": "Métal",
}


# =====================================================
# FONCTIONS
# =====================================================

def afficher_carte(icone, valeur, titre):

    st.markdown(
        f"""
        <div class="history-card">
            <div class="history-icon">{icone}</div>
            <div class="history-value">{valeur}</div>
            <div class="history-label">{titre}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def traduire_categorie(categorie):

    categorie = str(categorie).strip()

    return TRADUCTIONS.get(
        categorie.lower(),
        categorie
    )


def creer_dataframe(donnees):

    df = pd.DataFrame(donnees)

    if df.empty:
        return df

    # Conserver les catégories originales pour la base
    df["categorie"] = (
        df["categorie"]
        .astype(str)
        .apply(traduire_categorie)
    )

    # Conversion des scores
    df["confiance"] = pd.to_numeric(
        df["confiance"],
        errors="coerce",
    )

    # Conversion des dates
    df["date_analyse"] = pd.to_datetime(
        df["date_analyse"],
        errors="coerce",
    )

    return df


def preparer_export_csv(df_export):

    """
    Prépare un CSV compatible avec Excel en français.

    - Séparateur : point-virgule
    - Décimales : virgule
    - Encodage : UTF-8 avec BOM
    - Dates : JJ/MM/AAAA HH:MM:SS
    """

    export = df_export.copy()

    # Catégories en français
    export["categorie"] = (
        export["categorie"]
        .apply(traduire_categorie)
    )

    # Arrondir les scores
    export["confiance"] = (
        pd.to_numeric(
            export["confiance"],
            errors="coerce",
        )
        .round(2)
    )

    # Format des dates
    export["date_analyse"] = (
        pd.to_datetime(
            export["date_analyse"],
            errors="coerce",
        )
        .dt.strftime("%d/%m/%Y %H:%M:%S")
    )

    # Noms des colonnes
    export = export.rename(
        columns={
            "id": "ID",
            "categorie": "Catégorie",
            "confiance": "Confiance (%)",
            "date_analyse": "Date de l'analyse",
        }
    )

    # Ordre des colonnes
    export = export[
        [
            "ID",
            "Catégorie",
            "Confiance (%)",
            "Date de l'analyse",
        ]
    ]

    # Génération du CSV
    csv = export.to_csv(
        index=False,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
    )

    return csv.encode("utf-8-sig")


# =====================================================
# TITRE
# =====================================================

st.markdown(
    """
    <div class="history-hero">
        <h1>📊 Historique des analyses IA</h1>
        <p>
            Explorez les prédictions réalisées par EcoSort AI,
            suivez les statistiques et consultez vos résultats.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# CHARGEMENT DES DONNÉES
# =====================================================

donnees = recuperer_historique()

df = creer_dataframe(donnees)


# =====================================================
# CAS : AUCUNE ANALYSE
# =====================================================

if df.empty:

    st.info(
        "Aucune analyse enregistrée pour le moment. "
        "Commencez par classifier un déchet."
    )

    if st.button(
        "🚀 Effectuer une première analyse",
        use_container_width=True,
    ):

        st.switch_page("pages/1_Classification.py")

    st.stop()


# =====================================================
# STATISTIQUES
# =====================================================

total_analyses = len(df)

confiance_moyenne = df["confiance"].mean()

categorie_dominante = (
    df["categorie"].value_counts().idxmax()
)

nombre_categories = df["categorie"].nunique()


st.markdown(
    '<div class="section-title">📌 Vue d’ensemble</div>',
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)


with col1:

    afficher_carte(
        "📷",
        total_analyses,
        "Analyses réalisées",
    )


with col2:

    afficher_carte(
        "🎯",
        f"{confiance_moyenne:.1f} %",
        "Confiance moyenne",
    )


with col3:

    afficher_carte(
        "♻️",
        categorie_dominante,
        "Catégorie la plus détectée",
    )


with col4:

    afficher_carte(
        "🧩",
        f"{nombre_categories}/5",
        "Catégories détectées",
    )


# =====================================================
# FILTRES
# =====================================================

st.markdown(
    '<div class="section-title">🔍 Explorer les analyses</div>',
    unsafe_allow_html=True,
)

col_filtre1, col_filtre2 = st.columns(2)


with col_filtre1:

    categories = [
        "Toutes",
        *sorted(df["categorie"].unique().tolist()),
    ]

    categorie_selectionnee = st.selectbox(
        "Catégorie",
        categories,
    )


with col_filtre2:

    recherche_date = st.text_input(
        "Rechercher une date",
        placeholder="Exemple : 2026-11-11",
    )


df_filtre = df.copy()


if categorie_selectionnee != "Toutes":

    df_filtre = df_filtre[
        df_filtre["categorie"]
        == categorie_selectionnee
    ]


if recherche_date.strip():

    df_filtre = df_filtre[
        df_filtre["date_analyse"]
        .dt.strftime("%Y-%m-%d %H:%M:%S")
        .str.contains(
            recherche_date.strip(),
            case=False,
            na=False,
            regex=False,
        )
    ]


st.caption(
    f"{len(df_filtre)} analyse(s) affichée(s) "
    f"sur {total_analyses}."
)


# =====================================================
# GRAPHIQUES
# =====================================================

st.markdown(
    '<div class="section-title">📈 Visualisation des résultats</div>',
    unsafe_allow_html=True,
)


if df_filtre.empty:

    st.warning(
        "Aucune analyse ne correspond aux filtres sélectionnés."
    )

else:

    col_graph1, col_graph2 = st.columns(2)


    # -------------------------------------------------
    # GRAPHIQUE 1 : RÉPARTITION PAR CATÉGORIE
    # -------------------------------------------------

    with col_graph1:

        st.subheader("♻️ Répartition par catégorie")

        repartition = (
            df_filtre["categorie"]
            .value_counts()
            .reset_index()
        )

        repartition.columns = [
            "Catégorie",
            "Nombre",
        ]

        fig_categories = px.bar(
            repartition,
            x="Catégorie",
            y="Nombre",
            color="Catégorie",
            color_discrete_map=COULEURS,
            text="Nombre",
        )

        fig_categories.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=350,
            margin=dict(
                l=10,
                r=10,
                t=20,
                b=10,
            ),
        )

        st.plotly_chart(
            fig_categories,
            use_container_width=True,
        )


    # -------------------------------------------------
    # GRAPHIQUE 2 : ÉVOLUTION DES ANALYSES
    # -------------------------------------------------

    with col_graph2:

        st.subheader("📅 Évolution des analyses")

        evolution = df_filtre.copy()

        evolution = evolution.dropna(
            subset=["date_analyse"]
        )

        if evolution.empty:

            st.info(
                "Aucune date valide disponible."
            )

        else:

                      # Regrouper les analyses par jour
            evolution["Jour"] = (
                evolution["date_analyse"]
                .dt.normalize()
            )

            evolution = (
                evolution.groupby("Jour")
                .size()
                .reset_index(name="Analyses")
                .sort_values("Jour")
            )

            # Création du graphique
            fig_evolution = px.line(
                evolution,
                x="Jour",
                y="Analyses",
                markers=True,
            )

            # Conserver les couleurs du thème
            fig_evolution.update_traces(
                line_color="#4ADE80",
                line_width=3,
                marker=dict(
                    size=10,
                    color="#4ADE80",
                ),
            )

            # Corriger l'affichage des dates
            fig_evolution.update_xaxes(
                type="date",
                tickformat="%d/%m/%Y",
                tickangle=-30,
                title_text="Jour",
            )

            fig_evolution.update_yaxes(
                title_text="Analyses",
                rangemode="tozero",
                dtick=1,
            )

            fig_evolution.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=350,
                margin=dict(
                    l=10,
                    r=10,
                    t=20,
                    b=10,
                ),
            )

            st.plotly_chart(
                fig_evolution,
                use_container_width=True,
            )


# =====================================================
# TABLEAU HISTORIQUE
# =====================================================

st.markdown(
    '<div class="section-title">📋 Historique détaillé</div>',
    unsafe_allow_html=True,
)


if df_filtre.empty:

    st.info(
        "Aucun résultat à afficher."
    )

else:

    tableau = df_filtre.copy()

    tableau["date_analyse"] = (
        tableau["date_analyse"]
        .dt.strftime("%d/%m/%Y %H:%M:%S")
    )

    tableau["confiance"] = (
        tableau["confiance"]
        .round(2)
    )

    tableau = tableau.rename(
        columns={
            "id": "ID",
            "categorie": "Catégorie",
            "confiance": "Confiance",
            "date_analyse": "Date",
        }
    )

    st.dataframe(
        tableau[
            [
                "ID",
                "Date",
                "Catégorie",
                "Confiance",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Confiance": st.column_config.NumberColumn(
                "Confiance (%)",
                format="%.2f %%",
            )
        },
    )


# =====================================================
# EXPORT CSV CORRIGÉ
# =====================================================

st.markdown(
    '<div class="section-title">📥 Exporter les données</div>',
    unsafe_allow_html=True,
)


if not df_filtre.empty:

    csv = preparer_export_csv(df_filtre)

    st.download_button(
        label="📥 Télécharger l'historique CSV",
        data=csv,
        file_name="EcoSort_AI_Historique.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.caption(
        "Export compatible avec Excel en français : "
        "séparateur point-virgule, décimales avec virgule."
    )


# =====================================================
# SUPPRESSION
# =====================================================

st.markdown(
    '<div class="section-title">🗑️ Gestion de l’historique</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="history-info">
        Les suppressions sont définitives.
        Exportez votre historique avant de supprimer des données
        si vous souhaitez en conserver une copie.
    </div>
    """,
    unsafe_allow_html=True,
)


col_delete1, col_delete2 = st.columns(2)


with col_delete1:

    st.subheader("Supprimer une analyse")

    ids_disponibles = df["id"].tolist()

    analyse_id = st.selectbox(
        "Sélectionner l'identifiant",
        ids_disponibles,
    )

    if st.button(
        "🗑️ Supprimer cette analyse",
        use_container_width=True,
    ):

        supprimer_analyse(int(analyse_id))

        st.success(
            "Analyse supprimée avec succès."
        )

        st.rerun()


with col_delete2:

    st.subheader("Vider tout l'historique")

    confirmation = st.checkbox(
        "Je confirme vouloir supprimer toutes les analyses."
    )

    if st.button(
        "⚠️ Vider l'historique",
        disabled=not confirmation,
        use_container_width=True,
    ):

        vider_historique()

        st.success(
            "L'historique a été vidé."
        )

        st.rerun()


# =====================================================
# PIED DE PAGE
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#94A3B8;
        padding:20px;
        font-size:13px;
    ">
        ♻️ EcoSort AI — Historique intelligent des déchets<br>
        Projet universitaire de Deep Learning
    </div>
    """,
    unsafe_allow_html=True,
)