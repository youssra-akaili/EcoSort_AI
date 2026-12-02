"""EcoSort AI - Dashboard compact des classifications vérifiées."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ecosort_suivi import lire_observations

KEYS = ["cardboard", "glass", "metal", "paper", "plastic"]
NAMES = ["Carton", "Verre", "Métal", "Papier", "Plastique"]
ICONS = ["📦", "🍾", "🥫", "📄", "🧴"]
BG = "#102b30"
FG = "#eaf7f5"
GREEN = "#2bd6aa"
RED = "#fb7185"

st.set_page_config(page_title="Dashboard IA | EcoSort AI", page_icon="📊", layout="wide")
st.markdown("""
<style>
@keyframes ecoFadeUp {from {opacity:0;transform:translateY(14px)} to {opacity:1;transform:translateY(0)}}
[data-testid="stMetric"] {animation:ecoFadeUp .65s ease-out both;transition:transform .2s ease,box-shadow .2s ease}
[data-testid="stMetric"]:hover {transform:translateY(-4px);box-shadow:0 10px 22px rgba(30,210,165,.15)}
[data-testid="stPlotlyChart"], [data-testid="stPyplotGlobalUseContainerWidth"], [data-testid="stImage"] {animation:ecoFadeUp .6s ease-out both}
@media (prefers-reduced-motion:reduce) {*,*::before,*::after {animation:none!important;transition:none!important}}
.stApp {background:linear-gradient(140deg,#102c30 0%,#08242a 100%);color:#eaf7f5}
.block-container {max-width:1150px;padding-top:1.5rem;padding-bottom:2rem}
h1,h2,h3 {color:#f2fffc!important;letter-spacing:-.025em}
h1 {font-size:2rem!important}
h2 {font-size:1.3rem!important}
[data-testid="stMetric"] {background:#153b3e;border:1px solid #28605e;border-radius:14px;padding:12px 16px;min-height:104px}
[data-testid="stMetricLabel"] {color:#b9dad5!important}
[data-testid="stMetricValue"] {color:white!important;font-size:1.65rem!important}
.stButton>button {background:#119e82!important;color:white!important;border:0;border-radius:10px!important}
[data-testid="stTabs"] button {font-weight:650}
[data-testid="stAlert"] {border-radius:12px}
div[data-testid="stDataFrame"] {border-radius:12px;overflow:hidden}
.hero {background:linear-gradient(110deg,#15534c,#12353d);border:1px solid #2e7770;border-radius:16px;padding:20px 24px;margin-bottom:14px}
.hero .tag {font-size:.8rem;color:#9af4d8;font-weight:700;letter-spacing:.1em}
.hero .title {font-size:2rem;font-weight:800;color:#fff;margin:6px 0}
.hero .subtitle {font-size:.98rem;color:#c8e6df}
</style>
""", unsafe_allow_html=True)

# En-tête identique à la page Classification : grand titre et sous-titre animés.
st.markdown("""<style>
[data-testid="stHeadingWithActionElements"] h1,
[data-testid="stHeadingWithActionElements"] h2 {animation:ecoFadeUp .7s ease-out both}
</style>""", unsafe_allow_html=True)
st.title("📊 Dashboard IA")
st.header("Analyse des performances de notre intelligence artificielle")
st.write("Suivez les résultats de MobileNetV2, visualisez les prédictions et découvrez comment votre modèle évolue après chaque classification confirmée.")
st.divider()

head, refresh = st.columns([5, 1], vertical_alignment="center")
with head:
    st.caption("Données interactives · Ces chiffres ne remplacent pas l'évaluation officielle TrashNet.")
with refresh:
    if st.button("↻ Actualiser", use_container_width=True):
        st.rerun()

try:
    data = lire_observations()
    if not isinstance(data, list):
        raise ValueError("Le fichier JSON doit contenir une liste.")
except (OSError, ValueError, TypeError) as e:
    st.error(f"Lecture du suivi impossible : {e}")
    st.stop()

observations = [
    x for x in data
    if isinstance(x, dict) and x.get("reelle") in KEYS and x.get("predite") in KEYS
]
# Le fichier peut remplacer une observation existante; afficher le suivi actuellement enregistré.
observations.sort(key=lambda x: (str(x.get("date", "")), str(x.get("image_id", ""))))
matrix = np.zeros((5, 5), dtype=int)
for row in observations:
    matrix[KEYS.index(row["reelle"]), KEYS.index(row["predite"])] += 1

total = len(observations)
correct = int(np.trace(matrix))
wrong = total - correct
accuracy = 100 * correct / total if total else 0.0

a, b, c, d = st.columns(4)
a.metric("🎯 Accuracy observée", f"{accuracy:.1f}%" if total else "—")
b.metric("🖼️ Images vérifiées", total)
c.metric("✅ Correctes", correct)
d.metric("⚠️ Incorrectes", wrong)

if not total:
    st.info("Ajoutez une image dans **Classification**, puis confirmez sa vraie catégorie pour alimenter le Dashboard.")
else:
    st.progress(correct / total, text=f"{correct} bonnes prédictions sur {total} images vérifiées")

def make_axes():
    fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=115)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#386268")
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(axis="y", alpha=.13, color="white")
    ax.set_axisbelow(True)
    return fig, ax

st.markdown("### 📊 Visualisations")
tab1, tab2, tab3 = st.tabs(["🧩 Matrice", "📊 Par catégorie", "📈 Accuracy"])

with tab1:
    if total:
        col_chart, col_help = st.columns([3, 1], vertical_alignment="top")
        with col_chart:
            fig, ax = make_axes()
            cmap = LinearSegmentedColormap.from_list("eco", ["#183b44", "#147f7a", "#2bd6aa"])
            ax.grid(False)
            ax.imshow(matrix, cmap=cmap, vmin=0, aspect="equal")
            ax.set_xticks(range(5), NAMES, rotation=20, ha="right")
            ax.set_yticks(range(5), NAMES)
            ax.set_xlabel("Prédiction")
            ax.set_ylabel("Réalité")
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                            color="white", fontsize=10, fontweight="bold")
            fig.tight_layout(pad=1.2)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with col_help:
            st.markdown("**Comment la lire ?**")
            st.write("La **diagonale** indique les bonnes prédictions.")
            st.write("Les cases **hors diagonale** indiquent les erreurs.")
            st.caption("Lignes : vraie catégorie. Colonnes : catégorie prédite.")
    else:
        st.info("Aucune matrice disponible.")

with tab2:
    if total:
        col_chart, col_help = st.columns([3, 1], vertical_alignment="top")
        with col_chart:
            support = matrix.sum(axis=1)
            good = np.diag(matrix)
            bad = support - good
            fig, ax = make_axes()
            x = np.arange(5)
            ax.bar(x, good, width=.54, color=GREEN, label="Correctes")
            ax.bar(x, bad, width=.54, bottom=good, color=RED, label="Incorrectes")
            ax.set_xticks(x, NAMES)
            ax.set_ylabel("Images")
            ax.yaxis.get_major_locator().set_params(integer=True)
            ax.set_ylim(0, max(1.5, float(max(support)) * 1.3))
            for i, value in enumerate(support):
                if value:
                    ax.text(i, value+.07, str(value), color=FG, ha="center", fontsize=9)
            ax.legend(loc="upper left", facecolor=BG, edgecolor="#386268", labelcolor=FG, fontsize=8)
            fig.tight_layout(pad=1.2)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with col_help:
            st.markdown("**Lecture rapide**")
            st.markdown("🟢 **Vert** : bonnes prédictions")
            st.markdown("🔴 **Rose** : erreurs")
            st.caption("Les groupes sont définis par la catégorie réelle.")
    else:
        st.info("Aucune donnée à afficher.")

with tab3:
    if total:
        col_chart, col_help = st.columns([3, 1], vertical_alignment="top")
        with col_chart:
            values = np.array([int(x["reelle"] == x["predite"]) for x in observations])
            x = np.arange(1, total + 1)
            trend = np.cumsum(values) / x * 100
            fig, ax = make_axes()
            ax.plot(x, trend, color=GREEN, marker="o", linewidth=2.2, markersize=4)
            ax.fill_between(x, trend, color=GREEN, alpha=.12)
            ax.set_ylim(0, 105)
            ax.set_xlim(.8, max(1.2, total + .2))
            ax.set_ylabel("Accuracy (%)")
            ax.set_xlabel("Images confirmées")
            ax.xaxis.get_major_locator().set_params(integer=True)
            fig.tight_layout(pad=1.2)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with col_help:
            st.markdown("**Accuracy cumulée**")
            st.metric("Résultat actuel", f"{accuracy:.1f}%")
            st.caption("Une erreur peut faire baisser la courbe. Une nouvelle bonne prédiction peut la faire remonter.")
    else:
        st.info("La courbe apparaîtra après la première confirmation.")

st.markdown("### 📋 Détail des catégories")
rows = []
for i, name in enumerate(NAMES):
    tp = int(matrix[i, i])
    actual = int(matrix[i].sum())
    predicted = int(matrix[:, i].sum())
    precision = tp / predicted if predicted else None
    recall = tp / actual if actual else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall > 0 else None)
    fmt = lambda x: f"{x*100:.1f}%" if x is not None else "—"
    rows.append({
        "Catégorie": f"{ICONS[i]} {name}", "Images": actual,
        "Correctes": tp, "Erreurs": actual - tp,
        "Précision": fmt(precision), "Rappel": fmt(recall), "F1-score": fmt(f1)
    })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

if total:
    measured = [(NAMES[i], int(matrix[i, i]) / matrix[i].sum() * 100)
                for i in range(5) if matrix[i].sum() > 0]
    best = max(measured, key=lambda x: x[1])
    hardest = min(measured, key=lambda x: x[1])
    c1, c2 = st.columns(2)
    with c1:
        st.success(f"**Meilleur rappel observé :** {best[0]} · {best[1]:.1f}%")
    with c2:
        st.warning(f"**Rappel le plus faible :** {hardest[0]} · {hardest[1]:.1f}%")
    if total < 30:
        st.caption("⚠️ Échantillon réduit : les taux peuvent varier fortement avec quelques images.")

with st.expander("🧠 Comprendre le modèle et les indicateurs"):
    st.write("**Modèle :** CNN V3 (MobileNetV2), Transfer Learning.")
    st.write("**Classes :** carton, verre, métal, papier et plastique.")
    st.write("**Précision :** parmi les images prédites dans une catégorie, part de celles qui sont correctes.")
    st.write("**Rappel :** parmi les images réellement dans une catégorie, part de celles reconnues.")
    st.write("**F1-score :** équilibre entre précision et rappel.")
    st.caption("Source : storage/classifications_verifiees.json. Les résultats officiels du jeu de test restent distincts.")

st.caption("♻️ EcoSort AI · Suivi des classifications vérifiées")
