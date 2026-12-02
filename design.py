from pathlib import Path
import streamlit as st


def charger_css():
    # Localiser le dossier principal du projet
    dossier_projet = Path(__file__).resolve().parent

    # Construire le chemin vers notre fichier CSS
    chemin_css = dossier_projet / "assets" / "css" / "style.css"

    # Lire le contenu du fichier CSS
    css = chemin_css.read_text(encoding="utf-8")

    # Appliquer les styles à notre application
    st.html(f"<style>{css}</style>")