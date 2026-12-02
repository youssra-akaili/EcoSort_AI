import sqlite3

from pathlib import Path
from datetime import datetime


# ==========================================
# CONFIGURATION BASE DE DONNEES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

STORAGE_DIR = BASE_DIR / "storage"

STORAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DB_PATH = STORAGE_DIR / "historique.db"


# ==========================================
# INITIALISATION BASE DE DONNEES
# ==========================================

def initialiser_base():

    with sqlite3.connect(DB_PATH) as connexion:

        curseur = connexion.cursor()

        curseur.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                categorie TEXT NOT NULL,

                confiance REAL NOT NULL,

                date_analyse TEXT NOT NULL

            )
            """
        )

        connexion.commit()


# ==========================================
# ENREGISTRER UNE ANALYSE
# ==========================================

def enregistrer_analyse(categorie, confiance):

    initialiser_base()

    date_analyse = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with sqlite3.connect(DB_PATH) as connexion:

        curseur = connexion.cursor()

        curseur.execute(
            """
            INSERT INTO analyses (
                categorie,
                confiance,
                date_analyse
            )

            VALUES (?, ?, ?)
            """,
            (
                categorie,
                float(confiance),
                date_analyse
            )
        )

        connexion.commit()


# ==========================================
# RECUPERER L'HISTORIQUE
# ==========================================

def recuperer_historique():

    initialiser_base()

    with sqlite3.connect(DB_PATH) as connexion:

        connexion.row_factory = sqlite3.Row

        curseur = connexion.cursor()

        curseur.execute(
            """
            SELECT
                id,
                categorie,
                confiance,
                date_analyse

            FROM analyses

            ORDER BY id DESC
            """
        )

        resultats = curseur.fetchall()

    return [
        dict(ligne)
        for ligne in resultats
    ]


# ==========================================
# NOMBRE TOTAL D'ANALYSES
# ==========================================

def compter_analyses():

    initialiser_base()

    with sqlite3.connect(DB_PATH) as connexion:

        curseur = connexion.cursor()

        curseur.execute(
            "SELECT COUNT(*) FROM analyses"
        )

        total = curseur.fetchone()[0]

    return total


# ==========================================
# SUPPRIMER UNE ANALYSE
# ==========================================

def supprimer_analyse(analyse_id):

    initialiser_base()

    with sqlite3.connect(DB_PATH) as connexion:

        curseur = connexion.cursor()

        curseur.execute(
            """
            DELETE FROM analyses
            WHERE id = ?
            """,
            (analyse_id,)
        )

        connexion.commit()


# ==========================================
# SUPPRIMER TOUT L'HISTORIQUE
# ==========================================

def vider_historique():

    initialiser_base()

    with sqlite3.connect(DB_PATH) as connexion:

        curseur = connexion.cursor()

        curseur.execute(
            "DELETE FROM analyses"
        )

        connexion.commit()


# ==========================================
# CREATION AUTOMATIQUE
# ==========================================

initialiser_base()