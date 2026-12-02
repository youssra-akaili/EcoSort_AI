from pathlib import Path
import random
import shutil

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "dataset"

# Catégories de déchets
CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic"
]

# Pourcentages
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Pour obtenir toujours la même répartition
random.seed(42)

print("\n===== PREPARATION DU DATASET =====\n")

for categorie in CATEGORIES:

    source = DATA_DIR / categorie

    if not source.is_dir():
        raise FileNotFoundError(
            f"Dossier introuvable : {source}"
        )

    images = [
        fichier for fichier in source.iterdir()
        if fichier.is_file()
        and fichier.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    random.shuffle(images)

    total = len(images)

    if total < 3:
        raise ValueError(
            f"Pas assez d'images dans {categorie}"
        )

    n_train = int(total * TRAIN_RATIO)
    n_val = int(total * VAL_RATIO)

    groupes = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for groupe, fichiers in groupes.items():

        destination = OUTPUT_DIR / groupe / categorie

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

        for fichier in fichiers:
            shutil.copy2(
                fichier,
                destination / fichier.name
            )

        print(
            f"{categorie} | {groupe} : "
            f"{len(fichiers)} images"
        )

    print("------------------------------")

print("\nPréparation terminée !")