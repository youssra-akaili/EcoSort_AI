from pathlib import Path

# Trouver le dossier principal EcoSort_AI
BASE_DIR = Path(__file__).resolve().parent.parent

# Chemin du dataset
DATA_DIR = BASE_DIR / "data"

# Nos cinq catégories
categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic"
]

total_images = 0

print("\n===== ECOSORT AI : VERIFICATION DU DATASET =====\n")

for categorie in categories:

    dossier = DATA_DIR / categorie

    if not dossier.exists():
        print(f"ERREUR : dossier {categorie} introuvable")
        continue

    images = [
        fichier for fichier in dossier.iterdir()
        if fichier.is_file()
        and fichier.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    nombre = len(images)
    total_images += nombre

    print(f"{categorie} : {nombre} images")

print("\n--------------------------------")
print(f"TOTAL : {total_images} images")
print("--------------------------------")