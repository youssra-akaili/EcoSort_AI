import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v3.keras"
TEST_DIR = BASE_DIR / "dataset" / "test"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = RESULTS_DIR / "resultats_test_v3.json"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic"
]

NOMS_FR = {
    "cardboard": "Carton",
    "glass": "Verre",
    "metal": "Métal",
    "paper": "Papier",
    "plastic": "Plastique"
}


# ==========================================
# 2. VERIFICATION DES FICHIERS
# ==========================================

print("\n====================================")
print("ECOSORT AI - EVALUATION FINALE CNN V3")
print("====================================")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Modèle introuvable : {MODEL_PATH}"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Dataset de test introuvable : {TEST_DIR}"
    )


# ==========================================
# 3. CHARGEMENT DU MODELE
# ==========================================

print("\nChargement du modèle CNN V3...")

modele = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Modèle chargé avec succès !")


# ==========================================
# 4. CHARGEMENT DU DATASET DE TEST
# ==========================================

print("\nChargement du dataset de test...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

if test_dataset.class_names != CATEGORIES:
    raise ValueError(
        "L'ordre des catégories ne correspond pas "
        "à celui utilisé pendant l'entraînement."
    )

print("\nCatégories :", test_dataset.class_names)

# Conserver les chemins des images
# dans le même ordre que les prédictions.

chemins_images = list(test_dataset.file_paths)


# ==========================================
# 5. PREDICTIONS
# ==========================================

print("\nPrédictions en cours...")

predictions = modele.predict(
    test_dataset,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_dataset
])

if len(y_pred) != len(y_true):
    raise ValueError(
        "Le nombre de prédictions ne correspond pas "
        "au nombre d'images de test."
    )

if len(chemins_images) != len(y_true):
    raise ValueError(
        "Le nombre de chemins d'images ne correspond pas "
        "au nombre de prédictions."
    )


# ==========================================
# 6. IDENTIFICATION DES IMAGES MAL CLASSEES
# ==========================================

print("\n====================================")
print("IDENTIFICATION DES ERREURS")
print("====================================")

images_mal_classees = []

for i in range(len(y_true)):

    # Vérifier si la prédiction est incorrecte
    if y_pred[i] != y_true[i]:

        vraie_categorie = CATEGORIES[int(y_true[i])]

        categorie_predite = CATEGORIES[int(y_pred[i])]

        # Score de confiance pour la catégorie prédite
        confiance = float(
            predictions[i][y_pred[i]] * 100
        )

        # Chemin de l'image originale
        chemin_image = Path(chemins_images[i])

        chemin_relatif = chemin_image.relative_to(
            BASE_DIR
        )

        images_mal_classees.append({

            "image": str(
                chemin_relatif
            ).replace("\\", "/"),

            "categorie_reelle": NOMS_FR[vraie_categorie],

            "categorie_predite": NOMS_FR[categorie_predite],

            "confiance": round(
                confiance,
                2
            )
        })

print(
    f"\nNombre d'images mal classées : "
    f"{len(images_mal_classees)}"
)


# ==========================================
# 7. CALCUL DES PERFORMANCES
# ==========================================

accuracy = float(np.mean(y_pred == y_true))

nb_images = int(len(y_true))

nb_correctes = int(np.sum(y_pred == y_true))

nb_incorrectes = int(np.sum(y_pred != y_true))

print("\n====================================")
print("RESULTATS FINAUX")
print("====================================")

print(f"\nAccuracy test : {accuracy * 100:.2f}%")

print(f"Images testées : {nb_images}")

print(f"Prédictions correctes : {nb_correctes}")

print(f"Prédictions incorrectes : {nb_incorrectes}")

if len(images_mal_classees) != nb_incorrectes:
    raise ValueError(
        "Le nombre d'images mal classées est incohérent."
    )


# ==========================================
# 8. RAPPORT DE CLASSIFICATION
# ==========================================

print("\n====================================")
print("RAPPORT DE CLASSIFICATION")
print("====================================")

rapport = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(CATEGORIES))),
    target_names=CATEGORIES,
    digits=4,
    zero_division=0
)

print(rapport)

# Version dictionnaire pour le Dashboard

rapport_dict = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(CATEGORIES))),
    target_names=CATEGORIES,
    output_dict=True,
    zero_division=0
)


# ==========================================
# 9. MATRICE DE CONFUSION
# ==========================================

print("\n====================================")
print("MATRICE DE CONFUSION")
print("====================================")

matrice = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(CATEGORIES)))
)

print(matrice)


# ==========================================
# 10. PERFORMANCES PAR CATEGORIE
# ==========================================

performances_categories = []

for index, categorie in enumerate(CATEGORIES):

    statistiques = rapport_dict[categorie]

    performances_categories.append({

        "categorie": NOMS_FR[categorie],

        "precision": round(
            float(statistiques["precision"]) * 100,
            2
        ),

        "rappel": round(
            float(statistiques["recall"]) * 100,
            2
        ),

        "f1_score": round(
            float(statistiques["f1-score"]) * 100,
            2
        ),

        "images_testees": int(
            statistiques["support"]
        ),

        "predictions_correctes": int(
            matrice[index, index]
        )
    })


# ==========================================
# 11. PREPARATION DES RESULTATS JSON
# ==========================================

resultats = {

    "modele": "CNN V3 - MobileNetV2",

    "dataset": "TrashNet",

    "date_evaluation": datetime.now().isoformat(
        timespec="seconds"
    ),

    "jeu_donnees": "test",

    "accuracy": round(
        accuracy * 100,
        2
    ),

    "accuracy_test": accuracy,

    "images_testees": nb_images,

    "nombre_images_test": nb_images,

    "predictions_correctes": nb_correctes,

    "predictions_incorrectes": nb_incorrectes,

    "categories": performances_categories,

    "matrice_confusion": matrice.tolist(),

    # NOUVEAU : images mal classées
    "images_mal_classees": images_mal_classees
}


# ==========================================
# 12. SAUVEGARDE AUTOMATIQUE
# ==========================================

with open(
    RESULTS_PATH,
    "w",
    encoding="utf-8"
) as fichier:

    json.dump(
        resultats,
        fichier,
        ensure_ascii=False,
        indent=4
    )

print("\n====================================")
print("SAUVEGARDE DES RESULTATS")
print("====================================")

print(f"\nFichier créé : {RESULTS_PATH}")

print("\nLes résultats CNN V3 sont enregistrés.")

print(
    f"\nImages mal classées enregistrées : "
    f"{len(images_mal_classees)}"
)

print("\nIls sont maintenant disponibles")
print("pour le Dashboard IA.")

print("\nÉvaluation finale terminée !")