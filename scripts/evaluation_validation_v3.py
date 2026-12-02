import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from datetime import datetime
from sklearn.metrics import confusion_matrix

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v3.keras"
VAL_DIR = BASE_DIR / "dataset" / "val"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = RESULTS_DIR / "resultats_validation_v3.json"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic"
]

# ==========================================
# 2. VERIFICATION DES FICHIERS
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Modèle introuvable : {MODEL_PATH}"
    )

if not VAL_DIR.exists():
    raise FileNotFoundError(
        f"Dossier de validation introuvable : {VAL_DIR}"
    )

# ==========================================
# 3. CHARGEMENT DU MODELE
# ==========================================

print("\n===== ECOSORT AI : VALIDATION CNN V3 =====")

modele = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Modèle CNN V3 chargé avec succès !")

# ==========================================
# 4. CHARGEMENT DU DATASET
# ==========================================

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

if validation_dataset.class_names != CATEGORIES:
    raise ValueError(
        "L'ordre des catégories ne correspond pas."
    )

# ==========================================
# 5. PREDICTIONS
# ==========================================

print("\nAnalyse des images de validation...")

predictions = modele.predict(
    validation_dataset,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

y_true = np.concatenate([
    labels.numpy()
    for images, labels in validation_dataset
])

# ==========================================
# 6. CALCUL DES RESULTATS
# ==========================================

accuracy = float(np.mean(y_pred == y_true))

matrice = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(CATEGORIES)))
)

# ==========================================
# 7. ENREGISTREMENT JSON
# ==========================================

resultats = {
    "modele": "CNN V3 - MobileNetV2",
    "date_evaluation": datetime.now().isoformat(
        timespec="seconds"
    ),
    "jeu_donnees": "validation",
    "accuracy": round(accuracy * 100, 2),
    "images_testees": int(len(y_true)),
    "matrice_confusion": matrice.tolist()
}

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
print("VALIDATION CNN V3 TERMINEE")
print("====================================")

print(f"Accuracy validation : {accuracy * 100:.2f}%")
print(f"Images analysées : {len(y_true)}")
print(f"Fichier créé : {RESULTS_PATH}")