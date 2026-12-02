from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v2.keras"
VAL_DIR = BASE_DIR / "dataset" / "val"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

print("\n===== ECOSORT AI : ANALYSE DES ERREURS =====\n")

# ==========================================
# 2. CHARGEMENT DU MODELE
# ==========================================

modele = tf.keras.models.load_model(MODEL_PATH)

print("CNN V2 chargé avec succès !")

# ==========================================
# 3. CHARGEMENT DES IMAGES
# ==========================================

val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

categories = val_dataset.class_names

noms_fr = [
    "Carton",
    "Verre",
    "Métal",
    "Papier",
    "Plastique"
]

# ==========================================
# 4. PREDICTIONS
# ==========================================

print("\nAnalyse des images en cours...")

predictions = modele.predict(
    val_dataset,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

y_true = np.concatenate([
    labels.numpy()
    for images, labels in val_dataset
])

# ==========================================
# 5. MATRICE DE CONFUSION
# ==========================================

matrice = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(categories))
)

fig, ax = plt.subplots(figsize=(9, 7))

affichage = ConfusionMatrixDisplay(
    confusion_matrix=matrice,
    display_labels=noms_fr
)

affichage.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("EcoSort AI - Matrice de confusion CNN V2")
plt.xticks(rotation=30)
plt.tight_layout()

chemin_image = RESULTS_DIR / "matrice_confusion_v2.png"

plt.savefig(
    chemin_image,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 6. RAPPORT PAR CATEGORIE
# ==========================================

rapport = classification_report(
    y_true,
    y_pred,
    labels=range(len(categories)),
    target_names=noms_fr,
    zero_division=0
)

print("\n====================================")
print("PERFORMANCES PAR CATEGORIE")
print("====================================")

print(rapport)

print("\nMatrice de confusion sauvegardée :")
print(chemin_image)

print("\n====================================")