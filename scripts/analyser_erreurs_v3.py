from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v3.keras"
VAL_DIR = BASE_DIR / "dataset" / "val"
RESULT_PATH = BASE_DIR / "results" / "matrice_confusion_v3.png"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

print("\n===== ANALYSE CNN V3 =====\n")

modele = tf.keras.models.load_model(MODEL_PATH)

print("CNN V3 chargé avec succès !")

dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

categories = dataset.class_names

y_true = np.concatenate([
    labels.numpy()
    for images, labels in dataset
])

print("\nAnalyse des images...")

predictions = modele.predict(dataset)

y_pred = np.argmax(predictions, axis=1)

print("\n====================================")
print("PERFORMANCES PAR CATEGORIE")
print("====================================")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Carton",
            "Verre",
            "Métal",
            "Papier",
            "Plastique"
        ],
        zero_division=0
    )
)

matrice = confusion_matrix(
    y_true,
    y_pred
)

affichage = ConfusionMatrixDisplay(
    confusion_matrix=matrice,
    display_labels=[
        "Carton",
        "Verre",
        "Métal",
        "Papier",
        "Plastique"
    ]
)

fig, ax = plt.subplots(figsize=(9, 7))

affichage.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title(
    "EcoSort AI - Matrice de confusion CNN V3"
)

plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    RESULT_PATH,
    dpi=150
)

plt.close()

print("\nMatrice sauvegardée :")
print(RESULT_PATH)

print("\nAnalyse terminée !")