import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# ==========================================
# 1. CONFIGURATION DU PROJET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "dataset" / "train"
VAL_DIR = BASE_DIR / "dataset" / "val"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
NUM_CLASSES = 5

print("\n===== ECOSORT AI : DEEP LEARNING =====\n")


# ==========================================
# 2. VERIFICATION DES DOSSIERS
# ==========================================

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Dossier d'entraînement introuvable : {TRAIN_DIR}"
    )

if not VAL_DIR.exists():
    raise FileNotFoundError(
        f"Dossier de validation introuvable : {VAL_DIR}"
    )


# ==========================================
# 3. CHARGEMENT DU DATASET
# ==========================================

print("Chargement des images d'entraînement...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

print("\nChargement des images de validation...")

val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)


# ==========================================
# 4. VERIFICATION DES CATEGORIES
# ==========================================

categories = train_dataset.class_names

print("\nCatégories détectées :")
for index, categorie in enumerate(categories):
    print(f"{index} : {categorie}")

if len(categories) != NUM_CLASSES:
    raise ValueError(
        f"Le modèle attend {NUM_CLASSES} catégories, "
        f"mais {len(categories)} ont été trouvées."
    )

# Vérifier que les catégories sont identiques
# dans les deux ensembles.
if categories != val_dataset.class_names:
    raise ValueError(
        "Les catégories de train et val sont différentes."
    )


# ==========================================
# 5. OPTIMISATION DU CHARGEMENT
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

val_dataset = val_dataset.prefetch(
    buffer_size=AUTOTUNE
)


# ==========================================
# 6. CONSTRUCTION DU MODELE CNN
# ==========================================

print("\nConstruction du modèle CNN...\n")

modele = models.Sequential([

    # Entrée : image couleur 128 x 128
    layers.Input(shape=(128, 128, 3)),

    # Normalisation des pixels entre 0 et 1
    layers.Rescaling(1.0 / 255),

    # Première convolution
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Deuxième convolution
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Troisième convolution
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Transformation en vecteur
    layers.Flatten(),

    # Couche entièrement connectée
    layers.Dense(128, activation="relu"),

    # Sortie : 5 catégories
    layers.Dense(NUM_CLASSES, activation="softmax")

])


# ==========================================
# 7. COMPILATION DU MODELE
# ==========================================

modele.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 8. AFFICHAGE DE L'ARCHITECTURE
# ==========================================

modele.summary()

print("\n====================================")
print("CNN créé avec succès !")
print("Dataset chargé avec succès !")
print("Prêt pour l'entraînement.")
print("====================================")
# ==========================================
# 9. ENTRAINEMENT DU MODELE CNN
# ==========================================

print("\nDébut de l'entraînement du CNN...\n")

EPOCHS = 10

historique = modele.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# ==========================================
# 10. SAUVEGARDE DU MODELE
# ==========================================

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "ecosort_cnn.keras"

modele.save(MODEL_PATH)

print("\n====================================")
print("ENTRAINEMENT TERMINE !")
print(f"Modèle enregistré : {MODEL_PATH}")
print("====================================")