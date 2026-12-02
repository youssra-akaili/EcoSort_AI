import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from pathlib import Path
import json

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "dataset" / "train"
VAL_DIR = BASE_DIR / "dataset" / "val"

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30

CATEGORIES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic"
]

tf.keras.utils.set_random_seed(42)

print("\n===== ECOSORT AI : CNN VERSION 2 =====\n")

# ==========================================
# 2. CHARGEMENT DES IMAGES
# ==========================================

if not TRAIN_DIR.is_dir() or not VAL_DIR.is_dir():
    raise FileNotFoundError(
        "Dossiers train ou val introuvables."
    )

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

if train_dataset.class_names != CATEGORIES:
    raise ValueError("Catégories train incorrectes.")

if val_dataset.class_names != CATEGORIES:
    raise ValueError("Catégories validation incorrectes.")

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
val_dataset = val_dataset.prefetch(AUTOTUNE)

# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.10),
], name="data_augmentation")

# ==========================================
# 4. CONSTRUCTION DU CNN V2
# ==========================================

modele = models.Sequential([

    layers.Input(shape=(128, 128, 3)),

    # Variations des images pendant l'entraînement
    data_augmentation,

    # Normalisation
    layers.Rescaling(1.0 / 255),

    # Bloc 1
    layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    # Bloc 2
    layers.Conv2D(
        64, (3, 3),
        padding="same",
        activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    # Bloc 3
    layers.Conv2D(
        128, (3, 3),
        padding="same",
        activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    # Réduction du nombre de paramètres
    layers.GlobalAveragePooling2D(),

    # Couche dense
    layers.Dense(128, activation="relu"),

    # Réduction du surapprentissage
    layers.Dropout(0.4),

    # Classification
    layers.Dense(5, activation="softmax")

], name="EcoSort_CNN_V2")

# ==========================================
# 5. COMPILATION
# ==========================================

modele.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

modele.summary()

# ==========================================
# 6. EARLY STOPPING ET SAUVEGARDE
# ==========================================

MODEL_PATH = MODEL_DIR / "ecosort_cnn_v2.keras"

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

]

# ==========================================
# 7. ENTRAINEMENT
# ==========================================

print("\nDébut de l'entraînement du CNN V2...\n")

historique = modele.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 8. SAUVEGARDE DES RESULTATS
# ==========================================

history_path = RESULTS_DIR / "historique_v2.json"

with open(history_path, "w", encoding="utf-8") as fichier:
    json.dump(
        historique.history,
        fichier,
        indent=4
    )

# ==========================================
# 9. RESULTATS FINAUX
# ==========================================

meilleure_accuracy = max(
    historique.history["val_accuracy"]
)

meilleure_loss = min(
    historique.history["val_loss"]
)

print("\n====================================")
print("ENTRAINEMENT CNN V2 TERMINE !")
print(f"Meilleure accuracy validation : {meilleure_accuracy:.2%}")
print(f"Meilleure loss validation : {meilleure_loss:.4f}")
print(f"Modèle sauvegardé : {MODEL_PATH}")
print(f"Historique sauvegardé : {history_path}")
print("====================================")