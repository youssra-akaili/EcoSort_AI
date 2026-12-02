from pathlib import Path
import json
import tensorflow as tf
from tensorflow.keras import layers

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "dataset" / "train"
VAL_DIR = BASE_DIR / "dataset" / "val"

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v3.keras"
HISTORY_PATH = BASE_DIR / "results" / "historique_v3.json"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 20

tf.keras.utils.set_random_seed(42)

print("\n===== ECOSORT AI : CNN V3 MOBILENETV2 =====\n")

# ==========================================
# 2. CHARGEMENT DU DATASET
# ==========================================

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

categories = train_dataset.class_names

assert categories == val_dataset.class_names

print("\nCatégories :", categories)

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)

val_dataset = val_dataset.prefetch(
    tf.data.AUTOTUNE
)

# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
], name="augmentation")

# ==========================================
# 4. MOBILENETV2
# ==========================================

print("\nChargement de MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# On conserve les connaissances préentraînées.
base_model.trainable = False

# ==========================================
# 5. CONSTRUCTION DU CNN V3
# ==========================================

inputs = tf.keras.Input(
    shape=(160, 160, 3)
)

x = augmentation(inputs)

# MobileNetV2 attend des pixels entre -1 et 1.
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(categories),
    activation="softmax"
)(x)

modele = tf.keras.Model(
    inputs,
    outputs,
    name="EcoSort_CNN_V3"
)

# ==========================================
# 6. COMPILATION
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
# 7. CALLBACKS
# ==========================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# ==========================================
# 8. ENTRAINEMENT
# ==========================================

print("\nDébut de l'entraînement CNN V3...\n")

historique = modele.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 9. SAUVEGARDE DE L'HISTORIQUE
# ==========================================

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8"
) as fichier:

    json.dump(
        {
            cle: [float(v) for v in valeurs]
            for cle, valeurs in historique.history.items()
        },
        fichier,
        indent=4
    )

# ==========================================
# 10. VERIFICATION DU MODELE SAUVEGARDE
# ==========================================

meilleur_modele = tf.keras.models.load_model(
    MODEL_PATH
)

loss, accuracy = meilleur_modele.evaluate(
    val_dataset,
    verbose=0
)

print("\n====================================")
print("ENTRAINEMENT CNN V3 TERMINE")
print("====================================")

print(f"Accuracy validation : {accuracy * 100:.2f}%")
print(f"Loss validation : {loss:.4f}")

print("\nModèle sauvegardé :")
print(MODEL_PATH)

print("\nHistorique sauvegardé :")
print(HISTORY_PATH)

print("====================================")