from pathlib import Path
import tensorflow as tf

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v2.keras"
VAL_DIR = BASE_DIR / "dataset" / "val"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

print("\n===== ECOSORT AI : VERIFICATION CNN V2 =====\n")

modele = tf.keras.models.load_model(MODEL_PATH)

print("Modèle CNN V2 chargé avec succès !")

# ==========================================
# CHARGEMENT DES IMAGES
# ==========================================

val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

print("\nCatégories :", val_dataset.class_names)

# ==========================================
# EVALUATION
# ==========================================

loss, accuracy = modele.evaluate(
    val_dataset,
    verbose=1
)

print("\n====================================")
print("RESULTATS DU CNN V2 SAUVEGARDE")
print(f"Accuracy validation : {accuracy * 100:.2f}%")
print(f"Loss validation : {loss:.4f}")
print("====================================")