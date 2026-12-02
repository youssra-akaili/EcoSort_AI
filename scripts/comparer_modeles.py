from pathlib import Path
import tensorflow as tf

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VAL_DIR = BASE_DIR / "dataset" / "val"

MODEL_V1 = BASE_DIR / "models" / "ecosort_cnn.keras"
MODEL_V2 = BASE_DIR / "models" / "ecosort_cnn_v2.keras"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

print("\n===== ECOSORT AI : COMPARAISON DES CNN =====\n")

# ==========================================
# 2. CHARGEMENT DES IMAGES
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
# 3. CHARGEMENT DES MODELES
# ==========================================

print("\nChargement du CNN V1...")
modele_v1 = tf.keras.models.load_model(MODEL_V1)

print("Chargement du CNN V2...")
modele_v2 = tf.keras.models.load_model(MODEL_V2)

# ==========================================
# 4. EVALUATION
# ==========================================

print("\nEvaluation du CNN V1...")

loss_v1, accuracy_v1 = modele_v1.evaluate(
    val_dataset,
    verbose=0
)

print("\nEvaluation du CNN V2...")

loss_v2, accuracy_v2 = modele_v2.evaluate(
    val_dataset,
    verbose=0
)

# ==========================================
# 5. COMPARAISON
# ==========================================

print("\n====================================")
print("COMPARAISON DES RESULTATS")
print("====================================")

print(f"CNN V1 : {accuracy_v1 * 100:.2f}%")
print(f"CNN V2 : {accuracy_v2 * 100:.2f}%")

print(f"\nLoss V1 : {loss_v1:.4f}")
print(f"Loss V2 : {loss_v2:.4f}")

print("\n====================================")

if accuracy_v2 > accuracy_v1:
    print("MEILLEURE ACCURACY : CNN V2")
elif accuracy_v1 > accuracy_v2:
    print("MEILLEURE ACCURACY : CNN V1")
else:
    print("MEME ACCURACY POUR LES DEUX MODELES")

print("====================================")