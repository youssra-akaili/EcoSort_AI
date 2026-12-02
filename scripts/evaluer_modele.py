from pathlib import Path
import json
import tensorflow as tf

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecosort_cnn_v2.keras"
TEST_DIR = BASE_DIR / "dataset" / "test"
RESULTS_DIR = BASE_DIR / "results"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("\n===== ECOSORT AI : TEST FINAL =====\n")

# ==========================================
# 2. VERIFICATION
# ==========================================

if not MODEL_PATH.is_file():
    raise FileNotFoundError("Modèle CNN V2 introuvable.")

if not TEST_DIR.is_dir():
    raise FileNotFoundError("Dossier de test introuvable.")

# ==========================================
# 3. CHARGEMENT DU MODELE
# ==========================================

print("Chargement du CNN V2...")

modele = tf.keras.models.load_model(MODEL_PATH)

print("Modèle chargé avec succès !")

# ==========================================
# 4. CHARGEMENT DES IMAGES DE TEST
# ==========================================

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

categories = test_dataset.class_names

print("\nCatégories :", categories)

# ==========================================
# 5. EVALUATION FINALE
# ==========================================

print("\nÉvaluation sur les images de test...\n")

loss, accuracy = modele.evaluate(
    test_dataset,
    verbose=1
)

# ==========================================
# 6. SAUVEGARDE DES RESULTATS
# ==========================================

nombre_images = sum(
    1
    for categorie in categories
    for fichier in (TEST_DIR / categorie).iterdir()
    if fichier.is_file()
    and fichier.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

resultats = {
    "modele": "EcoSort CNN V2",
    "dataset": "TrashNet",
    "categories": categories,
    "nombre_images_test": nombre_images,
    "accuracy_test": float(accuracy),
    "loss_test": float(loss)
}

RESULT_PATH = RESULTS_DIR / "evaluation_finale.json"

with open(RESULT_PATH, "w", encoding="utf-8") as fichier:
    json.dump(resultats, fichier, indent=4, ensure_ascii=False)

# ==========================================
# 7. RESULTATS
# ==========================================

print("\n====================================")
print("RESULTATS FINAUX - ECOSORT AI")
print("====================================")

print(f"Images de test : {nombre_images}")
print(f"Accuracy test : {accuracy * 100:.2f}%")
print(f"Loss test : {loss:.4f}")

print("\nRésultats enregistrés dans :")
print(RESULT_PATH)

print("====================================")