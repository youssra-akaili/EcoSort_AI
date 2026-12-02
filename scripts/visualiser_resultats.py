from pathlib import Path
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

# Résultats de notre premier entraînement
epochs = list(range(1, 11))

accuracy = [
    0.3112, 0.4895, 0.5200, 0.5931, 0.6326,
    0.6936, 0.7445, 0.8013, 0.8534, 0.8827
]

val_accuracy = [
    0.4314, 0.4874, 0.5994, 0.6022, 0.5294,
    0.6246, 0.6078, 0.6078, 0.5714, 0.6050
]

loss = [
    1.5542, 1.2558, 1.1532, 1.0285, 0.9429,
    0.7924, 0.7002, 0.5369, 0.4059, 0.3252
]

val_loss = [
    1.2939, 1.2276, 1.0822, 1.0496, 1.1878,
    0.9993, 1.1842, 1.1701, 1.4421, 1.4285
]

# Dossier pour enregistrer les graphiques
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Graphique Accuracy
plt.figure(figsize=(9, 5))

plt.plot(epochs, accuracy, marker="o", label="Train Accuracy")
plt.plot(epochs, val_accuracy, marker="o", label="Validation Accuracy")

plt.title("EcoSort AI - Evolution de l'Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.xticks(epochs)
plt.legend()
plt.grid(True)

plt.savefig(OUTPUT_DIR / "accuracy.png", dpi=200)
plt.close()

# Graphique Loss
plt.figure(figsize=(9, 5))

plt.plot(epochs, loss, marker="o", label="Train Loss")
plt.plot(epochs, val_loss, marker="o", label="Validation Loss")

plt.title("EcoSort AI - Evolution de la Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.xticks(epochs)
plt.legend()
plt.grid(True)

plt.savefig(OUTPUT_DIR / "loss.png", dpi=200)
plt.close()

print("\nGraphiques générés avec succès !")
print(f"Dossier : {OUTPUT_DIR}")