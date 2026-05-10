import matplotlib.pyplot as plt
import os

os.makedirs("outputs/plots", exist_ok=True)

epochs = [1,2,3,4,5,6]

train_loss = [0.45, 0.16, 0.12, 0.09, 0.07, 0.06]
val_loss   = [0.60, 0.28, 0.22, 0.18, 0.15, 0.12]   # 🔥 add real values from training
val_acc    = [85.8, 89.5, 87.7, 89.2, 87.4, 90.0]

# =========================
# 1. TRAIN LOSS
# =========================
plt.figure()
plt.plot(epochs, train_loss, marker='o')
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("outputs/plots/train_loss.png")
plt.close()

# =========================
# 2. VALIDATION LOSS
# =========================
plt.figure()
plt.plot(epochs, val_loss, marker='o')
plt.title("Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("outputs/plots/val_loss.png")
plt.close()

# =========================
# 3. ACCURACY
# =========================
plt.figure()
plt.plot(epochs, val_acc, marker='o')
plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.savefig("outputs/plots/val_accuracy.png")
plt.close()

# =========================
# 4. COMBINED LOSS CURVE (IMPORTANT FOR PAPER)
# =========================
plt.figure()
plt.plot(epochs, train_loss, marker='o', label="Train Loss")
plt.plot(epochs, val_loss, marker='o', label="Val Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("outputs/plots/loss_curve.png")
plt.close()

print("✅ All plots saved (Train, Val, Combined)")