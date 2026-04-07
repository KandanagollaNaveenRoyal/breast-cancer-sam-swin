import matplotlib.pyplot as plt

# 🔥 Replace with your logged values
epochs = [1,2,3,4,5,6]

train_loss = [0.45, 0.16, 0.12, 0.09, 0.07, 0.06]
val_acc    = [85.8, 89.5, 87.7, 89.2, 87.4, 90.0]

plt.figure()
plt.plot(epochs, train_loss, marker='o')
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("outputs/plots/train_loss.png")
plt.close()

plt.figure()
plt.plot(epochs, val_acc, marker='o')
plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.savefig("outputs/plots/val_accuracy.png")
plt.close()

print("✅ Training plots saved")