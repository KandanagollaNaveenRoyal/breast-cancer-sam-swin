import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import numpy as np
import os

from models.swin_classifier import SwinClassifier

# =========================
# DEVICE
# =========================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# =========================
# CREATE OUTPUT FOLDER
# =========================
os.makedirs("outputs/plots", exist_ok=True)

# =========================
# TRANSFORM (MATCH TRAINING)
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =========================
# LOAD DATA
# =========================
print("Loading validation data...")

val_data = datasets.ImageFolder("dataset_patches/val", transform=transform)

val_loader = DataLoader(
    val_data,
    batch_size=32,
    shuffle=False,
    num_workers=0   # 🔥 important for Mac
)

class_names = val_data.classes
print(f"Validation samples: {len(val_data)}")

# =========================
# LOAD MODEL
# =========================
print("Loading model...")

model = SwinClassifier(num_classes=8)
model.load_state_dict(torch.load("models/swin_model.pth", map_location=device))
model.to(device)
model.eval()

print("Model loaded!")

# =========================
# EVALUATION
# =========================
all_preds = []
all_labels = []

print("Running evaluation...")

with torch.no_grad():
    for batch_idx, (images, labels) in enumerate(val_loader):

        if batch_idx % 100 == 0:
            print(f"Processing batch {batch_idx}")

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("Evaluation complete!")

# =========================
# CLASSIFICATION REPORT
# =========================
print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=class_names))
# =========================
# PRECISION / RECALL / F1 PLOT
# =========================
from sklearn.metrics import precision_recall_fscore_support

precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds)

x = np.arange(len(class_names))

plt.figure()
plt.bar(x - 0.2, precision, width=0.2, label="Precision")
plt.bar(x, recall, width=0.2, label="Recall")
plt.bar(x + 0.2, f1, width=0.2, label="F1")

plt.xticks(x, class_names, rotation=45)
plt.legend()
plt.title("Precision / Recall / F1 Score")

plt.tight_layout()
plt.savefig("outputs/plots/metrics.png")
plt.close()

print("✅ Metrics plot saved")
# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks(np.arange(len(class_names)), class_names, rotation=45)
plt.yticks(np.arange(len(class_names)), class_names)

# annotate values
for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.xlabel("Predicted")
plt.ylabel("Actual")

# =========================
# SAVE PLOT
# =========================
save_path = "outputs/plots/confusion_matrix.png"
plt.tight_layout()
plt.savefig(save_path)

print(f"\n✅ Confusion matrix saved at: {save_path}")

plt.close()