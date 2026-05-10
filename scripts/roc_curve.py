import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import os

from models.swin_classifier import SwinClassifier

# =========================
# DEVICE
# =========================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# =========================
# OUTPUT FOLDER
# =========================
os.makedirs("outputs/plots", exist_ok=True)

# =========================
# DATA
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

val_data = datasets.ImageFolder("dataset_patches/val", transform=transform)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=0)

class_names = val_data.classes
num_classes = len(class_names)

# =========================
# MODEL
# =========================
model = SwinClassifier(num_classes=num_classes)
model.load_state_dict(torch.load("models/swin_model.pth", map_location=device))
model.to(device)
model.eval()

# =========================
# COLLECT PREDICTIONS
# =========================
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)

        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.numpy())

y_true = np.array(all_labels)
y_prob = np.array(all_probs)

# =========================
# BINARIZE LABELS
# =========================
y_true_bin = label_binarize(y_true, classes=range(num_classes))

# =========================
# ROC CURVE
# =========================
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# =========================
# MACRO AVERAGE ROC
# =========================
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))

mean_tpr = np.zeros_like(all_fpr)

for i in range(num_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

mean_tpr /= num_classes

fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(all_fpr, mean_tpr)

# =========================
# PLOT
# =========================
plt.figure(figsize=(8,6))

# Macro ROC
plt.plot(fpr["macro"], tpr["macro"],
         label=f"Macro ROC (AUC = {roc_auc['macro']:.2f})",
         linewidth=3)

# Individual classes
for i in range(num_classes):
    plt.plot(fpr[i], tpr[i],
             label=f"{class_names[i]} (AUC = {roc_auc[i]:.2f})")

# Random line
plt.plot([0,1], [0,1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Multi-class)")
plt.legend(fontsize=7)
plt.tight_layout()

# =========================
# SAVE
# =========================
save_path = "outputs/plots/roc_curve.png"
plt.savefig(save_path)
plt.close()

print(f"✅ ROC curve saved at: {save_path}")