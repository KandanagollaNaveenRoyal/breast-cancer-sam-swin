import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import label_binarize

from models.swin_classifier import SwinClassifier

# =========================
# DEVICE
# =========================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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
# EVALUATION
# =========================
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)

        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

y_true = np.array(all_labels)
y_pred = np.array(all_preds)
y_prob = np.array(all_probs)

# =========================
# SENSITIVITY (RECALL)
# =========================
sensitivity = recall_score(y_true, y_pred, average='macro')

# =========================
# SPECIFICITY
# =========================
cm = confusion_matrix(y_true, y_pred)

specificity_list = []
for i in range(num_classes):
    TP = cm[i, i]
    FN = np.sum(cm[i, :]) - TP
    FP = np.sum(cm[:, i]) - TP
    TN = np.sum(cm) - (TP + FP + FN)

    specificity_list.append(TN / (TN + FP + 1e-8))

specificity = np.mean(specificity_list)

# =========================
# F1 SCORE
# =========================
f1 = f1_score(y_true, y_pred, average='macro')

# =========================
# AUC
# =========================
y_true_bin = label_binarize(y_true, classes=range(num_classes))
auc = roc_auc_score(y_true_bin, y_prob, average='macro')

# =========================
# FINAL OUTPUT
# =========================
print("\n========== FINAL METRICS ==========\n")
print(f"Sensitivity (Recall): {sensitivity:.4f}")
print(f"Specificity        : {specificity:.4f}")
print(f"F1 Score           : {f1:.4f}")
print(f"AUC                : {auc:.4f}")