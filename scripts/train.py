import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

from models.swin_classifier import SwinClassifier


def main():

    # =========================
    # DEVICE (MAC SAFE)
    # =========================
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.set_float32_matmul_precision('high')

    # =========================
    # HYPERPARAMS (FINAL)
    # =========================
    BATCH_SIZE = 8
    EPOCHS = 6
    LR = 5e-5

    # =========================
    # TRANSFORMS (STABLE)
    # =========================
    train_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    # =========================
    # LOAD DATA (FULL DATASET)
    # =========================
    print("Loading dataset...")

    train_data = datasets.ImageFolder("dataset_patches/train", transform=train_transform)
    val_data   = datasets.ImageFolder("dataset_patches/val", transform=val_transform)

    print("Dataset loaded!")
    print(f"Train samples: {len(train_data)}")
    print(f"Val samples: {len(val_data)}")

    # =========================
    # DATALOADER (MAC SAFE)
    # =========================
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    # =========================
    # MODEL
    # =========================
    model = SwinClassifier().to(device)

    # =========================
    # 🔥 CLASS WEIGHTS (CORRECT)
    # =========================
    class_counts = torch.bincount(torch.tensor(train_data.targets))
    class_counts = class_counts.float()

    weights = 1.0 / class_counts
    weights = weights * len(class_counts)   # IMPORTANT scaling

    weights = weights.to(device)

    print("Class counts:", class_counts)
    print("Class weights:", weights)

    # =========================
    # LOSS + OPTIMIZER
    # =========================
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # =========================
    # TRAIN LOOP
    # =========================
    for epoch in range(EPOCHS):

        print(f"\nStarting Epoch {epoch+1}")

        model.train()
        total_loss = 0

        for batch_idx, (images, labels) in enumerate(train_loader):

            if batch_idx % 200 == 0:
                print(f"Processing batch {batch_idx}")

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # =========================
        # VALIDATION
        # =========================
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, preds = torch.max(outputs, 1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = 100 * correct / total

        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f} | Val Acc: {acc:.2f}%")

    # =========================
    # SAVE MODEL
    # =========================
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/swin_model.pth")

    print("\n✅ FINAL MODEL SAVED → models/swin_model.pth")


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()