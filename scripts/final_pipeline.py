import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from models.swin_classifier import SwinClassifier

# =========================
# SETTINGS
# =========================
INPUT_FOLDER = "samples"
OUTPUT_FOLDER = "outputs"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

device = torch.device("cpu")

class_names = [
    "Adenosis", "Fibroadenoma", "Phyllodes Tumor", "Tubular Adenoma",
    "Ductal Carcinoma", "Lobular Carcinoma", "Mucinous Carcinoma", "Papillary Carcinoma"
]

# =========================
# LOAD MODEL
# =========================
model = SwinClassifier(num_classes=8)
model.load_state_dict(torch.load("models/swin_model.pth", map_location=device))
model.to(device)
model.eval()

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# =========================
# LOOP OVER IMAGES
# =========================
for file in os.listdir(INPUT_FOLDER):

    if not file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    print(f"Processing: {file}")

    image_path = os.path.join(INPUT_FOLDER, file)
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    input_tensor = transform(image).unsqueeze(0).to(device)

    # =========================
    # PREDICTION (TOP-3)
    # =========================
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    top3 = torch.topk(probs, 3)
    top_indices = top3.indices.tolist()
    top_scores = top3.values.tolist()

    pred_class = top_indices[0]
    confidence = top_scores[0]

    # =========================
    # GRAD-CAM
    # =========================
    gradients = []
    activations = []

    def f_hook(module, inp, out):
        activations.append(out)

    def b_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.swin.features[-1]
    target_layer.register_forward_hook(f_hook)
    target_layer.register_full_backward_hook(b_hook)

    output = model(input_tensor)

    model.zero_grad()
    output[0, pred_class].backward()

    acts = activations[0].detach()
    grads = gradients[0].detach()

    acts = acts.permute(0, 3, 1, 2)
    grads = grads.permute(0, 3, 1, 2)

    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * acts, dim=1).squeeze()
    cam = torch.relu(cam)

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (image_np.shape[1], image_np.shape[0]))

    # =========================
    # 🔴 SOFT HEATMAP OVERLAY
    # =========================
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    alpha = 0.4
    overlay = (image_np * (1 - alpha) + heatmap * alpha).astype(np.uint8)

    # =========================
    # 📦 CLEAN BOUNDING BOX
    # =========================
    cam_blur = cv2.GaussianBlur(cam, (25, 25), 0)
    mask = cam_blur > 0.4

    contours, _ = cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bbox_img = overlay.copy()
    roi = None

    if len(contours) > 0:
        contours = [c for c in contours if cv2.contourArea(c) > 1500]

        if len(contours) > 0:
            x_min = min([cv2.boundingRect(c)[0] for c in contours])
            y_min = min([cv2.boundingRect(c)[1] for c in contours])
            x_max = max([cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] for c in contours])
            y_max = max([cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] for c in contours])

            cv2.rectangle(bbox_img, (x_min, y_min), (x_max, y_max), (0,255,0), 3)

            roi = image_np[y_min:y_max, x_min:x_max]

    # =========================
    # 📊 PLOT (RESEARCH STYLE)
    # =========================
    fig = plt.figure(figsize=(12, 6))

    # Input
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(image_np)
    ax1.set_title("Input Image")
    ax1.axis("off")

    # Heatmap
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(overlay)
    ax2.set_title("Grad-CAM Attention")
    ax2.axis("off")

    # Bounding box
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.imshow(bbox_img)
    ax3.set_title(f"Prediction: {class_names[pred_class]} ({confidence:.2f})")
    ax3.axis("off")

    # ROI zoom
    ax4 = fig.add_subplot(2, 2, 4)
    if roi is not None:
        ax4.imshow(roi)
        ax4.set_title("Tumor ROI (Zoom)")
    else:
        ax4.text(0.5, 0.5, "No ROI detected", ha='center')
    ax4.axis("off")

    # =========================
    # 📊 CONFIDENCE BAR (TOP-3)
    # =========================
    text = "\n".join([
        f"{class_names[i]}: {top_scores[idx]:.2f}"
        for idx, i in enumerate(top_indices)
    ])

    fig.text(0.02, 0.02, text, fontsize=10,
             bbox=dict(facecolor='white', alpha=0.8))

    # =========================
    # SAVE HIGH-QUALITY OUTPUT
    # =========================
    save_path = os.path.join(OUTPUT_FOLDER, f"research_{file}.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved: {save_path}")

print("\n✅ ALL IMAGES PROCESSED (RESEARCH LEVEL)")