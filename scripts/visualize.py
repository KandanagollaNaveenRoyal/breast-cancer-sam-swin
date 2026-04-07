import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
import torch.nn.functional as F
from pytorch_grad_cam import GradCAM

from models.swin_classifier import SwinClassifier

IMAGE_PATH = "samples/test_image1.png"
MODEL_PATH = "swin_model.pth"

CLASS_MAP = {
    0:"Adenosis",1:"Fibroadenoma",2:"Phyllodes Tumor",
    3:"Tubular Adenoma",4:"Ductal Carcinoma",
    5:"Lobular Carcinoma",6:"Mucinous Carcinoma",7:"Papillary Carcinoma"
}

device = "cuda" if torch.cuda.is_available() else "cpu"

image = cv2.imread(IMAGE_PATH)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

input_tensor = transform(image_rgb).unsqueeze(0).to(device)

model = SwinClassifier().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

with torch.no_grad():
    output = model(input_tensor)
    probs = F.softmax(output, dim=1)
    conf, pred = torch.max(probs, 1)

label = CLASS_MAP[pred.item()]

def reshape_transform(tensor):
    return tensor.permute(0, 3, 1, 2)

target_layers = [model.swin.norm]

cam = GradCAM(model=model, target_layers=target_layers,
              reshape_transform=reshape_transform)

grayscale_cam = cam(input_tensor=input_tensor)[0]

heatmap = cv2.resize(grayscale_cam, (image.shape[1], image.shape[0]))
heatmap = (heatmap - heatmap.min()) / (heatmap.max() + 1e-8)

heatmap = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

overlay = cv2.addWeighted(image_rgb, 0.6, heatmap, 0.4, 0)

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(image_rgb)
plt.title("Input Image")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(overlay)
plt.title("Grad-CAM")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(overlay)
plt.title(f"{label} ({conf.item():.2f})")
plt.axis("off")

plt.show()