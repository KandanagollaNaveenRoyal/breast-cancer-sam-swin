import cv2
import torch
import numpy as np
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# -------- LOAD MODEL --------
SAM_CHECKPOINT = "sam_vit_b_01ec.pth"
MODEL_TYPE = "vit_b"

device = "mps" if torch.backends.mps.is_available() else "cpu"

sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device)

mask_generator = SamAutomaticMaskGenerator(sam)

# -------- LOAD IMAGE --------
image = cv2.imread("samples/test_image1.png")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# -------- GENERATE MASKS --------
masks = mask_generator.generate(image_rgb)

# -------- PICK LARGEST MASK --------
largest_mask = max(masks, key=lambda x: x['area'])['segmentation']

# -------- APPLY MASK --------
segmented = image_rgb.copy()
segmented[largest_mask == 0] = 0

# -------- SAVE --------
cv2.imwrite("segmented.png", cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR))

print("✅ Segmentation saved as segmented.png")