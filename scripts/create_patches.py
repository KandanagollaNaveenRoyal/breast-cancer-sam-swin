import cv2
import os
import numpy as np
import random

PATCH_SIZE = 224
STRIDE = 112

# 🔥 LIMIT patches per class (IMPORTANT)
MAX_PATCHES_PER_CLASS = 5000

def create_patches(input_dir, output_dir):

    if not os.path.exists(input_dir):
        print(f"❌ Input folder not found: {input_dir}")
        return

    for cls in os.listdir(input_dir):

        class_path = os.path.join(input_dir, cls)
        if not os.path.isdir(class_path):
            continue

        save_dir = os.path.join(output_dir, cls)
        os.makedirs(save_dir, exist_ok=True)

        patch_count = 0

        # shuffle images → avoid bias
        images = os.listdir(class_path)
        random.shuffle(images)

        for img_name in images:

            if patch_count >= MAX_PATCHES_PER_CLASS:
                break

            img_path = os.path.join(class_path, img_name)
            image = cv2.imread(img_path)

            if image is None:
                continue

            h, w = image.shape[:2]

            for y in range(0, h - PATCH_SIZE, STRIDE):
                for x in range(0, w - PATCH_SIZE, STRIDE):

                    if patch_count >= MAX_PATCHES_PER_CLASS:
                        break

                    patch = image[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

                    # remove white patches
                    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                    if np.mean(gray) > 220:
                        continue

                    save_path = os.path.join(
                        save_dir, f"{img_name}_{patch_count}.png"
                    )

                    cv2.imwrite(save_path, patch)
                    patch_count += 1

                if patch_count >= MAX_PATCHES_PER_CLASS:
                    break

        print(f"✅ {cls}: {patch_count} patches created")


# -------- RUN FOR BOTH TRAIN + VAL --------
create_patches("dataset/train", "dataset_patches/train")
create_patches("dataset/val", "dataset_patches/val")