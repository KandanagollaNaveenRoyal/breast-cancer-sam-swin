import os
import random
import shutil

SOURCE = "dataset/train"
VAL = "dataset/val"

split_ratio = 0.2

for cls in os.listdir(SOURCE):
    class_path = os.path.join(SOURCE, cls)
    val_path = os.path.join(VAL, cls)

    if not os.path.isdir(class_path):
        continue

    os.makedirs(val_path, exist_ok=True)

    images = os.listdir(class_path)
    random.shuffle(images)

    split = int(len(images) * split_ratio)
    val_images = images[:split]

    for img in val_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_path, img)
        shutil.move(src, dst)

    print(f"{cls}: moved {len(val_images)} images")