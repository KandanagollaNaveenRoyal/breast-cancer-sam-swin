import os
import shutil

SOURCE = "/Users/naveenroyal/Downloads/archive/BreaKHis_v1/BreaKHis_v1/histology_slides/breast"
DEST = "dataset/train"

mapping = {
    "adenosis": "Adenosis",
    "fibroadenoma": "Fibroadenoma",
    "phyllodes_tumor": "Phyllodes_Tumor",
    "tubular_adenoma": "Tubular_Adenoma",
    "ductal_carcinoma": "Ductal_Carcinoma",
    "lobular_carcinoma": "Lobular_Carcinoma",
    "mucinous_carcinoma": "Mucinous_Carcinoma",
    "papillary_carcinoma": "Papillary_Carcinoma"
}

for category in ["benign", "malignant"]:

    sob_path = os.path.join(SOURCE, category, "SOB")

    for tumor_type in os.listdir(sob_path):

        tumor_path = os.path.join(sob_path, tumor_type)

        if tumor_type not in mapping:
            continue

        class_name = mapping[tumor_type]
        dest_path = os.path.join(DEST, class_name)
        os.makedirs(dest_path, exist_ok=True)

        # traverse magnification folders (40X, 100X, etc.)
        for root, _, files in os.walk(tumor_path):
            for file in files:
                if file.endswith(".png"):
                    src = os.path.join(root, file)
                    dst = os.path.join(dest_path, file)

                    # avoid overwrite
                    if not os.path.exists(dst):
                        shutil.copy(src, dst)

        print(f"✅ {class_name} done")