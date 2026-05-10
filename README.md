# Breast Cancer Classification using SAM + Swin Transformer

## Overview

This project presents an AI-based breast cancer histopathology image analysis pipeline using:

* Segment Anything Model (SAM) for tumor region segmentation
* Swin Transformer for multi-class breast cancer classification
* Grad-CAM for explainable AI visualization
* Bounding box localization for tumor highlighting

The system is trained on the BreaKHis histopathology dataset and achieves approximately **90% validation accuracy**.

---

## Features

* Multi-class breast cancer classification
* Tumor region localization
* Explainable AI using Grad-CAM
* Automatic visualization pipeline
* Research-oriented evaluation metrics
* Confusion matrix and performance analysis

---

## Dataset

Dataset used:

**BreaKHis Dataset**

Classes included:

### Benign

* Adenosis
* Fibroadenoma
* Phyllodes Tumor
* Tubular Adenoma

### Malignant

* Ductal Carcinoma
* Lobular Carcinoma
* Mucinous Carcinoma
* Papillary Carcinoma

---

## Technologies Used

### Deep Learning

* PyTorch
* Torchvision
* Swin Transformer
* Segment Anything Model (SAM)

### Visualization

* Grad-CAM
* OpenCV
* Matplotlib

### Other Libraries

* NumPy
* scikit-learn
* PIL

---

## Project Structure

```text
breast_cancer_project/
│
├── models/
│   ├── swin_classifier.py
│   └── swin_model.pth
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── final_pipeline.py
│   ├── class_accuracy.py
│   ├── plot_training.py
│   └── data_distribution.py
│
├── outputs/
│   └── plots/
│
├── dataset_patches/
├── samples/
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd breast_cancer_project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

Run model training:

```bash
python -m scripts.train
```

---

## Evaluation

Generate confusion matrix and evaluation metrics:

```bash
python -m scripts.evaluate
```

---

## Final Inference Pipeline

Add test images inside:

```text
samples/
```

Run pipeline:

```bash
python -m scripts.final_pipeline
```

Generated outputs include:

* Grad-CAM heatmaps
* Tumor localization
* Bounding boxes
* Confidence scores
* ROI visualization

---

## Generated Research Plots

The project generates:

* Training Loss Curve
* Validation Accuracy Curve
* Confusion Matrix
* Class-wise Accuracy Plot
* Dataset Distribution Plot
* Precision / Recall / F1 Score Plot

Saved inside:

```text
outputs/plots/
```

---

## Results

### Final Validation Accuracy

```text
90.09%
```

### Key Achievements

* Balanced multi-class classification
* Explainable AI visualization using Grad-CAM
* Tumor localization using SAM
* Strong classification performance across all classes

---

## Explainability

Grad-CAM is integrated to visualize:

* Important tumor regions
* Model attention areas
* Classification reasoning

This improves interpretability for medical image analysis.

---

## Future Improvements

* Real-time inference system
* Web application deployment
* Clinical-grade validation
* Ensemble learning
* Advanced segmentation refinement

---

## Author

Naveen Royal

Final Year Project

---

## License

This project is developed for academic and research purposes.
