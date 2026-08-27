# MediScan---Medical-Image-Classification-System

A complete internship-style deep learning project based on the Code A Nova brief:
- Transfer learning with ResNet50 and EfficientNetB0
- 70/15/15 train/validation/test split
- Image preprocessing and augmentation
- Accuracy, precision, recall, F1, confusion matrix and ROC-AUC
- Grad-CAM explainability
- Streamlit web interface
- Batch prediction and CSV export
- Optional MLflow experiment tracking
- Model comparison dashboard

## Recommended dataset

This project is configured for a binary chest X-ray dataset with two classes:
`NORMAL` and `PNEUMONIA`.

Use a publicly available Kaggle chest X-ray pneumonia dataset. After downloading,
place the raw dataset under:

data/raw/

The preparation script searches recursively for class folders named NORMAL and PNEUMONIA.

## 1. Create environment

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

## 2. Prepare 70/15/15 data

```bash
python src/prepare_dataset.py --source data/raw --output data/processed --seed 42
```

Expected output:

```text
data/processed/
    train/
        NORMAL/
        PNEUMONIA/
    val/
        NORMAL/
        PNEUMONIA/
    test/
        NORMAL/
        PNEUMONIA/
```

## 3. Train ResNet50

```bash
python src/train.py --model resnet50 --epochs 15 --batch-size 32
```

## 4. Train EfficientNetB0

```bash
python src/train.py --model efficientnetb0 --epochs 15 --batch-size 32
```

Training uses the requested transfer-learning sequence:
1. Freeze the pretrained base and train the classifier head.
2. Unfreeze the upper portion of the base.
3. Fine-tune at a low learning rate.

## 5. Evaluate

```bash
python src/evaluate.py --model models/resnet50_best.keras
python src/evaluate.py --model models/efficientnetb0_best.keras
```

Reports and plots are saved under `reports/`.

## 6. Generate Grad-CAM

```bash
python src/gradcam.py --model models/resnet50_best.keras --image path/to/xray.jpg
```

The heatmap is saved under `reports/gradcam/`.

## 7. Run the web app

```bash
streamlit run app.py
```

The app supports:
- JPEG/PNG upload
- DICOM upload when `pydicom` is installed
- class prediction and confidence
- Grad-CAM visualization
- batch prediction
- CSV download
- model selection

## 8. MLflow

```bash
mlflow ui --backend-store-uri mlruns
```

Training automatically logs parameters and metrics when MLflow is installed.

## Important medical disclaimer

MediScan is an educational/research prototype, not a medical diagnostic device.
Predictions must not be used as a substitute for a qualified clinician or radiologist.
Dataset bias, image quality, acquisition differences, class imbalance and domain shift
can cause incorrect predictions.

## Suggested project presentation

1. Problem statement
2. Objective
3. Dataset
4. Preprocessing
5. Augmentation
6. Transfer learning architecture
7. Training process
8. Evaluation metrics
9. Confusion matrix / ROC-AUC
10. Grad-CAM explainability
11. ResNet50 vs EfficientNetB0 comparison
12. Streamlit demo
13. Limitations and ethics
14. Future scope
