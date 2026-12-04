# Plant Disease Detection Using CNN

An end-to-end PyTorch Convolutional Neural Network (CNN) project for classifying plant leaf diseases, generating Grad-CAM visual explanations, evaluating model performance, and serving predictions through both a CLI and an interactive Streamlit web app.

## Project Structure

```text
.
├── app.py                          # Streamlit web interface
├── requirements.txt                # Python dependencies
├── src/
│   └── plant_disease/
│       ├── __init__.py
│       ├── config.py               # Hyperparameters & disease treatment catalog
│       ├── dataset.py              # ImageFolder/stratified splits & synthetic leaf generator
│       ├── evaluate.py             # Test-set metrics & confusion matrix generator
│       ├── gradcam.py              # Grad-CAM heatmap & overlay utilities
│       ├── model.py                # PlantDiseaseCNN + MobileNetV2 & ResNet18 backbones
│       ├── predict.py              # Single-image inference class & CLI
│       └── train.py                # Training loop, early stopping & learning curves
└── tests/
    └── test_pipeline.py            # Model, Grad-CAM, training, eval & prediction tests
```

## Setup

Create a virtual environment and install dependencies (Python 3.10+):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quickstart (Built-in Synthetic Sample Dataset)

You can verify the full pipeline right away using the built-in procedural leaf dataset generator:

```powershell
# 1. Generate synthetic leaves & train the custom CNN
python -m src.plant_disease.train --generate-sample-data --samples-per-class 40 --epochs 10

# 2. Evaluate on the test split (writes outputs/eval_metrics.json & outputs/confusion_matrix.png)
python -m src.plant_disease.evaluate

# 3. Run single-image prediction with Grad-CAM heatmap
python -m src.plant_disease.predict --image data\plant_leaves\Tomato___Early_blight\sample_000.png --gradcam-out outputs\gradcam_preview.png

# 4. Launch the interactive Streamlit web UI
streamlit run app.py
```

## Training on a Real Dataset (e.g., PlantVillage)

Place your dataset in `data/plant_leaves/` using either:

- **Single folder** (automatically split stratified into 70% train / 20% val / 10% test):
  ```text
  data/plant_leaves/
    Apple___Apple_scab/
    Apple___healthy/
    Tomato___Early_blight/
    Tomato___healthy/
  ```
- **Pre-split folders**:
  ```text
  data/plant_leaves/
    train/<class_name>/
    val/<class_name>/
    test/<class_name>/   # optional
  ```

Then train with either the lightweight `custom` CNN or transfer learning (`mobilenet_v2` / `resnet18`):

```powershell
python -m src.plant_disease.train --arch mobilenet_v2 --pretrained --image-size 224 --epochs 15 --batch-size 32
```

## Running Tests

```powershell
pytest -v
```
