# Hand Gesture Recognition (Image / Video / Live Webcam)

An end-to-end Computer Vision and Machine Learning system that recognizes human hand gestures from static images, uploaded videos, and live webcam streams on CPU using **OpenCV**, **MediaPipe Hands (21 landmarks)**, **Scikit-learn (SVM & Random Forest)**, and **Streamlit**.

---

## 1. Project Overview

The system follows a modular, leak-free Computer Vision pipeline:

1. **Data Inspection & Cleaning**: Audits the raw image dataset for readability, formats, dimensions, exact duplicates (MD5), invalid labels, and class imbalance without modifying original files.
2. **OpenCV Image Preprocessing**: Normalizes image framing via symmetric square padding and resizing. For small cropped binary hand silhouettes, applies consistent smooth upscaling, wrist margin extension, and distance-transform shading so MediaPipe can localize hand landmarks accurately while leaving natural RGB photos/video frames untouched.
3. **MediaPipe Hand Detection & Feature Extraction**: Detects 21 3D hand keypoints `(x, y, z)`, centers coordinates on the wrist (`landmark 0`), and scales by maximum 2D hand radius to construct a 63-dimensional feature vector.
4. **Dataset Preparation**: Separates train and test splits cleanly (preventing leakage), applies horizontal mirror augmentation strictly on training data, encodes labels (`LabelEncoder`), and fits `StandardScaler` on training features only.
5. **Model Training & Comparison**: Trains and compares **Support Vector Machine (SVM)** and **Random Forest** on identical evaluation splits, selects the best model objectively, and serializes artifacts with **Joblib**.
6. **Model Evaluation & Error Analysis**: Computes overall accuracy, macro/weighted precision, recall, F1-score, per-class metrics, confusion matrices, and misclassified sample analysis.
7. **Inference & Streamlit Studio**: Provides an 8-page interactive web application plus standalone CLI modes for image, video, and real-time webcam recognition.

---

## 2. Project Architecture

```text
hand_gesture/
├── app.py                        # Streamlit 8-page application entry point
├── config.yaml                   # Centralized paths and pipeline hyperparameters
├── run_pipeline.py               # Modular CLI runner for independent phase execution
├── extract_features.py           # Standalone feature extraction script
├── train.py                      # Standalone preparation, training & evaluation script
├── realtime.py                   # Standalone real-time webcam recognition script
├── utils.py                      # Backward-compatible preprocessing/landmark helpers
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation and PowerShell commands
├── src/
│   ├── __init__.py
│   ├── config.py                 # Config dataclass and YAML loader
│   ├── data_loader.py            # Dataset discovery & safe image loading
│   ├── data_cleaning.py          # Phase 1: Quality audit, deduplication, EDA plots
│   ├── preprocessing.py          # Phase 2: OpenCV preprocessing & silhouette conditioning
│   ├── hand_detector.py          # Phase 3a: MediaPipe Hands wrapper & landmark normalization
│   ├── feature_extraction.py     # Phase 3b: Dataset landmark extraction & statistics
│   ├── dataset_preparation.py    # Phase 4: Splitting, encoding, augmentation, scaling
│   ├── training.py               # Phase 5: SVM vs Random Forest training & Joblib export
│   ├── evaluation.py             # Phase 6: Metrics, confusion matrix & error analysis
│   ├── inference.py              # Phase 7: Image, video & webcam GesturePredictor
│   └── ui/
│       ├── __init__.py
│       ├── styles.py             # Streamlit CSS theme, KPI cards & cached loaders
│       ├── pages_overview.py     # Home, Dataset Explorer, Preprocessing, About pages
│       └── pages_ml.py           # Training/Eval, Image, Video, Live Recognition pages
├── tests/
│   └── test_pipeline.py          # Automated pytest suite
├── data/
│   └── processed/                # Generated manifests, landmarks.csv, prepared_dataset.joblib
├── models/                       # Serialized models, scaler, label_encoder & metadata
└── results/
    ├── figures/                  # Generated charts, galleries & confusion matrices
    └── reports/                  # JSON/CSV audit, training & evaluation reports
```

---

## 3. Dataset Organization

The workspace preserves the original dataset unmodified:

- **Training split**: `../train/train/<class_id>/*.jpg` (`0` through `19`, 900 images per class = 18,000 images)
- **Testing split**: `../test/test/<class_id>/*.jpg` (`0` through `19`, 300 images per class = 6,000 images)
- **Total**: 24,000 grayscale `50x50` `.jpg` images across 20 gesture classes (`0`–`19`).

*(If `../train/train` is not present, `src/config.py` automatically checks `data/test/train/train` and `data/test/test`.)*

---

## 4. Environment Setup (Windows PowerShell)

Use Python 3.11 (recommended for `mediapipe==0.10.21` on Windows CPU):

```powershell
cd "C:\Users\joy\Desktop\projet cv\hand_gesture"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 5. Dependencies Installation

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Independent Phase Execution Commands (Windows PowerShell)

Each phase saves intermediate outputs under `data/processed/`, `models/`, and `results/`, allowing you to execute or resume any stage independently:

### Phase 1a — Dataset Inspection
```powershell
.\.venv\Scripts\python.exe run_pipeline.py inspect
```

### Phase 1b — Data Cleaning & EDA Visualizations
```powershell
.\.venv\Scripts\python.exe run_pipeline.py clean
```

### Phase 2 — Image Preprocessing Showcase
```powershell
.\.venv\Scripts\python.exe run_pipeline.py preprocess
```

### Phase 3 — MediaPipe Feature Extraction
```powershell
# Full dataset extraction
.\.venv\Scripts\python.exe run_pipeline.py extract --workers 1

# Optional fast subset test (e.g., 25 images per class/split)
.\.venv\Scripts\python.exe run_pipeline.py extract --max-per-class 25 --workers 1
```
*(Or run the standalone script: `.\.venv\Scripts\python.exe extract_features.py`)*

### Phase 4 — Dataset Preparation (Split, Encoding, Scaling)
```powershell
.\.venv\Scripts\python.exe run_pipeline.py prepare
```

### Phase 5 — Model Training & SVM vs Random Forest Comparison
```powershell
.\.venv\Scripts\python.exe run_pipeline.py train
```
*(Or run the standalone script: `.\.venv\Scripts\python.exe train.py`)*

### Phase 6 — Model Evaluation & Error Analysis
```powershell
.\.venv\Scripts\python.exe run_pipeline.py evaluate
```

### Phase 7a — Single Image Inference
```powershell
.\.venv\Scripts\python.exe run_pipeline.py predict-image --image "..\test\test\0\1000.jpg" --output "results\pred_sample.jpg"
```

### Phase 7b — Video Inference
```powershell
.\.venv\Scripts\python.exe run_pipeline.py predict-video --video "path\to\video.mp4" --output "results\annotated_video.mp4" --stride 2
```

### Full End-to-End Pipeline (All Phases)
```powershell
.\.venv\Scripts\python.exe run_pipeline.py all
```

---

## 7. Streamlit Launch

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 8. Webcam Usage

- **Via Streamlit UI**: Open the **Live Recognition** page in Streamlit, select the camera index (default `0`), and click **Start Webcam** (or use the browser camera snapshot fallback).
- **Via OpenCV CLI**:
```powershell
.\.venv\Scripts\python.exe run_pipeline.py webcam --camera 0
# Or:
.\.venv\Scripts\python.exe realtime.py
```
Press `q` in the OpenCV window to exit.

---

## 9. Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 10. Troubleshooting

- **`ModuleNotFoundError` or MediaPipe `solutions` missing**: Ensure you are running inside the Python 3.11 `.venv` with `mediapipe==0.10.21` and `numpy<2` (`pip install -r requirements.txt`).
- **Webcam fails to open**: Verify no other application is using the camera, check Windows Camera Privacy permissions, or try `--camera 1`.
- **Missing model artifacts on inference**: Run `run_pipeline.py train` (or train from the **Model Training & Evaluation** page in Streamlit) before launching inference.
- **No hand detected on closed-fist silhouettes**: MediaPipe Hands relies on visible finger/palm geometry; classes representing featureless closed fists (such as classes `11` and `14`) have lower landmark recall on 50×50 silhouettes than open-hand gestures.
