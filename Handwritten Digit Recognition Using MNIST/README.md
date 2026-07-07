# DigitSlate — Handwritten Digit Recognition (MNIST)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange)
![Flask](https://img.shields.io/badge/Flask-3.0-black)
![License](https://img.shields.io/badge/License-MIT-green)

A complete, end-to-end handwritten digit recognition system: a neural
network trained on MNIST, served through a Flask web app that lets you
**upload a photo of a digit or draw one on a canvas** and get an instant
prediction with a full confidence breakdown.

---

## ✨ Features

- Full ML pipeline: data loading → preprocessing → training → evaluation → inference
- Fully-connected neural network (Dense 256 → 128 → 64 → 10) with dropout regularization
- Robust image preprocessing for real-world uploaded photos (denoising, thresholding, auto-invert, centering, padding)
- Flask web app with:
  - Drag-and-drop image upload with live preview
  - In-browser drawing canvas (mouse + touch) with instant AJAX prediction
  - Full per-class probability breakdown
  - Prediction history logged to CSV
  - Dark/light theme toggle
  - Toast notifications, custom 404 page, responsive layout
- Auto-generated evaluation artifacts: accuracy/loss curves, confusion matrix heatmap, correct/incorrect prediction galleries
- CLI entry point (`src/main.py`) to train, evaluate, or predict from the terminal
- Unit tests covering preprocessing and model architecture
- Centralized `config.py` — every path and hyperparameter in one place

---

## 📂 Project Structure

```
Handwritten-Digit-Recognition-MNIST/
├── data/                    # raw/processed MNIST data, sample images
├── models/                  # saved .keras models + training history
├── outputs/
│   ├── graphs/               # accuracy/loss curves, prediction galleries
│   ├── confusion_matrix/     # confusion matrix heatmap
│   ├── predictions/          # CSV prediction history
│   └── reports/              # metrics.json, classification_report.txt
├── src/
│   ├── config.py             # all paths & hyperparameters
│   ├── data_loader.py        # MNIST download + load
│   ├── preprocessing.py      # normalization + uploaded-image cleanup pipeline
│   ├── model.py               # network architecture
│   ├── train.py               # training loop + callbacks
│   ├── evaluate.py            # metrics + all visualizations
│   ├── predict.py             # inference on new images
│   └── main.py                 # CLI entry point
├── app/
│   ├── app.py                  # Flask application
│   ├── templates/              # index, predict result, about, 404
│   └── static/                 # css, js, uploads
├── tests/
│   └── test_pipeline.py        # unit tests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Installation

```bash
git clone https://github.com/<your-username>/Handwritten-Digit-Recognition-MNIST.git
cd Handwritten-Digit-Recognition-MNIST

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate.bat

pip install -r requirements.txt
```

The MNIST dataset is already included at `data/raw/mnist.npz` — no
separate download step needed. Training works immediately, offline.

---

## 🏋️ Usage

### 1. Train the model
```bash
python -m src.main --mode train
```

### 2. Evaluate the model
```bash
python -m src.main --mode evaluate
```

### 3. Train + evaluate in one shot
```bash
python -m src.main --mode full
```

### 4. Predict a single image from the CLI
```bash
python -m src.main --mode predict --image path/to/digit.png
```

### 5. Run the web app
```bash
cd app
python app.py
```
Then open **http://localhost:5000** in your browser.

---

## 🧠 Model Architecture

**Default: Convolutional Neural Network (CNN)**
```
Input (28×28×1)
   → Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
   → Conv2D(64, 3×3, ReLU) → MaxPool(2×2)
   → Flatten
   → Dense(128, ReLU) → Dropout(0.4)
   → Dense(10, Softmax)
```
~99.1% test accuracy. Convolutions give the model shape/translation
invariance, which is what correctly separates visually similar digit
pairs (4/9, 1/7, 3/8, 5/6) — a plain dense network has no spatial
awareness and confuses these far more often.

**Also available: the original fully-connected network**, for
comparison. Switch to it by setting `MODEL_ARCHITECTURE = "dense"` in
`src/config.py`:
```
Input (28×28×1)
   → Flatten
   → Dense(256, ReLU) → Dropout(0.3)
   → Dense(128, ReLU) → Dropout(0.3)
   → Dense(64, ReLU)
   → Dense(10, Softmax)
```
~97-98% test accuracy.

Optimizer: **Adam** | Loss: **Categorical Cross-Entropy** | Callbacks: **EarlyStopping**, **ModelCheckpoint**

---

## 🖼️ Custom Image Preprocessing Pipeline

Real-world photos and canvas drawings rarely land pixel-for-pixel like
MNIST's own digits, so uploaded/drawn images go through:

1. Grayscale conversion
2. Gaussian + median blur (noise removal)
3. Auto color inversion (MNIST digits are white-on-black)
4. Otsu thresholding (binarization)
5. Crop to bounding box
6. **Center-of-mass normalization** — resize the digit to a 20×20 core
   (matching MNIST's own construction) and shift it so its center of
   mass — not just its bounding box — lands at the exact center of the
   28×28 frame. This is the same normalization method used to build
   the original MNIST dataset, and it's what keeps a slightly
   off-center 9 from being misread as a 4.
7. Normalization to [0, 1]

**Rejecting non-digit input:** a softmax classifier will always output
*some* confident-looking prediction, even for a photo of a cat. Before
any image reaches the model, `assess_digit_likelihood()` in
`src/preprocessing.py` checks classical image statistics — most
importantly, edge density measured *within the digit's own cropped
bounding box* — and rejects images that don't plausibly contain a
single handwritten digit (photos, textured/noisy images, blank
uploads). These thresholds were tuned empirically against real digits,
real photographs, and random noise; see `config.py` for the values and
`tests/test_pipeline.py` for the coverage.

---

## 📊 Dataset

[MNIST](http://yann.lecun.com/exdb/mnist/) — 60,000 training images and
10,000 test images of handwritten digits (0–9), 28×28 grayscale pixels.

This project ships with the dataset already included at
`data/raw/mnist.npz`, so training works **fully offline** — no internet
access is required.

**How it resolves the dataset** (see `src/data_loader.py`):
1. If `data/raw/mnist.npz` exists, it's loaded directly from disk.
2. Otherwise, it falls back to `tensorflow.keras.datasets.mnist`, which
   downloads and caches the dataset automatically (requires internet).

If you ever need to reset or replace the dataset, just drop a new
`mnist.npz` file into `data/raw/` — it must contain four arrays:
`x_train` (N, 28, 28) uint8, `y_train` (N,) uint8, `x_test` (M, 28, 28)
uint8, `y_test` (M,) uint8.

---

## ✅ Running Tests

```bash
pytest tests/ -v
```

---

## 🔮 Future Improvements

- Data augmentation (rotation, shear, noise) for more robust real-world predictions
- Multi-digit recognition (segmenting sequences of digits)
- Dockerized deployment
- Model versioning and A/B comparison dashboard
- Batch normalization / deeper CNN for further accuracy gains

---

## 👤 Author

Built as a portfolio / educational machine learning project demonstrating
a complete, production-style ML pipeline from data to deployment.

## 📄 License

Released under the [MIT License](LICENSE).

## 🙏 Acknowledgements

- [Yann LeCun et al.](http://yann.lecun.com/exdb/mnist/) for the MNIST dataset
- TensorFlow / Keras team
- Flask team
